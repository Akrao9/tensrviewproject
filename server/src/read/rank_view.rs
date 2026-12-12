//! A rank's view of its objects: [`RankObject`], one part or scalars object whose name gives its range, and
//! [`RankView`], a rank's objects from one listing of its folder with its attempts in order and their cutoffs
//! (`cutoffs`, the rule of `resolve_attempts` in `evidence.py`); the methods of `StoreReader` that list a rank into
//! one and read a listed object's bytes or a part's column names from its footer.
//!
//! It uses the parent's `StoreReader`, `crate::storage`'s name tests and attempts' order, and parquet's footer reader.

use std::collections::HashMap;

use bytes::Bytes;
use object_store::path::Path;
use parquet::file::metadata::ParquetMetaDataReader;

use crate::storage::{
    attempt_of, name_seqs, name_steps, AttemptOrder, FooterSuffixFetch, ATTEMPTS_FILE, FOOTER_PREFETCH_BYTES,
    SCALARS_PREFIX,
};

use super::error::ReadError;
use super::json::Json;
use super::rows::meets;
use super::StoreReader;

/// One stored object of a rank whose name gives its range: a part (`first` and `last` its steps) or a
/// `scalars-*` object (its `seq`).
#[derive(Clone, Debug)]
pub(super) struct RankObject {
    pub(super) attempt: i64,
    pub(super) first: i64,
    pub(super) last: i64,
    pub(super) location: Path,
    pub(super) size: u64,
}

/// A rank's objects from one listing of its folder, and its attempts in order with their cutoffs.
///
/// An object is a part when its name is `part-<first>-<last>.parquet` with both steps numbers, and a
/// scalar-only object when it is `scalars-<first>-<last>.parquet`; any other name is passed over (a
/// copy, a file another tool left). `storage.rs` takes any `part-*.parquet` as a part
/// (`is_part`) and reads one whose name gives no steps; this side does not.
pub(super) struct RankView {
    pub(super) parts: Vec<RankObject>,
    pub(super) scalars: Vec<RankObject>,
    order: Vec<i64>,
    /// Each attempt's first and last stored training step, from its parts' names.
    steps: HashMap<i64, (i64, i64)>,
    pub(super) cutoffs: HashMap<i64, Option<i64>>,
}

impl RankView {
    /// The parts a read of steps `from` to `to` (excluded) takes, as indices of `parts` in the read's order:
    /// those whose names meet the range and, but with `all`, begin below their attempt's cutoff; by first step,
    /// or with `all` by the attempt's place in `positions` and then first step. A page of rows and a series
    /// each make it once a request, in their estimate, and read the same parts in the same order after it.
    pub(super) fn candidates(
        &self,
        from: Option<i64>,
        to: Option<i64>,
        all: bool,
        positions: &HashMap<i64, usize>,
    ) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.parts.len())
            .filter(|at| {
                let part = &self.parts[*at];
                meets(part, from, to)
                    && (all
                        || self
                            .cutoffs
                            .get(&part.attempt)
                            .copied()
                            .flatten()
                            .is_none_or(|cut| part.first < cut))
            })
            .collect();
        order.sort_by_key(|at| {
            let part = &self.parts[*at];
            let place = if all {
                positions.get(&part.attempt).copied().unwrap_or(usize::MAX)
            } else {
                0
            };
            (place, part.first)
        });
        order
    }

    pub(super) fn positions(&self) -> HashMap<i64, usize> {
        self.order
            .iter()
            .enumerate()
            .map(|(at, attempt)| (*attempt, at))
            .collect()
    }

    /// `stored_through` (section 4): the newest attempt with parts, and its highest stored step.
    pub(super) fn stored_through(&self) -> Json {
        self.order
            .iter()
            .rev()
            .find_map(|attempt| self.steps.get(attempt).map(|(_, last)| (*attempt, *last)))
            .map_or(Json::Null, |(attempt, step)| {
                Json::obj().with("attempt", attempt).with("step", step)
            })
    }

    /// The scan's view at a boundary (section 3.2): each attempt, in order, that starts at or below it.
    pub(super) fn view(&self, boundary: i64) -> Json {
        Json::Arr(
            self.order
                .iter()
                .filter_map(|attempt| {
                    let (first, _) = self.steps.get(attempt)?;
                    (*first <= boundary).then(|| Json::Arr(vec![Json::Int(*attempt), Json::Int(*first)]))
                })
                .collect(),
        )
    }

    /// The view of `attempts=all` after a row of `attempt`: the attempts up to it, in order, each with
    /// its first step. None when the attempt is no longer in the order.
    pub(super) fn view_all(&self, attempt: i64) -> Option<Json> {
        let at = self.order.iter().position(|a| *a == attempt)?;
        Some(Json::Arr(
            self.order[..=at]
                .iter()
                .map(|a| Json::Arr(vec![Json::Int(*a), self.steps.get(a).map(|(first, _)| *first).into()]))
                .collect(),
        ))
    }

    /// The highest last step of the parts of `attempt` (all attempts for none): the catalog's
    /// `stored_last_step` of a report.
    pub(super) fn stored_last_step(&self, attempt: Option<i64>) -> Option<i64> {
        self.parts
            .iter()
            .filter(|part| attempt.is_none_or(|attempt| part.attempt == attempt))
            .map(|part| part.last)
            .max()
    }
}

/// The cutoffs of `resolve_attempts` (`evidence.py`; the server's `detect.rs` had a `resolve` that gave the same until
/// Nov 30, 2026) over a rank's whole order, each attempt with its first
/// training step or none: an attempt with no training row (only scalar-only rows) cuts nothing and
/// still takes the cutoff of the attempts after it, as `resolve_attempts` in `evidence.py` gives it.
pub(super) fn cutoffs(order: &[(i64, Option<i64>)]) -> HashMap<i64, Option<i64>> {
    let mut out = HashMap::new();
    let mut cut: Option<i64> = None;
    for (attempt, first) in order.iter().rev() {
        out.insert(*attempt, cut);
        if let Some(first) = first {
            cut = Some(cut.map_or(*first, |cut| cut.min(*first)));
        }
    }
    out
}

impl StoreReader {
    /// A rank's objects from one listing of its folder, its attempt order and its cutoffs. Nothing is
    /// read but `attempts.json`.
    pub(super) async fn rank_view(&self, run_id: &str, rank: i32) -> Result<RankView, ReadError> {
        let dir = self.rank_dir(run_id, rank);
        let objects = self.list_all(&dir).await?;
        let mut parts = Vec::new();
        let mut scalars = Vec::new();
        let mut attempts_file = false;
        for object in &objects {
            let Some(name) = object.location.filename() else {
                continue;
            };
            let attempt = attempt_of(&dir, &object.location);
            let entry = |(first, last): (i64, i64)| RankObject {
                attempt,
                first,
                last,
                location: object.location.clone(),
                size: object.size,
            };
            if name == ATTEMPTS_FILE {
                attempts_file |= object
                    .location
                    .prefix_match(&dir)
                    .is_some_and(|below| below.count() == 1);
            } else if name.starts_with("part-") {
                parts.extend(name_steps(&object.location).map(entry));
            } else if name.starts_with(SCALARS_PREFIX) {
                scalars.extend(name_seqs(&object.location).map(entry));
            }
        }
        let mut with_rows: Vec<i64> = parts.iter().chain(&scalars).map(|object| object.attempt).collect();
        with_rows.sort_unstable();
        with_rows.dedup();
        let listed = if attempts_file {
            self.get(&dir.clone().join(ATTEMPTS_FILE))
                .await?
                .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                .and_then(|document| AttemptOrder::from_json(&document))
        } else {
            None
        };
        let order = match listed {
            Some(mut order) => {
                order.place_unlisted(&with_rows);
                order.attempts()
            }
            None => AttemptOrder::legacy(&with_rows, None).attempts(),
        };
        let mut steps: HashMap<i64, (i64, i64)> = HashMap::new();
        for part in &parts {
            let known = steps.entry(part.attempt).or_insert((part.first, part.last));
            *known = (known.0.min(part.first), known.1.max(part.last));
        }
        let firsts: Vec<(i64, Option<i64>)> = order
            .iter()
            .map(|attempt| (*attempt, steps.get(attempt).map(|(first, _)| *first)))
            .collect();
        Ok(RankView {
            cutoffs: cutoffs(&firsts),
            parts,
            scalars,
            order,
            steps,
        })
    }

    /// The bytes of a part or scalars object that was listed; one that is gone is a store error.
    pub(super) async fn object_bytes(&self, object: &RankObject) -> Result<Bytes, ReadError> {
        self.get(&object.location)
            .await?
            .ok_or_else(|| ReadError::store(format!("{} was listed and is gone", object.location)))
    }

    /// The top-level column names of a part, from its footer alone.
    pub(super) async fn part_columns(&self, object: &RankObject) -> Result<Vec<String>, ReadError> {
        let metadata = ParquetMetaDataReader::new()
            .with_prefetch_hint(Some(FOOTER_PREFETCH_BYTES))
            .load_via_suffix_and_finish(FooterSuffixFetch {
                store: self.store.as_ref(),
                path: &object.location,
                size: object.size,
            })
            .await
            .map_err(|error| ReadError::unreadable(&object.location, error))?;
        Ok(metadata
            .file_metadata()
            .schema_descr()
            .root_schema()
            .get_fields()
            .iter()
            .map(|field| field.name().to_string())
            .collect())
    }
}
