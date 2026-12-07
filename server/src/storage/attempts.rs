//! The order of a rank's attempts (contract 1): [`AttemptOrder`], kept in the rank's `attempts.json`
//! ([`ATTEMPTS_FILE`]) beside its parts, how each attempt got its place ([`PlacedBy`]), and the reads and writes of
//! that file and of the attempts a rank has parts or rows of.
//!
//! It uses `Storage` (its store and root) and the name tests of the parent and its siblings; serde_json for the file.

use bytes::Bytes;
use futures::TryStreamExt;
use object_store::path::Path;
use object_store::{ObjectStoreExt, PutPayload};

use crate::catalog::events::CatalogEvent;

use super::{attempt_of, is_part, is_scalars, Error, Storage, StoredPart};

/// The file beside a rank's parts that keeps the order of its attempts (contract 1, decided Nov 19,
/// 2026): `runs/<run_id>/rank=<rank>/attempts.json`.
pub const ATTEMPTS_FILE: &str = "attempts.json";

/// How an attempt got its place in a rank's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacedBy {
    /// Its own process named it: a heartbeat's `attempt`, or a batch's `sender_attempt`.
    Claim,
    /// Only its rows were seen (a backlog sent by a later process, or a process the server never heard).
    Rows,
    /// It was in the store before the store kept an order: numeric order among such attempts.
    Store,
}

impl PlacedBy {
    pub fn as_str(self) -> &'static str {
        match self {
            PlacedBy::Claim => "claim",
            PlacedBy::Rows => "rows",
            PlacedBy::Store => "store",
        }
    }

    fn parse(word: &str) -> Option<Self> {
        match word {
            "claim" => Some(PlacedBy::Claim),
            "rows" => Some(PlacedBy::Rows),
            "store" => Some(PlacedBy::Store),
            _ => None,
        }
    }
}

/// One attempt in a rank's order. `first_seen_ms` is for people to read; it never orders anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttemptEntry {
    pub attempt: i64,
    pub by: PlacedBy,
    pub first_seen_ms: i64,
}

/// The attempts of one rank, oldest first (contract 1). The newest owns the rank's live progress.
/// An attempt is placed once and never moves: one its own process claims goes after every attempt
/// known; one seen only in rows goes just before the attempt whose process sent them. When the
/// sender named none (every SDK before Nov 19, 2026), nothing but the attempt's number says whether
/// its rows are a backlog or a new process whose first beat has not arrived: it is the session's
/// start time, so a number above the newest's goes after it (the job started again; until then a
/// new attempt whose rows beat its first heartbeat lost the rank for good) and any other just
/// before it (a backlog). Otherwise attempt numbers order nothing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AttemptOrder {
    pub entries: Vec<AttemptEntry>,
    /// The order is the one in the store's `attempts.json`. False for a rank whose store has no
    /// such file yet (stored before contract 1, or nothing stored): written at the first placement.
    pub on_disk: bool,
}

impl AttemptOrder {
    /// The attempts already stored for a rank with no `attempts.json`: numeric order, except
    /// `owner`, the attempt a restored status names as the rank's own, which goes last (the server
    /// last saw it live; a replacement with a lower number than its predecessor is one).
    pub fn legacy(stored: &[i64], owner: Option<i64>) -> Self {
        let mut attempts: Vec<i64> = stored
            .iter()
            .copied()
            .filter(|attempt| Some(*attempt) != owner)
            .collect();
        attempts.sort_unstable();
        attempts.dedup();
        attempts.extend(owner);
        Self {
            entries: attempts
                .into_iter()
                .map(|attempt| AttemptEntry {
                    attempt,
                    by: PlacedBy::Store,
                    first_seen_ms: 0,
                })
                .collect(),
            on_disk: false,
        }
    }

    pub fn attempts(&self) -> Vec<i64> {
        self.entries.iter().map(|entry| entry.attempt).collect()
    }

    pub fn newest(&self) -> Option<i64> {
        self.entries.last().map(|entry| entry.attempt)
    }

    pub fn position(&self, attempt: i64) -> Option<usize> {
        self.entries.iter().position(|entry| entry.attempt == attempt)
    }

    pub fn contains(&self, attempt: i64) -> bool {
        self.position(attempt).is_some()
    }

    /// Places an attempt its own process named. True when it was not known.
    pub fn place_claim(&mut self, attempt: i64, now_ms: i64) -> bool {
        if self.contains(attempt) {
            return false;
        }
        self.entries.push(AttemptEntry {
            attempt,
            by: PlacedBy::Claim,
            first_seen_ms: now_ms,
        });
        true
    }

    /// Places an attempt seen in rows that `sender` sent (the stream's `sender_attempt`, none from
    /// an older sender). True when it was not known.
    pub fn place_rows(&mut self, attempt: i64, sender: Option<i64>, now_ms: i64) -> bool {
        if self.contains(attempt) {
            return false;
        }
        let entry = AttemptEntry {
            attempt,
            by: PlacedBy::Rows,
            first_seen_ms: now_ms,
        };
        let at = match (sender.and_then(|sender| self.position(sender)), self.entries.last()) {
            (Some(at), _) => at,
            (None, Some(newest)) if attempt < newest.attempt => self.entries.len() - 1,
            (None, _) => self.entries.len(),
        };
        self.entries.insert(at, entry);
        true
    }

    /// Places the attempts of `stored` that the order does not list, as a reader of the store takes
    /// them: just before the newest listed attempt, whatever placed it, by number among such; with no
    /// attempt listed, by number. This is the rule of Python's reader (`evidence._attempt_place`),
    /// so both engines read one store in one order (BUG-08, wave AO). Attempt numbers order nothing
    /// else here (contract 1). Until then the reader used `place_rows` with no sender, the live rule
    /// for rows of a sender older than claims, which puts an attempt numbered above the newest after
    /// it: a clock ahead then made an earlier attempt the newest for the Rust reader alone.
    pub fn place_unlisted(&mut self, stored: &[i64]) {
        let mut unlisted: Vec<i64> = stored
            .iter()
            .copied()
            .filter(|attempt| !self.contains(*attempt))
            .collect();
        unlisted.sort_unstable();
        unlisted.dedup();
        let at = self.entries.len().saturating_sub(1);
        self.entries.splice(
            at..at,
            unlisted.into_iter().map(|attempt| AttemptEntry {
                attempt,
                by: PlacedBy::Rows,
                first_seen_ms: 0,
            }),
        );
    }

    /// What reports say of the order: `first_seen` when the store's file has kept it from the
    /// start, `numeric` when the store has no file, `numeric_then_first_seen` when the file began
    /// with attempts stored before it.
    pub fn kind(&self) -> &'static str {
        if !self.on_disk {
            "numeric"
        } else if self.entries.iter().any(|entry| entry.by == PlacedBy::Store) {
            "numeric_then_first_seen"
        } else {
            "first_seen"
        }
    }

    pub fn to_json(&self, run_id: &str, rank: i32) -> serde_json::Value {
        serde_json::json!({
            "schema_version": 1,
            "run_id": run_id,
            "rank": rank,
            "attempts": self.entries.iter().map(|entry| serde_json::json!({
                "attempt": entry.attempt,
                "by": entry.by.as_str(),
                "first_seen_ms": entry.first_seen_ms,
            })).collect::<Vec<_>>(),
        })
    }

    /// The order an `attempts.json` holds; `None` when it is not one (another schema, an attempt
    /// twice, a field missing).
    pub fn from_json(document: &serde_json::Value) -> Option<Self> {
        if document["schema_version"] != 1 {
            return None;
        }
        let mut order = Self {
            entries: Vec::new(),
            on_disk: true,
        };
        for entry in document["attempts"].as_array()? {
            let attempt = entry["attempt"].as_i64()?;
            if order.contains(attempt) {
                return None;
            }
            order.entries.push(AttemptEntry {
                attempt,
                by: PlacedBy::parse(entry["by"].as_str()?)?,
                first_seen_ms: entry["first_seen_ms"].as_i64().unwrap_or(0),
            });
        }
        Some(order)
    }
}

pub(super) fn distinct_attempts(parts: &[StoredPart]) -> Vec<i64> {
    let mut attempts: Vec<i64> = parts.iter().map(|part| part.attempt).collect();
    attempts.sort_unstable();
    attempts.dedup();
    attempts
}

impl Storage {
    /// The attempts a rank has parts of, in numeric order, each once.
    pub async fn stored_attempts(&self, run_id: &str, rank: i32) -> Result<Vec<i64>, Error> {
        Ok(distinct_attempts(&self.list_parts(run_id, rank).await?))
    }

    /// The attempts a rank has rows of, in numeric order, each once: those with parts and those with
    /// `scalars-*` objects (section 4.5), so an attempt that logged only scalar-only records is one
    /// of the rank's attempts in its order (BUG-08, wave AO; until then a folder holding only such
    /// objects was not, and a store read in numeric order left it out of the order the server then
    /// wrote, where Python's reader places it by number). The parts alone are still what
    /// `rank_parts` and `max_step` read (D8).
    pub async fn attempts_with_rows(&self, run_id: &str, rank: i32) -> Result<Vec<i64>, Error> {
        let dir = self.rank_dir(run_id, rank);
        let objects: Vec<_> = self.store.list(Some(&dir)).try_collect().await?;
        let mut attempts: Vec<i64> = objects
            .iter()
            .filter(|object| is_part(&object.location) || is_scalars(&object.location))
            .map(|object| attempt_of(&dir, &object.location))
            .collect();
        attempts.sort_unstable();
        attempts.dedup();
        Ok(attempts)
    }

    fn attempts_path(&self, run_id: &str, rank: i32) -> Path {
        self.rank_dir(run_id, rank).join(ATTEMPTS_FILE)
    }

    /// The rank's `attempts.json` (contract 1), `None` when there is none. A file that cannot be
    /// read as one is logged and taken as none: the rank is then read in numeric order, as a store
    /// written before the file existed, rather than refused for good.
    pub async fn read_attempts(&self, run_id: &str, rank: i32) -> Result<Option<AttemptOrder>, Error> {
        match self.store.get(&self.attempts_path(run_id, rank)).await {
            Ok(response) => {
                let bytes = response.bytes().await?;
                let order = serde_json::from_slice(&bytes)
                    .ok()
                    .and_then(|document| AttemptOrder::from_json(&document));
                if order.is_none() {
                    crate::say_err!(
                        "tensorquill-server: {ATTEMPTS_FILE} of {run_id} rank {rank} cannot be read; its attempts are taken in numeric order"
                    );
                }
                Ok(order)
            }
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// Replaces the rank's `attempts.json` with `order`.
    pub async fn write_attempts(&self, run_id: &str, rank: i32, order: &AttemptOrder) -> Result<(), Error> {
        let bytes = Bytes::from(serde_json::to_vec_pretty(&order.to_json(run_id, rank))?);
        self.store
            .put(&self.attempts_path(run_id, rank), PutPayload::from(bytes.clone()))
            .await?;
        self.offer(|| CatalogEvent::Attempts {
            run_id: run_id.to_string(),
            rank,
        });
        Ok(())
    }

    /// The order of a rank's attempts, oldest first, as every reader of the store takes it: its
    /// `attempts.json`, with any attempt stored but not in the file just before the newest, by number
    /// among such (`AttemptOrder::place_unlisted`). With no file, the stored attempts in numeric
    /// order (`kind` says `numeric`). The stored attempts are those with parts or `scalars-*`
    /// objects (`attempts_with_rows`).
    pub async fn attempt_order(&self, run_id: &str, rank: i32) -> Result<AttemptOrder, Error> {
        let stored = self.attempts_with_rows(run_id, rank).await?;
        self.order_of(run_id, rank, stored).await
    }

    /// `attempt_order` for attempts already listed.
    pub(super) async fn order_of(&self, run_id: &str, rank: i32, stored: Vec<i64>) -> Result<AttemptOrder, Error> {
        Ok(match self.read_attempts(run_id, rank).await? {
            Some(mut order) => {
                order.place_unlisted(&stored);
                order
            }
            None => AttemptOrder::legacy(&stored, None),
        })
    }
}
