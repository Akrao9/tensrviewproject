//! A logged scalar's points (section 5, `WAVE_AL_CONTRACT.md` section 4.6): the scalar-only points of every `scalars-*`
//! object of a rank merged in key order, each key's standing point once ([`ScalarFeed`], `ScalarMerge`), small objects
//! read whole (`SmallScalars`), an object whose steps go back read whole and sorted (`ObjectPoints`), and
//! `merge_scalars`, the points as `merged_scalar_points` gives them.
//!
//! It uses the parent's `StoreReader`, the rank's view of `rank_view`, the cells of `cells`, the sizes of `hold`
//! and parquet's readers.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use futures::StreamExt;
use object_store::path::Path;
use parquet::arrow::ProjectionMask;

use crate::storage::ObjectFile;

use super::error::ReadError;
use super::hold::{SortHold, SMALL_PART, SORTED_POINT_BYTES};
use super::json::Json;
use super::rank_view::RankObject;
use super::series::{Disorder, Point, SeriesKey, SeriesPlan};
use super::{blocking, StoreReader, PARTS_AT_ONCE, SCAN_BATCH_ROWS};

/// The scalar-only points of a series in key order, each key's standing point once (section 5's rule).
pub(super) trait ScalarFeed {
    fn peek(&mut self) -> Option<SeriesKey>;
    fn take(&mut self) -> Option<(SeriesKey, i64, Json)>;
    /// What stopped the feed early, if anything did.
    fn stopped(&mut self) -> Option<Disorder> {
        None
    }
}

/// Scalar-only points already merged in a map (the tests' feed).
#[cfg(test)]
pub(super) struct MapFeed(
    pub(super) std::iter::Peekable<std::collections::btree_map::IntoIter<SeriesKey, (i64, i64, Json)>>,
);

#[cfg(test)]
impl ScalarFeed for MapFeed {
    fn peek(&mut self) -> Option<SeriesKey> {
        self.0.peek().map(|(key, _)| *key)
    }
    fn take(&mut self) -> Option<(SeriesKey, i64, Json)> {
        self.0.next().map(|(key, (attempt, _, value))| (key, attempt, value))
    }
}

/// A scalar-only point of one `scalars-*` object: its key, attempt, `seq` and value.
struct ScalarPoint {
    key: SeriesKey,
    attempt: i64,
    seq: i64,
    value: Json,
}

/// One `scalars-*` object's points in its row order: streamed by its row groups, or (one whose steps go
/// back) read whole and sorted.
enum ObjectPoints {
    Streamed {
        stream: parquet::arrow::async_reader::ParquetRecordBatchStream<ObjectFile>,
        batch: std::collections::VecDeque<ScalarPoint>,
        attempt: i64,
    },
    /// An object whose steps go back, read whole, held compact and sorted.
    Compact {
        steps: Vec<i64>,
        values: Vec<f64>,
        others: HashMap<u32, Json>,
        order: Vec<u32>,
        next: usize,
        attempt: i64,
        first: i64,
    },
    /// A small object's points, read once for both passes, sorted.
    Kept(Arc<Vec<ScalarPoint>>, usize),
}

/// The points of a rank's small `scalars-*` objects (at most `SMALL_PART` bytes each, the shape the
/// writer gives a flush's few values), each read whole once, decoded several at once on threads of
/// their own and sorted, for both passes of a series.
#[derive(Default)]
pub(super) struct SmallScalars(HashMap<usize, Arc<Vec<ScalarPoint>>>);

impl SmallScalars {
    pub(super) fn read(
        reader: &StoreReader,
        handle: &tokio::runtime::Handle,
        plan: &SeriesPlan,
        objects: &[RankObject],
    ) -> Result<Self, ReadError> {
        let mut kept = HashMap::new();
        let mut reads = futures::stream::iter(
            objects
                .iter()
                .enumerate()
                .filter(|(_, object)| object.size <= SMALL_PART),
        )
        .map(|(at, object)| async move {
            let bytes = reader.object_bytes(object).await?;
            let decoder = plan.decoder();
            let attempt = object.attempt;
            let points = blocking(move || {
                let mut points = Vec::new();
                decoder
                    .points(bytes, attempt, true, |step, seq, value| {
                        points.push(ScalarPoint {
                            key: decoder.key(attempt, step),
                            attempt,
                            seq: seq.unwrap_or(i64::MIN),
                            value,
                        })
                    })
                    .map(|_| {
                        points.sort_by_key(|point| (point.key, point.seq));
                        points
                    })
            })
            .await?
            .map_err(|cause| ReadError::unreadable(&object.location, cause))?;
            Ok::<_, ReadError>((at, points))
        })
        .buffered(PARTS_AT_ONCE);
        while let Some(read) = handle.block_on(reads.next()) {
            let (at, points) = read?;
            kept.insert(at, Arc::new(points));
        }
        Ok(Self(kept))
    }
}

/// The scalar-only points of every `scalars-*` object of a rank merged in key order, all objects read at
/// once by their row groups (each holds one row group's columns of the kind and a batch): at one key the
/// point of the later attempt, then of the higher `seq`, stands (`merge_scalars`' rule); of two alike,
/// the one of the object read later.
pub(super) struct ScalarMerge<'a> {
    handle: &'a tokio::runtime::Handle,
    plan: &'a SeriesPlan,
    objects: Vec<ObjectPoints>,
    heads: Vec<Option<ScalarPoint>>,
    last: Vec<Option<SeriesKey>>,
    locations: Vec<Path>,
    heap: std::collections::BinaryHeap<std::cmp::Reverse<(SeriesKey, usize)>>,
    stopped: Option<Disorder>,
}

impl<'a> ScalarMerge<'a> {
    pub(super) fn open(
        reader: &StoreReader,
        handle: &'a tokio::runtime::Handle,
        plan: &'a SeriesPlan,
        objects: &[RankObject],
        small: &SmallScalars,
        sorted_whole: &BTreeSet<usize>,
        hold: &SortHold,
    ) -> Result<Self, ReadError> {
        let cap = hold.cap;
        // What the objects read whole hold together, for the read's one cap.
        let mut held = 0usize;
        let mut opened = Vec::with_capacity(objects.len());
        for (at, object) in objects.iter().enumerate() {
            if let Some(points) = small.0.get(&at) {
                opened.push(ObjectPoints::Kept(Arc::clone(points), 0));
                continue;
            }
            if sorted_whole.contains(&at) {
                // Held compact (a step, a number and its place: `SORTED_POINT_BYTES`), sorted by step,
                // the sort stable: a step's points keep their row order, which is their `seq` order (the
                // writer's), and each is given `first + its row` as its `seq`, which orders it as its own
                // `seq` does among this object's and every other object's of the attempt (their ranges
                // do not meet).
                let bytes = handle.block_on(reader.object_bytes(object))?;
                let (mut steps, mut values, mut others) = (Vec::new(), Vec::new(), HashMap::new());
                let mut points = 0usize;
                plan.points(bytes, object.attempt, true, |step, _, value| {
                    points += 1;
                    if held.saturating_add(points.saturating_mul(SORTED_POINT_BYTES)) > cap {
                        return;
                    }
                    match value {
                        Json::Float(number) => values.push(number),
                        other => {
                            others.insert(values.len() as u32, other);
                            values.push(0.0);
                        }
                    }
                    steps.push(step);
                })
                .map_err(|cause| ReadError::unreadable(&object.location, cause))?;
                if held.saturating_add(points.saturating_mul(SORTED_POINT_BYTES)) > cap {
                    // The read's count: the objects sorted before this one and this one's.
                    return Err(ReadError::out_of_order(held / SORTED_POINT_BYTES + points, cap));
                }
                held += points.saturating_mul(SORTED_POINT_BYTES);
                (hold.charge)(held);
                let mut order: Vec<u32> = (0..steps.len() as u32).collect();
                order.sort_by_key(|at| steps[*at as usize]);
                opened.push(ObjectPoints::Compact {
                    steps,
                    values,
                    others,
                    order,
                    next: 0,
                    attempt: object.attempt,
                    first: object.first,
                });
                continue;
            }
            let file = ObjectFile {
                store: Arc::clone(&reader.store),
                path: object.location.clone(),
                size: object.size,
            };
            let builder = handle
                .block_on(parquet::arrow::ParquetRecordBatchStreamBuilder::new(file))
                .map_err(|error| ReadError::unreadable(&object.location, error))?;
            let wanted: Vec<String> = plan.kind.columns().into_iter().chain(["seq".to_string()]).collect();
            let kept: Vec<usize> = builder
                .schema()
                .fields()
                .iter()
                .enumerate()
                .filter(|(_, field)| wanted.iter().any(|name| name == field.name()))
                .map(|(at, _)| at)
                .collect();
            let mask = ProjectionMask::roots(builder.parquet_schema(), kept);
            let stream = builder
                .with_projection(mask)
                .with_batch_size(SCAN_BATCH_ROWS)
                .build()
                .map_err(|error| ReadError::unreadable(&object.location, error))?;
            opened.push(ObjectPoints::Streamed {
                stream,
                batch: std::collections::VecDeque::new(),
                attempt: object.attempt,
            });
        }
        let mut merge = Self {
            handle,
            plan,
            heads: (0..opened.len()).map(|_| None).collect(),
            last: vec![None; opened.len()],
            objects: opened,
            locations: objects.iter().map(|object| object.location.clone()).collect(),
            heap: std::collections::BinaryHeap::new(),
            stopped: None,
        };
        for at in 0..merge.objects.len() {
            merge.advance(at);
        }
        Ok(merge)
    }

    /// The next point of object `at` into its head and the heap; a key below the object's last stops the
    /// merge (`Disorder::Scalars`), as does a read that fails.
    fn advance(&mut self, at: usize) {
        if self.stopped.is_some() {
            return;
        }
        let (handle, plan) = (self.handle, self.plan);
        let next = match &mut self.objects[at] {
            ObjectPoints::Compact {
                steps,
                values,
                others,
                order,
                next,
                attempt,
                first,
            } => order.get(*next).map(|at| {
                *next += 1;
                let at = *at as usize;
                ScalarPoint {
                    key: plan.key(*attempt, steps[at]),
                    attempt: *attempt,
                    seq: *first + at as i64,
                    value: others.remove(&(at as u32)).unwrap_or(Json::Float(values[at])),
                }
            }),
            ObjectPoints::Kept(points, next) => {
                let point = points.get(*next).map(|point| ScalarPoint {
                    key: point.key,
                    attempt: point.attempt,
                    seq: point.seq,
                    value: point.value.clone(),
                });
                *next += 1;
                point
            }
            ObjectPoints::Streamed { stream, batch, attempt } => loop {
                if let Some(point) = batch.pop_front() {
                    break Some(point);
                }
                match handle.block_on(stream.next()) {
                    None => break None,
                    Some(Err(error)) => {
                        self.stopped = Some(Disorder::Read(ReadError::unreadable(&self.locations[at], error)));
                        break None;
                    }
                    Some(Ok(record)) => {
                        let attempt = *attempt;
                        plan.batch_points(&record, attempt, true, &mut |step, seq, value| {
                            batch.push_back(ScalarPoint {
                                key: plan.key(attempt, step),
                                attempt,
                                seq: seq.unwrap_or(i64::MIN),
                                value,
                            })
                        });
                    }
                }
            },
        };
        if let Some(point) = next {
            if self.last[at].is_some_and(|last| point.key < last) {
                self.stopped = Some(Disorder::Scalars(at));
                return;
            }
            self.last[at] = Some(point.key);
            self.heap.push(std::cmp::Reverse((point.key, at)));
            self.heads[at] = Some(point);
        }
    }
}

impl ScalarFeed for ScalarMerge<'_> {
    fn peek(&mut self) -> Option<SeriesKey> {
        if self.stopped.is_some() {
            return None;
        }
        self.heap.peek().map(|std::cmp::Reverse((key, _))| *key)
    }

    fn take(&mut self) -> Option<(SeriesKey, i64, Json)> {
        if self.stopped.is_some() {
            return None;
        }
        let std::cmp::Reverse((key, first)) = self.heap.pop()?;
        let mut best = self.heads[first].take()?;
        self.advance(first);
        while let Some(std::cmp::Reverse((next, at))) = self.heap.peek().copied() {
            if next != key {
                break;
            }
            self.heap.pop();
            let point = self.heads[at].take()?;
            self.advance(at);
            if (self.plan.position(point.attempt), point.seq) >= (self.plan.position(best.attempt), best.seq) {
                best = point;
            }
        }
        Some((key, best.attempt, best.value))
    }

    fn stopped(&mut self) -> Option<Disorder> {
        self.stopped.take()
    }
}

/// A logged scalar's points (section 5, `WAVE_AL_CONTRACT.md` section 4.6), as `merged_scalar_points`
/// gives them: the training rows' values and the scalar-only rows' points by step; at one step a
/// scalar-only point stands over a training value, and among scalar-only points the later attempt's,
/// then the highest `seq`. Resolved, both kinds of row take the training rows' cutoffs; with
/// `attempts=all` each attempt keeps its own points. The same points as `evidence.scalar_series`.
pub(super) fn merge_scalars(
    points: Vec<Point>,
    all: bool,
    position: &dyn Fn(i64) -> usize,
    keep: &dyn Fn(i64, i64) -> bool,
) -> Vec<(i64, i64, Json)> {
    let (mut training, mut scalar_only): (Vec<Point>, Vec<Point>) = (Vec::new(), Vec::new());
    for point in points.into_iter().filter(|(attempt, step, _, _)| keep(*attempt, *step)) {
        if point.2.is_some() {
            scalar_only.push(point);
        } else {
            training.push(point);
        }
    }
    scalar_only.sort_by_key(|(attempt, _, seq, _)| (position(*attempt), *seq));
    if all {
        let mut by_attempt: BTreeMap<(usize, i64), BTreeMap<i64, Json>> = BTreeMap::new();
        for (attempt, step, _, value) in training.into_iter().chain(scalar_only) {
            by_attempt
                .entry((position(attempt), attempt))
                .or_default()
                .insert(step, value);
        }
        return by_attempt
            .into_iter()
            .flat_map(|((_, attempt), points)| points.into_iter().map(move |(step, value)| (attempt, step, value)))
            .collect();
    }
    training.sort_by_key(|(_, step, _, _)| *step);
    let mut merged: BTreeMap<i64, (i64, Json)> = BTreeMap::new();
    for (attempt, step, _, value) in training.into_iter().chain(scalar_only) {
        merged.insert(step, (attempt, value));
    }
    merged
        .into_iter()
        .map(|(step, (attempt, value))| (attempt, step, value))
        .collect()
}
