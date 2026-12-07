//! Section 3.1's buckets (Q8): every point of a series when there are no more than `limit`, otherwise each bucket's
//! first, last, lowest and highest point (`downsample`, `point_number`), and [`Bucketer`], a pass of a series that
//! puts the training points in the series' order, with the scalar-only points merged in, into those buckets as
//! they come, holding no more than the buckets need.
//!
//! It uses the scalar feed of its sibling `scalars`, `Json` of `json` and the series' key of `series`.

use std::collections::{BTreeMap, BTreeSet};

use super::json::Json;
use super::series::{Disorder, SeriesKey};

#[cfg(test)]
use super::scalars::MapFeed;
use super::scalars::ScalarFeed;

/// The number a point is ordered by in the buckets: a Boolean as 0 or 1, a string (the SDK's "nan",
/// "inf", "-inf", or any other) and anything else not a number as non-finite, as the contract test's
/// `series` takes any string.
pub(super) fn point_number(value: &Json) -> f64 {
    match value {
        Json::Bool(value) => f64::from(u8::from(*value)),
        other => other.as_f64().unwrap_or(f64::NAN),
    }
}

/// Section 3.1's buckets (Q8): every point when there are no more than `limit`; otherwise
/// `B = (limit - 2) / 3` buckets by position, each keeping its lowest finite value, its highest finite
/// value and its first non-finite value (first occurrence on ties), with the first and last points.
/// Returns the positions kept, in order, and `B` (none when not downsampled). The rule of
/// `series` in `sdk/tests/test_wave_an_contract.py`.
pub fn downsample(values: &[f64], limit: usize) -> (Vec<usize>, Option<usize>) {
    let n = values.len();
    if n <= limit {
        return ((0..n).collect(), None);
    }
    let buckets = (limit.saturating_sub(2) / 3).max(1);
    let mut kept = BTreeSet::from([0, n - 1]);
    for bucket in 0..buckets {
        let (lo, hi) = (bucket * n / buckets, (bucket + 1) * n / buckets);
        let (mut low, mut high, mut odd): (Option<usize>, Option<usize>, Option<usize>) = (None, None, None);
        for at in lo..hi {
            let value = values[at];
            if !value.is_finite() {
                odd = odd.or(Some(at));
                continue;
            }
            if low.is_none_or(|low| value < values[low]) {
                low = Some(at);
            }
            if high.is_none_or(|high| value > values[high]) {
                high = Some(at);
            }
        }
        kept.extend([low, high, odd].into_iter().flatten());
    }
    (kept.into_iter().collect(), Some(buckets))
}

/// A point a bucket keeps: its position, its number, its attempt, its step and its value.
type Kept = (usize, f64, i64, i64, Json);

/// A pass of a series: the training points in the series' order with the scalar-only points merged in,
/// downsampled as they come by `downsample`'s rule over the `n` positions the first pass counted (or,
/// counting, only counted). Holds the points kept and one bucket's three candidates.
pub(super) struct Bucketer<'a> {
    n: usize,
    counting: bool,
    pub(super) buckets: Option<usize>,
    /// Points given so far, the next one's position.
    pub(super) seen: usize,
    last: Option<SeriesKey>,
    /// A training point came at or before the one before it: the series is read again, held.
    pub(super) disorder: bool,
    scalars: Box<dyn ScalarFeed + 'a>,
    bucket: usize,
    bucket_end: usize,
    low: Option<Kept>,
    high: Option<Kept>,
    odd: Option<Kept>,
    kept: BTreeMap<usize, (i64, i64, Json)>,
}

impl<'a> Bucketer<'a> {
    #[cfg(test)]
    pub(super) fn new(n: usize, limit: usize, scalars: BTreeMap<SeriesKey, (i64, i64, Json)>) -> Bucketer<'static> {
        Bucketer::with_feed(n, limit, Box::new(MapFeed(scalars.into_iter().peekable())))
    }

    pub(super) fn with_feed(n: usize, limit: usize, scalars: Box<dyn ScalarFeed + 'a>) -> Self {
        let buckets = (n > limit).then(|| (limit.saturating_sub(2) / 3).max(1));
        let mut bucketer = Self {
            n,
            counting: false,
            buckets,
            seen: 0,
            last: None,
            disorder: false,
            scalars,
            bucket: 0,
            bucket_end: 0,
            low: None,
            high: None,
            odd: None,
            kept: BTreeMap::new(),
        };
        bucketer.bucket_end = bucketer.end_of(0);
        bucketer
    }

    /// A pass that only counts the merged points.
    pub(super) fn counting(scalars: Box<dyn ScalarFeed + 'a>) -> Self {
        let mut bucketer = Self::with_feed(usize::MAX, usize::MAX, scalars);
        bucketer.counting = true;
        bucketer
    }

    /// The feed's own failure, after `finish`.
    pub(super) fn feed_result(&mut self) -> Result<(), Disorder> {
        match self.scalars.stopped() {
            Some(disorder) => Err(disorder),
            None => Ok(()),
        }
    }

    /// The position after bucket `bucket`'s last: `(bucket + 1) * n / B`.
    fn end_of(&self, bucket: usize) -> usize {
        let buckets = self.buckets.unwrap_or(1) as u128;
        ((bucket as u128 + 1) * self.n as u128 / buckets) as usize
    }

    /// A training point; a scalar-only point at its key stands over it.
    pub(super) fn training(&mut self, key: SeriesKey, attempt: i64, step: i64, value: Json) {
        if self.disorder {
            return;
        }
        if self.last.is_some_and(|last| key <= last) {
            self.disorder = true;
            return;
        }
        self.last = Some(key);
        while self.scalars.peek().is_some_and(|at| at < key) {
            if let Some(((_, step), attempt, value)) = self.scalars.take() {
                self.emit(attempt, step, value);
            }
        }
        if self.scalars.peek() == Some(key) {
            if let Some((_, attempt, value)) = self.scalars.take() {
                self.emit(attempt, step, value);
            }
        } else {
            self.emit(attempt, step, value);
        }
    }

    /// The scalar-only points after the last training point, and the last bucket.
    pub(super) fn finish(&mut self) {
        if self.disorder {
            return;
        }
        while let Some(((_, step), attempt, value)) = self.scalars.take() {
            self.emit(attempt, step, value);
        }
        self.close();
    }

    fn emit(&mut self, attempt: i64, step: i64, value: Json) {
        let at = self.seen;
        self.seen += 1;
        if self.counting {
            return;
        }
        if at >= self.n {
            // More points than counted (the store changed between the passes): read again, held.
            return;
        }
        if self.buckets.is_none() {
            self.kept.insert(at, (attempt, step, value));
            return;
        }
        while at >= self.bucket_end {
            self.close();
            self.bucket += 1;
            self.bucket_end = self.end_of(self.bucket);
        }
        if at == 0 || at + 1 == self.n {
            self.kept.insert(at, (attempt, step, value.clone()));
        }
        let number = point_number(&value);
        if !number.is_finite() {
            if self.odd.is_none() {
                self.odd = Some((at, number, attempt, step, value));
            }
            return;
        }
        if self.low.as_ref().is_none_or(|low| number < low.1) {
            self.low = Some((at, number, attempt, step, value.clone()));
        }
        if self.high.as_ref().is_none_or(|high| number > high.1) {
            self.high = Some((at, number, attempt, step, value));
        }
    }

    fn close(&mut self) {
        for (at, _, attempt, step, value) in [self.low.take(), self.high.take(), self.odd.take()]
            .into_iter()
            .flatten()
        {
            self.kept.insert(at, (attempt, step, value));
        }
    }

    pub(super) fn points(self) -> Vec<(i64, i64, Json)> {
        self.kept.into_values().collect()
    }
}
