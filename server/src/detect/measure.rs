//! The four measurements of `DETECTOR_RULES_CONTRACT.md`, part 6: `gradient_trend`,
//! `attention_trends`, `update_trends` and `weight_jumps`, each a block of numbers in the rank's
//! report, as `head_trends` is.
//!
//! They are descriptions. No rule reads them, they change no run state, no incident, no
//! `kind_checks` entry and no `not_checked` entry, and no line is drawn on them. A block is in the
//! report only when the rows hold what it reads; otherwise its key is absent (never `null`, never
//! an empty object).
//!
//! The arithmetic and its order are those of `trend`, `gradient_trend`, `attention_trends`,
//! `update_trends` and `weight_jumps` in `sdk/tests/fixtures/rules/make_cases.py`, the page's rules
//! written plainly. Python sorts the records by step first; the rows come here in step order
//! (see [`RankDetectors::observe`](super::RankDetectors::observe)), rows of one step in the order
//! given, as Python's stable sort leaves them.
//!
//! What each keeps:
//!
//! - The two trends need every point of their series, since the median of the first third moves
//!   as the series grows: one step and one value per row with a total gradient norm, and per
//!   attention module one per probe that read its largest logit. Every path keeps them, the live
//!   server's detectors too (the author's decision of Nov 21, 2026), so the live report's blocks
//!   are `detect`'s on the same rows, with the same absence rules. Beside them each series keeps the
//!   values of its two thirds once more, split at their middles ([`Middle`]), from its second report
//!   on, so that a report finds the medians from the points added since the last one (lane DC, Nov
//!   29, 2026). Measured with a counting allocator on rows of a step, a loss and a total gradient
//!   norm, each norm distinct: a rank held 16.8 MB at 1,000,000 steps before (16 bytes a point, its
//!   step and its value) and 31.9 MB after, so the middles add about 15 bytes a point; both grow with
//!   the points held, and nothing bounds them but the run's length.
//! - `update_trends` keeps each parameter's last [`WINDOW`] finite update sizes and its lowest
//!   ratio so far, and `weight_jumps` the previous weight check's norms and each tensor's largest
//!   change so far. Both are bounded by the number of parameters.

use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, VecDeque};

use arrow::array::Array;
use serde_json::{json, Value};

use super::{flag, median, value, AttentionStats, Columns, SCORE_MIN};

/// Points a trend needs (`TREND_MIN` in `make_cases.py`).
pub const TREND_MIN: usize = 6;
/// Entries a measurement lists (`LISTED`).
pub const LISTED: usize = 10;
/// Earlier records of a parameter whose median its update size is set against (`WINDOW`).
pub const WINDOW: usize = 50;

/// Whether the two trends' series are kept. Always true in the product: no option, configuration
/// key or environment variable reaches it. It is set to false only in a copy built to measure what
/// the series cost (lane AD10's baseline), never in a build that is shipped.
const KEEP_TREND_SERIES: bool = true;

/// The robust local trend (`trend` in `make_cases.py`): a line through the median of the first
/// third of the values and the median of the last third, each placed at the median of its own
/// step numbers, which are the series' actual steps. None under [`TREND_MIN`] points, or when the
/// two thirds' step medians do not increase. `growth` and `per_100_steps` are null when the first
/// third's median is not above zero.
///
/// This is the whole-series form, each median found again over its whole third. [`Series::trend`]
/// takes it for a series' first trend, and from its second finds the same four medians from what it
/// kept since its last report; this form is the oracle its tests compare that with, bit for bit.
pub(super) fn trend(steps: &[i64], values: &[f64], scratch: &mut Vec<f64>) -> Option<serde_json::Map<String, Value>> {
    let n = values.len();
    if n < TREND_MIN {
        return None;
    }
    let k = third(n);
    let (left_step, right_step) = step_middles(steps, k, scratch);
    let left = whole_median(&mut values[..k].iter().copied(), scratch);
    let right = whole_median(&mut values[n - k..].iter().copied(), scratch);
    line(steps, n, [left_step, left, right_step, right])
}

/// The length of a third of a series of `n` points, as `trend` in `make_cases.py` takes it: at least
/// one point. A series of no point has no third.
fn third(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        (n / 3).max(1)
    }
}

/// [`median`] of the values `of` gives, copied into `scratch`.
fn whole_median(of: &mut dyn Iterator<Item = f64>, scratch: &mut Vec<f64>) -> f64 {
    scratch.clear();
    scratch.extend(of);
    median(scratch)
}

/// The medians of the steps of the first and the last `k` points, each as [`median`] finds it
/// over the steps as `f64`.
fn step_middles(steps: &[i64], k: usize, scratch: &mut Vec<f64>) -> (f64, f64) {
    let n = steps.len();
    (
        whole_median(&mut steps[..k].iter().map(|step| *step as f64), scratch),
        whole_median(&mut steps[n - k..].iter().map(|step| *step as f64), scratch),
    )
}

/// [`median`] of `steps` as `f64`, read off steps that never go down: the middle one, or the
/// mean of the middle two in [`median`]'s order, the lower first. A cast from `i64` to `f64`
/// never reverses two steps' order, so the middle of the sorted casts is the cast of the middle.
fn sorted_step_median(steps: &[i64]) -> f64 {
    let mid = steps.len() / 2;
    if steps.len() % 2 == 1 {
        steps[mid] as f64
    } else {
        (steps[mid - 1] as f64 + steps[mid] as f64) / 2.0
    }
}

/// The trend's block from its four medians `[left_step, left, right_step, right]`, or None when
/// the two thirds' step medians do not increase.
fn line(
    steps: &[i64],
    n: usize,
    [left_step, left, right_step, right]: [f64; 4],
) -> Option<serde_json::Map<String, Value>> {
    if right_step - left_step <= 0.0 {
        return None;
    }
    let slope = (right - left) / (right_step - left_step);
    let positive = left > 0.0;
    let found = json!({
        "points": n,
        "first_step": steps[0],
        "last_step": steps[n - 1],
        "first": left,
        "last": right,
        "growth": positive.then(|| right / left),
        "per_100_steps": positive.then(|| 100.0 * slope / left),
    });
    match found {
        Value::Object(found) => Some(found),
        _ => unreachable!("a trend is an object"),
    }
}

/// A value's place in `f64::total_cmp`'s order, as an integer: two values compare as their keys do,
/// and two values with one key have the same bits. The same transformation `total_cmp` makes, and
/// it is its own inverse ([`value_of`]).
fn key(value: f64) -> i64 {
    let bits = value.to_bits() as i64;
    bits ^ (((bits >> 63) as u64) >> 1) as i64
}

/// The value whose [`key`] is `key`.
fn value_of(key: i64) -> f64 {
    f64::from_bits((key ^ (((key >> 63) as u64) >> 1) as i64) as u64)
}

/// A multiset of values split at its middle, in `f64::total_cmp`'s order, so that its [`median`]
/// is read without a pass over it: `lower` holds the smallest `len / 2` values and `upper` the
/// rest, each value by its [`key`] with a count. Adding or taking out one value costs a few steps
/// of two B-trees, whatever the length; each value held takes one entry (or one more count).
#[derive(Default)]
pub(super) struct Middle {
    lower: BTreeMap<i64, u32>,
    upper: BTreeMap<i64, u32>,
    lower_len: usize,
    upper_len: usize,
}

impl Middle {
    /// A middle holding `values`, built from them sorted: for a series taken up from nothing or
    /// after a gap as long as a third, which would otherwise be put in one value at a time.
    pub(super) fn of(values: &[f64]) -> Self {
        let mut keys: Vec<i64> = values.iter().copied().map(key).collect();
        keys.sort_unstable();
        let counted = |keys: &[i64]| -> BTreeMap<i64, u32> {
            let mut counts: Vec<(i64, u32)> = Vec::new();
            for key in keys {
                match counts.last_mut() {
                    Some((last, count)) if last == key => *count += 1,
                    _ => counts.push((*key, 1)),
                }
            }
            counts.into_iter().collect()
        };
        let lower_len = keys.len() / 2;
        Self {
            lower: counted(&keys[..lower_len]),
            upper: counted(&keys[lower_len..]),
            lower_len,
            upper_len: keys.len() - lower_len,
        }
    }

    fn add(half: &mut BTreeMap<i64, u32>, key: i64) {
        *half.entry(key).or_insert(0) += 1;
    }

    fn take(half: &mut BTreeMap<i64, u32>, key: i64) {
        match half.get_mut(&key) {
            Some(count) if *count > 1 => *count -= 1,
            Some(_) => {
                half.remove(&key);
            }
            None => unreachable!("a value taken out of a middle is in it"),
        }
    }

    /// Whether a value of `key` belongs in (or is held in) `lower`: every value there is at or
    /// below its largest, every value in `upper` at or above it.
    fn in_lower(&self, key: i64) -> bool {
        self.lower.last_key_value().is_some_and(|(largest, _)| key <= *largest)
    }

    /// Adds `value`; `visited` counts it and each value moved between the halves.
    pub(super) fn insert(&mut self, value: f64, visited: &mut u64) {
        let key = key(value);
        if self.in_lower(key) {
            Self::add(&mut self.lower, key);
            self.lower_len += 1;
        } else {
            Self::add(&mut self.upper, key);
            self.upper_len += 1;
        }
        *visited += 1;
        self.balance(visited);
    }

    /// Takes out one value with `value`'s bits, which the middle holds; `visited` counts it and
    /// each value moved between the halves.
    pub(super) fn remove(&mut self, value: f64, visited: &mut u64) {
        let key = key(value);
        if self.in_lower(key) {
            Self::take(&mut self.lower, key);
            self.lower_len -= 1;
        } else {
            Self::take(&mut self.upper, key);
            self.upper_len -= 1;
        }
        *visited += 1;
        self.balance(visited);
    }

    /// Moves values between the halves until `lower` holds `len / 2` of them.
    fn balance(&mut self, visited: &mut u64) {
        let target = (self.lower_len + self.upper_len) / 2;
        while self.lower_len > target {
            let (&largest, _) = self.lower.last_key_value().expect("lower holds a value");
            Self::take(&mut self.lower, largest);
            Self::add(&mut self.upper, largest);
            self.lower_len -= 1;
            self.upper_len += 1;
            *visited += 1;
        }
        while self.lower_len < target {
            let (&smallest, _) = self.upper.first_key_value().expect("upper holds a value");
            Self::take(&mut self.upper, smallest);
            Self::add(&mut self.lower, smallest);
            self.upper_len -= 1;
            self.lower_len += 1;
            *visited += 1;
        }
    }

    /// [`median`] of the values held, which are at least one: the smallest of `upper` when the
    /// length is odd, and otherwise the mean of the largest of `lower` and the smallest of `upper`,
    /// in that order, as [`median`] adds them.
    pub(super) fn median(&self) -> f64 {
        let (&high, _) = self
            .upper
            .first_key_value()
            .expect("a middle of no value has no median");
        if (self.lower_len + self.upper_len) % 2 == 1 {
            return value_of(high);
        }
        let (&low, _) = self.lower.last_key_value().expect("an even length is at least two");
        (value_of(low) + value_of(high)) / 2.0
    }
}

/// What [`Series::trend`] keeps to find the two thirds' value medians without a pass over them:
/// the values of the first third and of the last, of the series as it was at its first `taken`
/// points. The first third only gains points as the series grows (its length, [`third`], never
/// goes down), and both ends of the last third only move on.
#[derive(Default)]
struct Thirds {
    taken: usize,
    first: Middle,
    last: Middle,
}

impl Thirds {
    /// Brings the two thirds to the series' first `values.len()` points; returns the values
    /// visited. From nothing, or past a gap of a third or more, both are built again from their
    /// values sorted, which costs less than putting each value in (on an Apple M1 Pro, 1,000,000
    /// points taken up one at a time took 340 ms).
    fn take_up(&mut self, values: &[f64]) -> u64 {
        let (was, now) = (self.taken, values.len());
        let (k_was, k_now) = (third(was), third(now));
        if was == 0 || now - was >= k_now {
            self.first = Middle::of(&values[..k_now]);
            self.last = Middle::of(&values[now - k_now..]);
            self.taken = now;
            return 2 * k_now as u64;
        }
        let mut visited = 0;
        for value in &values[k_was..k_now] {
            self.first.insert(*value, &mut visited);
        }
        // The new points join the last third before the oldest leave it, so no half runs dry.
        for value in &values[was..now] {
            self.last.insert(*value, &mut visited);
        }
        for value in &values[was - k_was..now - k_now] {
            self.last.remove(*value, &mut visited);
        }
        self.taken = now;
        visited
    }
}

/// Python's order of two keys that are never NaN: equal values (0.0 and -0.0 among them) are
/// equal, and the name then decides.
fn by(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

/// A trend found for a series of a given length (`None` when the series had no trend).
type Found = (usize, Option<serde_json::Map<String, Value>>);

/// One series of steps and values, with the trend last found for it.
///
/// The trend is memoized (wave AF, after lane D's server changes): a series only grows at its end
/// between [`clear`](Self::clear)s, so its length says which points the trend was found from, and a
/// report finds the trend again only for a series that received a point since. A series that did
/// receive one has new medians, since the median of its first third moves as it grows. Since lane DC
/// (Nov 29, 2026) they are found from [`Thirds`], which takes up only the points added since the
/// last report, from the series' second trend on (its first is found from the whole series); a pass
/// over the whole thirds at every report made each report's work grow with the rank's history.
#[derive(Default)]
pub(super) struct Series {
    steps: Vec<i64>,
    values: Vec<f64>,
    /// Whether a step was pushed below the one before it. The steps' medians are then found from a
    /// pass over each third, as before lane DC, at a cost that grows with the series. No path seen
    /// gives that: the server stores a row only when its step is above the attempt's last
    /// (`keep_new_rows` in `ingest.rs`), a rebuild reads the rows that count attempt by attempt with
    /// each earlier attempt cut at a later one's first step, and `judge` puts each attempt's rows in
    /// step order ([`RankDetectors::observe`](super::RankDetectors::observe)).
    unordered: bool,
    found: RefCell<Option<Found>>,
    /// None until the series' first trend is found, which is found from the whole series: a series
    /// judged once (`tensorquill-server detect`, a rebuild's report) then builds no middles.
    thirds: RefCell<Option<Thirds>>,
}

impl Series {
    pub(super) fn push(&mut self, step: i64, value: f64) {
        self.unordered |= self.steps.last().is_some_and(|last| step < *last);
        self.steps.push(step);
        self.values.push(value);
    }

    pub(super) fn clear(&mut self) {
        self.steps.clear();
        self.values.clear();
        self.unordered = false;
        self.found.replace(None);
        self.thirds.replace(None);
    }

    /// The trend of the series, as [`trend`] finds it from the whole series, found again only when
    /// the series has points it did not have when it was last found; `computed` counts the times it
    /// is, and `visited` the values the two thirds' middles took in, gave up or moved.
    pub(super) fn trend(
        &self,
        scratch: &mut Vec<f64>,
        computed: &Cell<u64>,
        visited: &Cell<u64>,
    ) -> Option<serde_json::Map<String, Value>> {
        let n = self.values.len();
        if let Some((at, found)) = self.found.borrow().as_ref() {
            if *at == n {
                return found.clone();
            }
        }
        computed.set(computed.get() + 1);
        let found = self.find(scratch, visited);
        self.found.replace(Some((n, found.clone())));
        found
    }

    fn find(&self, scratch: &mut Vec<f64>, visited: &Cell<u64>) -> Option<serde_json::Map<String, Value>> {
        let n = self.values.len();
        if n < TREND_MIN {
            return None;
        }
        #[cfg(test)]
        if WHOLE_SERIES.with(Cell::get) {
            return trend(&self.steps, &self.values, scratch);
        }
        let mut thirds = self.thirds.borrow_mut();
        if thirds.is_none() {
            // The first trend: one pass over the thirds costs less than building their middles,
            // and a series judged once is never asked again.
            *thirds = Some(Thirds::default());
            visited.set(visited.get() + 4 * third(n) as u64);
            return trend(&self.steps, &self.values, scratch);
        }
        drop(thirds);
        line(&self.steps, n, self.middles(scratch, visited))
    }

    /// The four medians of the trend, `[left_step, left, right_step, right]`, of a series of at
    /// least one point: of the steps and of the values of the first third and of the last.
    pub(super) fn middles(&self, scratch: &mut Vec<f64>, visited: &Cell<u64>) -> [f64; 4] {
        let n = self.values.len();
        let k = third(n);
        let (left_step, right_step) = if self.unordered {
            visited.set(visited.get() + 2 * k as u64);
            step_middles(&self.steps, k, scratch)
        } else {
            (
                sorted_step_median(&self.steps[..k]),
                sorted_step_median(&self.steps[n - k..]),
            )
        };
        let mut thirds = self.thirds.borrow_mut();
        let thirds = thirds.get_or_insert_with(Thirds::default);
        visited.set(visited.get() + thirds.take_up(&self.values));
        [left_step, thirds.first.median(), right_step, thirds.last.median()]
    }
}

#[cfg(test)]
thread_local! {
    /// Set by lane DC's tests on their own thread: every trend is then found by the whole-series
    /// form ([`trend`]), so that a report can be set beside the one the incremental form gives.
    pub(super) static WHOLE_SERIES: Cell<bool> = const { Cell::new(false) };
}

/// A parameter's update sizes: its last [`WINDOW`] finite values, and its lowest ratio so far as
/// `(ratio, step, baseline, update_rms)`.
#[derive(Default)]
struct UpdateHistory {
    past: VecDeque<f64>,
    lowest: Option<Lowest>,
}

/// A parameter's lowest update so far: `(ratio, step, baseline, update_rms)`.
type Lowest = (f64, i64, f64, f64);

/// A tensor's largest change between two consecutive weight checks, as
/// `(ratio, step, previous_step, before, after)`.
type Jump = (f64, i64, i64, f64, f64);

/// A module's trend as `attention_trends` sorts it: its growth, its name, and the trend.
type Listed<'a> = (Option<f64>, &'a str, serde_json::Map<String, Value>);

/// The state of the four measurements over a rank's rows.
#[derive(Default)]
pub(super) struct Measurements {
    /// Set only by tests ([`RankDetectors::without_trend_series`](super::RankDetectors)): the two
    /// trends' series are not kept, and neither block is written.
    pub(super) no_series: bool,
    /// Whether any row so far had `clip_grad_norm`: the trend is read from it from then on.
    clips: bool,
    gradient: Series,
    /// Each attention module's largest logit, probe by probe.
    attention: HashMap<String, Series>,
    updates: HashMap<String, UpdateHistory>,
    /// Rows with a non-empty `weight_norms`, the last one's attempt, step and norms (a norm that is
    /// not finite is None), and each tensor's largest change.
    checks: u64,
    previous: Option<(i64, i64, HashMap<String, Option<f64>>)>,
    jumps: HashMap<String, Jump>,
    scratch: Vec<f64>,
    /// How many times a report found a series' trend (each call of [`trend`] at report time), for
    /// the test that a report finds no trend again for a series with no new point.
    computed: Cell<u64>,
    /// How many points of the two trends' series the reports have visited, for lane DC's test that a
    /// report's work does not grow with the rank's history.
    visited: Cell<u64>,
}

impl Measurements {
    /// Reads one row that counts (after the attempt's cutoff), every row of it but the probe,
    /// which [`probe`](Self::probe) is given.
    pub(super) fn row(&mut self, attempt: i64, step: i64, columns: &Columns, row: usize) {
        self.gradient_row(step, columns, row);
        self.update_row(step, columns, row);
        self.weight_row(attempt, step, columns, row);
    }

    /// `gradient_trend`'s series: `clip_grad_norm` once any row has it, as Python reads it for every
    /// record when one has it (so the rows before clipping began have none and are left out),
    /// `grad_norm` before that; a skipped step and a value that is not finite are left out.
    fn gradient_row(&mut self, step: i64, columns: &Columns, row: usize) {
        if self.no_series || !KEEP_TREND_SERIES {
            return;
        }
        if !self.clips && value(columns.clip_grad_norm, row).is_some() {
            self.clips = true;
            self.gradient.clear();
        }
        if flag(columns.step_skipped, row) {
            return;
        }
        let norm = value(
            if self.clips {
                columns.clip_grad_norm
            } else {
                columns.grad_norm
            },
            row,
        );
        if let Some(norm) = norm.filter(|norm| norm.is_finite()) {
            self.gradient.push(step, norm);
        }
    }

    /// One probe's attention modules, read whether or not the probe says `error`, as Python's
    /// `attention_trends` reads them. Of a module named twice, the last entry counts, as
    /// `json.loads` keeps it.
    pub(super) fn probe(&mut self, step: i64, attention: &[(std::borrow::Cow<'_, str>, AttentionStats)]) {
        if self.no_series || !KEEP_TREND_SERIES {
            return;
        }
        let mut last: BTreeMap<&str, Option<f64>> = BTreeMap::new();
        for (name, stats) in attention {
            last.insert(name.as_ref(), stats.logit);
        }
        for (name, logit) in last {
            let Some(logit) = logit else { continue };
            match self.attention.get_mut(name) {
                Some(series) => series.push(step, logit),
                None => {
                    let mut series = Series::default();
                    series.push(step, logit);
                    self.attention.insert(name.to_owned(), series);
                }
            }
        }
    }

    /// `update_trends`: each finite `update_rms` against the median of the parameter's last
    /// [`WINDOW`] finite values, from [`SCORE_MIN`] of them on. A row whose `step_skipped` is true,
    /// whoever reported it, is left out: it enters no baseline and gives no ratio (A7, the author's
    /// decision of Nov 22; `WAVE_AJ_CONTRACT.md` section 6). A partial skip is left out whole, since
    /// `step_skipped_part` counts the optimizers skipped and names none, so no parameter's update
    /// can be told applied there, as `update_spike` reads it.
    fn update_row(&mut self, step: i64, columns: &Columns, row: usize) {
        if flag(columns.step_skipped, row) {
            return;
        }
        let Some(sizes) = &columns.update_rms else { return };
        for entry in sizes.row(row) {
            if sizes.values.is_null(entry) {
                continue;
            }
            let now = sizes.values.value(entry);
            if !now.is_finite() {
                continue;
            }
            let name = sizes.keys.value(entry);
            let history = match self.updates.get_mut(name) {
                Some(history) => history,
                None => self.updates.entry(name.to_owned()).or_default(),
            };
            if history.past.len() >= SCORE_MIN {
                self.scratch.clear();
                self.scratch.extend(history.past.iter().copied());
                let base = median(&mut self.scratch);
                if base > 0.0 && history.lowest.is_none_or(|(lowest, ..)| now / base < lowest) {
                    history.lowest = Some((now / base, step, base, now));
                }
            }
            history.past.push_back(now);
            if history.past.len() > WINDOW {
                history.past.pop_front();
            }
        }
    }

    /// `weight_jumps`: a row with a non-empty `weight_norms` is a weight check, and each tensor's
    /// positive finite norm is compared with its norm at the check before, either way, when both
    /// checks are of one attempt: the first check after a reload is the new baseline, and `checks`
    /// counts every check (A10, the author's decision of Nov 22; `WAVE_AJ_CONTRACT.md` section 7).
    fn weight_row(&mut self, attempt: i64, step: i64, columns: &Columns, row: usize) {
        let Some(norms) = &columns.weight_norms else { return };
        let entries = norms.row(row);
        if entries.is_empty() {
            return;
        }
        self.checks += 1;
        let mut current: HashMap<String, Option<f64>> = HashMap::with_capacity(entries.len());
        for entry in entries {
            let norm = Some(norms.values.value(entry)).filter(|norm| !norms.values.is_null(entry) && norm.is_finite());
            current.insert(norms.keys.value(entry).to_owned(), norm);
        }
        if let Some((_, previous_step, before)) = self.previous.as_ref().filter(|(was, ..)| *was == attempt) {
            for (name, after) in &current {
                let (Some(a), Some(b)) = (before.get(name).copied().flatten(), *after) else {
                    continue;
                };
                if a <= 0.0 || b <= 0.0 {
                    continue;
                }
                let ratio = (b / a).max(a / b);
                match self.jumps.get_mut(name) {
                    Some(jump) if ratio > jump.0 => *jump = (ratio, step, *previous_step, a, b),
                    Some(_) => {}
                    None => {
                        self.jumps.insert(name.clone(), (ratio, step, *previous_step, a, b));
                    }
                }
            }
        }
        self.previous = Some((attempt, step, current));
    }

    /// The block `gradient_trend`, or None under [`TREND_MIN`] points.
    fn gradient_trend(&self, scratch: &mut Vec<f64>) -> Option<Value> {
        let mut found = self.gradient.trend(scratch, &self.computed, &self.visited)?;
        let series = if self.clips { "clip_grad_norm" } else { "grad_norm" };
        found.insert("series".into(), json!(series));
        Some(Value::Object(found))
    }

    /// The block `attention_trends`, or None when no module has a trend: the modules with one,
    /// and the [`LISTED`] of largest `growth` (a null growth last), then by name.
    fn attention_trends(&self, scratch: &mut Vec<f64>) -> Option<Value> {
        let mut found: Vec<Listed> = self
            .attention
            .iter()
            .filter_map(|(module, series)| {
                let mut found = series.trend(scratch, &self.computed, &self.visited)?;
                let growth = found["growth"].as_f64();
                found.insert("module".into(), json!(module));
                Some((growth, module.as_str(), found))
            })
            .collect();
        if found.is_empty() {
            return None;
        }
        let key = |growth: Option<f64>| growth.map_or(f64::INFINITY, |growth| -growth);
        found.sort_by(|a, b| by(key(a.0), key(b.0)).then_with(|| a.1.cmp(b.1)));
        let modules = found.len();
        let listed: Vec<Value> = found
            .into_iter()
            .take(LISTED)
            .map(|(_, _, found)| Value::Object(found))
            .collect();
        Some(json!({"statistic": "max_logit", "modules": modules, "listed": listed}))
    }

    /// The block `update_trends`, or None when no row had a finite update size: the parameters
    /// with one, those judged, and the [`LISTED`] lowest ratios, then by name.
    fn update_trends(&self) -> Option<Value> {
        if self.updates.is_empty() {
            return None;
        }
        let mut lowest: Vec<(&str, Lowest)> = self
            .updates
            .iter()
            .filter_map(|(name, history)| Some((name.as_str(), history.lowest?)))
            .collect();
        let judged = lowest.len();
        lowest.sort_by(|a, b| by(a.1 .0, b.1 .0).then_with(|| a.0.cmp(b.0)));
        let lowest: Vec<Value> = lowest
            .into_iter()
            .take(LISTED)
            .map(|(name, (ratio, step, baseline, update_rms))| {
                json!({"name": name, "ratio": ratio, "step": step, "baseline": baseline, "update_rms": update_rms})
            })
            .collect();
        Some(json!({"parameters": self.updates.len(), "judged": judged, "lowest": lowest}))
    }

    /// The block `weight_jumps`, or None with fewer than two weight checks or no tensor compared:
    /// the checks, the tensors compared, and the [`LISTED`] largest changes, then by name.
    fn weight_jumps(&self) -> Option<Value> {
        if self.checks < 2 || self.jumps.is_empty() {
            return None;
        }
        let mut largest: Vec<(&str, Jump)> = self.jumps.iter().map(|(name, jump)| (name.as_str(), *jump)).collect();
        largest.sort_by(|a, b| by(b.1 .0, a.1 .0).then_with(|| a.0.cmp(b.0)));
        let largest: Vec<Value> = largest
            .into_iter()
            .take(LISTED)
            .map(|(name, (ratio, step, previous_step, before, after))| {
                json!({"name": name, "ratio": ratio, "step": step, "previous_step": previous_step,
                       "before": before, "after": after})
            })
            .collect();
        Some(json!({"checks": self.checks, "parameters": self.jumps.len(), "largest": largest}))
    }

    /// How many times a report found a series' trend, since these measurements were made.
    pub(super) fn trend_computations(&self) -> u64 {
        self.computed.get()
    }

    /// How many points of the two trends' series the reports have visited, since these measurements
    /// were made.
    #[cfg(test)]
    pub(super) fn trend_visits(&self) -> u64 {
        self.visited.get()
    }

    /// The blocks the rows hold, by their report keys, in the page's order.
    pub(super) fn blocks(&self) -> Vec<(&'static str, Value)> {
        let mut scratch = Vec::new();
        [
            ("gradient_trend", self.gradient_trend(&mut scratch)),
            ("attention_trends", self.attention_trends(&mut scratch)),
            ("update_trends", self.update_trends()),
            ("weight_jumps", self.weight_jumps()),
        ]
        .into_iter()
        .filter_map(|(name, block)| Some((name, block?)))
        .collect()
    }
}
