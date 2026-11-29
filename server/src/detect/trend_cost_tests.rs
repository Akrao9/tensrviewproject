//! Lane DC (Nov 29, 2026): the detectors' cost with history. A rank's report finds the trends of
//! `gradient_trend` and `attention_trends` (`measure.rs`) from medians of the first and last
//! thirds of series that hold every point of the rank; until this lane each report that followed new
//! points found the four medians again over the whole thirds, so the time to judge one flush grew
//! with the rank's history (on an 8-core Apple M1 Pro under load, Nov 29, 2026, rows of a step, a
//! loss and a total gradient norm: 0.24 ms a flush of 500 rows at 1,000 steps of history, 0.85 ms
//! at 100,000 and 6.0 ms at 1,000,000, the report's trends 73% of it at 100,000).
//!
//! These tests hold the work a report does flat, as a count of the series' points it visits, not as
//! seconds.

use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, Int32Array, Int64Array, StringArray};
use arrow::datatypes::{Field, Schema};
use arrow::record_batch::RecordBatch;

use std::cell::Cell;

use arrow::array::BooleanArray;

use super::measure::{trend, Middle, Series, WHOLE_SERIES};
use super::{judge, median, report, RankDetectors, Thresholds};

/// A small generator of numbers that are the same on every run (xorshift64*).
pub(super) struct Numbers(u64);

impl Numbers {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A number in `0..below`.
    pub(super) fn below(&mut self, below: u64) -> u64 {
        self.next() % below
    }

    /// A number in [0, 1).
    pub(super) fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Rows `steps` of one rank and attempt 1, each with a total gradient norm, and every 100th step a
/// probe of `modules` attention modules with a largest logit each.
fn rows(steps: std::ops::Range<i64>, modules: usize) -> RecordBatch {
    let steps: Vec<i64> = steps.collect();
    let n = steps.len();
    let norms: Vec<f64> = steps
        .iter()
        .map(|step| 1.0 + ((step * 7919) % 1000) as f64 / 1000.0)
        .collect();
    let probes: Vec<Option<String>> = steps
        .iter()
        .map(|step| {
            (step % 100 == 0 && modules > 0).then(|| {
                let entries: Vec<String> = (0..modules)
                    .map(|module| {
                        let logit = 5.0 + ((step * 31 + module as i64 * 17) % 97) as f64 / 10.0;
                        format!(r#""blocks.{module}.attn":{{"max_logit":[{logit},{}]}}"#, logit - 1.0)
                    })
                    .collect();
                format!(r#"{{"attention":{{{}}}}}"#, entries.join(","))
            })
        })
        .collect();
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("schema_version", Arc::new(Int32Array::from(vec![1; n]))),
        ("run_id", Arc::new(StringArray::from(vec!["dc"; n]))),
        ("rank", Arc::new(Int32Array::from(vec![0; n]))),
        ("attempt", Arc::new(Int64Array::from(vec![1; n]))),
        ("step", Arc::new(Int64Array::from(steps))),
        ("grad_norm", Arc::new(Float64Array::from(norms))),
        ("probe_json", Arc::new(StringArray::from(probes))),
    ];
    let fields: Vec<Field> = columns
        .iter()
        .map(|(name, array)| Field::new(*name, array.data_type().clone(), true))
        .collect();
    RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns.into_iter().map(|(_, array)| array).collect(),
    )
    .unwrap()
}

/// The points the reports of `flushes` parts of `part` rows visit, after `history` steps judged
/// the same way (a part appended, then the report made, as `Ingest::detect` does).
fn visits_after(history: i64, part: i64, flushes: i64, modules: usize) -> u64 {
    let mut detectors = RankDetectors::new(&Arc::new(Thresholds::default()));
    let mut at = 0;
    let flush = |detectors: &mut RankDetectors, at: &mut i64| {
        detectors.append(1, &rows(*at..*at + part, modules));
        let _ = report("dc", 0, detectors, 1);
        *at += part;
    };
    while at < history {
        flush(&mut detectors, &mut at);
    }
    let before = detectors.measurements.trend_visits();
    for _ in 0..flushes {
        flush(&mut detectors, &mut at);
    }
    detectors.measurements.trend_visits() - before
}

/// The work of a report's trends after ten times the history is the work it was: what a flush adds
/// to the series, and no more. Each point a flush adds enters the first third's middle at most once
/// and the last third's once, and leaves the last third once, and each of those can move one point
/// from one half of a middle to the other: at most 6 visits a point. Until this lane a report visited
/// every point of both thirds, 4 n / 3 for a series of n points: 4 visits a point of the history,
/// 26,664 for one series of 20,000 points.
#[test]
fn a_reports_work_on_the_trends_does_not_grow_with_the_history() {
    let (part, flushes, modules) = (500, 4, 3);
    let near = visits_after(20_000, part, flushes, modules);
    let far = visits_after(200_000, part, flushes, modules);
    // The points the flushes add: every row's gradient norm, and a probe's logit per module.
    let added = (part * flushes) as u64 + (part * flushes / 100) as u64 * modules as u64;
    assert!(
        near <= 6 * added,
        "{near} visits for {added} points added at 20,000 steps"
    );
    assert!(
        far <= 6 * added,
        "{far} visits for {added} points added at 200,000 steps"
    );
    assert!(
        far <= near + near / 20,
        "{far} visits at 200,000 steps against {near} at 20,000"
    );
}

/// Values a series can hold that order and add in ways a careless median would get wrong: both
/// zeros, both infinities, NaN of either sign and with a payload, the smallest subnormal, and values
/// equal in `==` but not in bits.
fn special(numbers: &mut Numbers) -> f64 {
    const ODD: [f64; 9] = [
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        -f64::NAN,
        f64::MIN_POSITIVE,
        5e-324,
        1.0,
    ];
    let payload = f64::from_bits(0x7FF8_0000_0000_0ABC);
    match numbers.below(12) {
        0..=8 => ODD[numbers.below(9) as usize],
        9 => payload,
        10 => -(numbers.below(4) as f64),
        _ => numbers.unit() * 3.0 - 1.0,
    }
}

/// A value of the kind `kind` (0 to 5): ordinary numbers, few distinct values, runs of one value,
/// a rise, the special values, and all of them mixed.
fn value(kind: u64, at: usize, numbers: &mut Numbers, run: &mut f64) -> f64 {
    match kind {
        0 => 1.0 + numbers.unit(),
        1 => numbers.below(4) as f64 * 0.5,
        2 => {
            if numbers.below(20) == 0 {
                *run = numbers.unit() * 10.0 - 5.0;
            }
            *run
        }
        3 => at as f64 * 1e-3 + numbers.unit() * 1e-4,
        4 => special(numbers),
        _ => match numbers.below(4) {
            0 => special(numbers),
            1 => *run,
            2 => numbers.below(3) as f64,
            _ => numbers.unit(),
        },
    }
}

/// The next step after `last` of the kind `kind` (0 to 5): consecutive steps, steps with gaps,
/// steps written twice, steps past 2^53 (where two steps can cast to one `f64`), negative steps,
/// and steps out of order.
fn next_step(kind: u64, last: i64, numbers: &mut Numbers) -> i64 {
    match kind {
        0 => last + 1,
        1 => last + 1 + numbers.below(1000) as i64,
        2 => last + numbers.below(3) as i64,
        3 => last + numbers.below(3) as i64,
        4 => last + 1 + numbers.below(5) as i64,
        _ => numbers.below(10_000) as i64 - 5_000,
    }
}

fn first_step(kind: u64) -> i64 {
    match kind {
        3 => (1i64 << 53) - 1_000,
        4 => -1_000_000,
        _ => 0,
    }
}

/// The four medians of the whole-series form: each third's steps and values, by [`median`].
fn whole_middles(steps: &[i64], values: &[f64]) -> [f64; 4] {
    let n = values.len();
    let k = if n == 0 { 0 } else { (n / 3).max(1) };
    let of = |mut of: Vec<f64>| median(&mut of);
    [
        of(steps[..k].iter().map(|step| *step as f64).collect()),
        of(values[..k].to_vec()),
        of(steps[n - k..].iter().map(|step| *step as f64).collect()),
        of(values[n - k..].to_vec()),
    ]
}

fn bits(middles: [f64; 4]) -> [u64; 4] {
    middles.map(f64::to_bits)
}

/// A trend as its report writes it: the block's JSON text, or none.
fn text(found: Option<serde_json::Map<String, serde_json::Value>>) -> Option<String> {
    found.map(|found| serde_json::to_string(&found).unwrap())
}

/// [`Middle`] against [`median`] after every one of 30,000 changes: values put in and taken out at
/// random among zeros of both signs, infinities, NaNs and repeated values, compared bit for bit.
#[test]
fn a_middle_gives_the_median_of_what_it_holds_bit_for_bit() {
    let mut numbers = Numbers::new(29);
    let mut middle = Middle::default();
    let mut held: Vec<f64> = Vec::new();
    let mut visited = 0;
    for _ in 0..30_000 {
        if held.is_empty() || numbers.below(5) < 3 {
            let value = special(&mut numbers);
            middle.insert(value, &mut visited);
            held.push(value);
        } else {
            let value = held.swap_remove(numbers.below(held.len() as u64) as usize);
            middle.remove(value, &mut visited);
        }
        if !held.is_empty() {
            let expected = median(&mut held.clone());
            assert_eq!(
                middle.median().to_bits(),
                expected.to_bits(),
                "{} values held",
                held.len()
            );
            assert_eq!(
                Middle::of(&held).median().to_bits(),
                expected.to_bits(),
                "{} held",
                held.len()
            );
        }
    }
}

/// The incremental trend against the whole-series form ([`trend`], the function it replaced), at
/// every length from 1 to 5,000, for each kind of values and each kind of steps: the four medians
/// bit for bit, and the block as JSON text.
#[test]
fn a_series_trend_is_the_whole_series_form_at_every_length() {
    let (computed, visited) = (Cell::new(0), Cell::new(0));
    let mut scratch = Vec::new();
    for value_kind in 0..6 {
        for step_kind in 0..6 {
            let mut numbers = Numbers::new(1 + value_kind * 6 + step_kind);
            let (mut series, mut steps, mut values) = (Series::default(), Vec::new(), Vec::new());
            let (mut step, mut run) = (first_step(step_kind), 1.0);
            let length = if value_kind == 0 || step_kind == 0 {
                5_000
            } else {
                1_500
            };
            for at in 0..length {
                let value = value(value_kind, at, &mut numbers, &mut run);
                series.push(step, value);
                steps.push(step);
                values.push(value);
                step = next_step(step_kind, step, &mut numbers);
                let whole = whole_middles(&steps, &values);
                assert_eq!(
                    bits(series.middles(&mut scratch, &visited)),
                    bits(whole),
                    "values {value_kind}, steps {step_kind}, length {}",
                    at + 1
                );
                assert_eq!(
                    text(series.trend(&mut scratch, &computed, &visited)),
                    text(trend(&steps, &values, &mut scratch)),
                    "values {value_kind}, steps {step_kind}, length {}",
                    at + 1
                );
            }
        }
    }
}

/// The same at random numbers of points between two reports (1 to 1,200, as a flush of one rank
/// gives them), over 30,000 points, and after the series is cleared, as `gradient_trend`'s is
/// when clipping begins.
#[test]
fn a_series_trend_is_the_whole_series_form_at_random_flush_sizes() {
    let (computed, visited) = (Cell::new(0), Cell::new(0));
    let mut scratch = Vec::new();
    for seed in 0..12u64 {
        let mut numbers = Numbers::new(100 + seed);
        let (value_kind, step_kind) = (seed % 6, (seed / 2) % 6);
        let (mut series, mut steps, mut values) = (Series::default(), Vec::new(), Vec::new());
        let (mut step, mut run) = (first_step(step_kind), 1.0);
        let mut at = 0;
        while at < 30_000 {
            if numbers.below(40) == 0 {
                series.clear();
                steps.clear();
                values.clear();
            }
            for _ in 0..1 + numbers.below(1_200) {
                let value = value(value_kind, at, &mut numbers, &mut run);
                series.push(step, value);
                steps.push(step);
                values.push(value);
                step = next_step(step_kind, step, &mut numbers);
                at += 1;
            }
            assert_eq!(
                text(series.trend(&mut scratch, &computed, &visited)),
                text(trend(&steps, &values, &mut scratch)),
                "seed {seed}, {} points",
                values.len()
            );
            assert_eq!(
                bits(series.middles(&mut scratch, &visited)),
                bits(whole_middles(&steps, &values))
            );
        }
    }
}

/// Rows for the engine's comparison: steps with gaps, a total gradient norm drawn from few values
/// (with both zeros) on most rows, a skipped step now and then, `clip_grad_norm` from row
/// `clips_from` on, and a probe of three modules on every seventh row, one module's logit often
/// repeated.
fn engine_rows(numbers: &mut Numbers, from: &mut i64, count: usize, clips_from: i64) -> RecordBatch {
    let mut steps = Vec::new();
    let (mut norms, mut clipped, mut skipped, mut probes) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..count {
        let step = *from;
        *from += 1 + numbers.below(3) as i64;
        steps.push(step);
        let norm = match numbers.below(6) {
            0 => None,
            1 => Some(-0.0),
            2 => Some(0.0),
            _ => Some(numbers.below(8) as f64 * 0.25),
        };
        norms.push(norm);
        clipped.push((step >= clips_from).then(|| numbers.below(5) as f64 * 0.5));
        skipped.push(Some(numbers.below(25) == 0));
        probes.push((numbers.below(7) == 0).then(|| {
            let logits = [
                numbers.below(4) as f64,
                5.0 + numbers.unit(),
                if numbers.below(2) == 0 { 1e300 } else { -1e300 },
            ];
            let modules: Vec<String> = logits
                .iter()
                .enumerate()
                .map(|(module, logit)| format!(r#""m{module}":{{"max_logit":[{logit:e}]}}"#))
                .collect();
            format!(r#"{{"attention":{{{}}}}}"#, modules.join(","))
        }));
    }
    let n = steps.len();
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("schema_version", Arc::new(Int32Array::from(vec![1; n]))),
        ("run_id", Arc::new(StringArray::from(vec!["dc"; n]))),
        ("rank", Arc::new(Int32Array::from(vec![0; n]))),
        ("attempt", Arc::new(Int64Array::from(vec![1; n]))),
        ("step", Arc::new(Int64Array::from(steps))),
        ("grad_norm", Arc::new(Float64Array::from(norms))),
        ("clip_grad_norm", Arc::new(Float64Array::from(clipped))),
        ("step_skipped", Arc::new(BooleanArray::from(skipped))),
        ("probe_json", Arc::new(StringArray::from(probes))),
    ];
    let fields: Vec<Field> = columns
        .iter()
        .map(|(name, array)| Field::new(*name, array.data_type().clone(), true))
        .collect();
    RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns.into_iter().map(|(_, array)| array).collect(),
    )
    .unwrap()
}

/// A report as the server writes it, made with the whole-series form when `whole` is set.
fn report_text(detectors: &RankDetectors, whole: bool) -> String {
    WHOLE_SERIES.with(|flag| flag.set(whole));
    let text = serde_json::to_string_pretty(&report("dc", 0, detectors, 1)).unwrap();
    WHOLE_SERIES.with(|flag| flag.set(false));
    text
}

/// The engine's report with the incremental trends is the report of the whole-series form, byte for
/// byte, after every flush of random size (1 to 900 rows), on the live path (`append`) and on the
/// offline one (`judge` over the rows so far), with clipping beginning part way (which clears the
/// gradient series) and the attention modules' series beside it.
#[test]
fn reports_are_the_whole_series_forms_bytes_at_every_flush() {
    let thresholds = Arc::new(Thresholds::default());
    for seed in 0..4u64 {
        let mut numbers = Numbers::new(500 + seed);
        let clips_from = 2_000 + numbers.below(10_000) as i64;
        let (mut live, mut whole) = (RankDetectors::new(&thresholds), RankDetectors::new(&thresholds));
        let (mut from, mut batches) = (0, Vec::new());
        for flush in 0..40 {
            let count = 1 + numbers.below(900) as usize;
            let batch = engine_rows(&mut numbers, &mut from, count, clips_from);
            live.append(1, &batch);
            whole.append(1, &batch);
            batches.push(batch);
            let text = report_text(&live, false);
            assert_eq!(text, report_text(&whole, true), "seed {seed}, flush {flush}");
            if flush % 8 == 7 {
                let offline = judge(0, &batches, &thresholds).unwrap();
                let again = judge(0, &batches, &thresholds).unwrap();
                assert_eq!(
                    report_text(&offline, false),
                    report_text(&again, true),
                    "seed {seed}, flush {flush}"
                );
            }
        }
        assert!(report_text(&live, false).contains("\"gradient_trend\""));
        assert!(report_text(&live, false).contains("\"attention_trends\""));
    }
}

// --- the live report's trend memoization ---------------------------------------------------------

mod trend_memo {
    //! Lane D of wave AF (Nov 21, 2026): the live report's trend memoization.

    use serde_json::{json, Value};

    use super::super::test_support::stored;
    use super::super::test_support::usual;
    use super::super::{judge, report, RankDetectors};

    const BLOCKS: [&str; 4] = ["gradient_trend", "attention_trends", "update_trends", "weight_jumps"];

    /// A rank's rows at `steps`: a total norm on each step when `norms`, update sizes on each, and a
    /// probe of three attention modules every tenth step when `probes` (module `a.2` only every
    /// fortieth), so parts differ in which series receive points.
    fn rows(steps: std::ops::Range<i64>, norms: bool, probes: bool) -> Vec<Value> {
        steps
            .map(|step| {
                let x = step as f64;
                let wobble = 1.0 + ((step * 37) % 21) as f64 / 100.0;
                let mut record = json!({"attempt": 1, "step": step, "update_rms": {"w": 1e-3 * wobble}});
                if norms {
                    record["grad_norm"] = json!((1.0 + x / 50.0) * wobble);
                }
                if probes && step % 10 == 0 {
                    let mut attention =
                        json!({"a.0": {"max_logit": [2.0 + x / 20.0]}, "a.1": {"max_logit": [3.0 * wobble]}});
                    if step % 40 == 0 {
                        attention["a.2"] = json!({"max_logit": [1.0 + x / 7.0]});
                    }
                    record["probe"] = json!({"attention": attention});
                }
                record
            })
            .collect()
    }

    /// The parts of a run, each with what its rows give: some with every series, some with norms only,
    /// some with nothing a trend reads, and the first ones too short for any trend (absent blocks).
    fn parts() -> Vec<Vec<Value>> {
        vec![
            rows(0..4, true, true),
            rows(4..8, false, false),
            rows(8..30, true, true),
            rows(30..45, false, false),
            rows(45..70, true, false),
            rows(70..120, true, true),
            rows(120..130, false, true),
            rows(130..140, false, false),
            rows(140..200, true, true),
        ]
    }

    /// The memoized live report equals, at every part, the report of detectors that read every row
    /// so far afresh, which find every trend once, as the base found them at every report. That
    /// includes the parts where a block is absent (too few points). Each report finds a trend again
    /// only for the series that received a point since the last: the count grows by exactly the
    /// series that changed, and by none after a part with nothing a trend reads.
    #[test]
    fn the_memoized_report_is_the_unmemoized_one_at_every_part_and_finds_only_changed_series_again() {
        let mut live = RankDetectors::new(&usual());
        let mut so_far: Vec<Value> = Vec::new();
        let mut absent = 0;
        let mut last = live.trend_computations();
        for (index, part) in parts().into_iter().enumerate() {
            let before = |series: &str, records: &[Value]| -> usize {
                match series {
                    "gradient" => records.iter().filter(|r| r.get("grad_norm").is_some()).count(),
                    module => records
                        .iter()
                        .filter(|r| r["probe"]["attention"].get(module).is_some())
                        .count(),
                }
            };
            let changed: Vec<&str> = ["gradient", "a.0", "a.1", "a.2"]
                .into_iter()
                .filter(|series| before(series, &part) > 0)
                .collect();
            let had: Vec<&str> = ["gradient", "a.0", "a.1", "a.2"]
                .into_iter()
                .filter(|series| before(series, &so_far) > 0 || before(series, &part) > 0)
                .collect();
            live.append(1, &stored(&part));
            so_far.extend(part);
            let memoized = report("memo", 0, &live, 0);
            let fresh = report("memo", 0, &judge(0, &[stored(&so_far)], &usual()).unwrap(), 0);
            assert_eq!(memoized, fresh, "part {index}");
            absent += BLOCKS.iter().filter(|block| memoized.get(**block).is_none()).count();
            // A report finds the trend of every series the part gave a point, and of none other. The
            // first report finds every series it has.
            let expected = if index == 0 { had.len() } else { changed.len() };
            let now = live.trend_computations();
            assert_eq!(now - last, expected as u64, "part {index}: changed {changed:?}");
            // A report made again with no new row finds nothing again.
            assert_eq!(report("memo", 0, &live, 0), memoized);
            assert_eq!(live.trend_computations(), now, "part {index}, the report made again");
            last = now;
        }
        assert!(absent > 0, "some part has an absent block");
    }

    /// The gradient series is cleared when clipping begins: the trend found before is not taken for
    /// the new series, though it may have as many points.
    #[test]
    fn a_series_cleared_at_the_switch_to_clipping_is_found_again() {
        let mut live = RankDetectors::new(&usual());
        let mut so_far: Vec<Value> = rows(0..12, true, false);
        live.append(1, &stored(&so_far));
        let before = report("memo", 0, &live, 0);
        assert_eq!(before["gradient_trend"]["series"], "grad_norm");
        let clipped: Vec<Value> = (12..24)
            .map(|step| json!({"attempt": 1, "step": step, "grad_norm": 1.0, "clip_grad_norm": 5.0 + step as f64}))
            .collect();
        live.append(1, &stored(&clipped));
        so_far.extend(clipped);
        let after = report("memo", 0, &live, 0);
        assert_eq!(after["gradient_trend"]["series"], "clip_grad_norm");
        assert_eq!(
            after,
            report("memo", 0, &judge(0, &[stored(&so_far)], &usual()).unwrap(), 0)
        );
    }
}
