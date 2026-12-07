//! Lane AQ-5 (SV7): the decode of what a client sends, driven with seeded random and mutated input.
//!
//! One entry, from bytes up to the rows the server stores:
//!
//! - `ingest::decode_put`: the `DoPut` stream's messages in (a descriptor, a schema, record batches
//!   with their `app_metadata`), each batch's rows out as the server takes them apart before placing or
//!   keeping anything.
//!
//! Until Nov 30, 2026 the step rows that came out were then judged by the server's detectors
//! (`detect::judge`), and `detect::detect_stream` (`tensorquill-server detect`: an Arrow IPC stream in, a
//! report out) was a second entry; both went with the detectors.
//!
//! Each is given seeded random bytes and valid input mutated byte by byte, and must never panic: it
//! returns rows (or a report) or an error. A panic is caught (`catch_unwind`) and named with its seed
//! and iteration, so one failing case is enough to reproduce it. An abort (an allocation that cannot be
//! made) cannot be caught: the seed and iteration are printed before each call when
//! `TENSORQUILL_DECODE_TRACE` is set, so the last line printed names the input.
//!
//! The randomness is a few lines of SplitMix64: nothing is added to the server's dependencies.
//! `TENSORQUILL_DECODE_ITERATIONS` raises the number of inputs per test (default `ITERATIONS`).

use std::collections::BTreeMap;
use std::io::Cursor;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use crate::support::map_of;
use arrow::datatypes::{DataType, Field, Fields, Schema};
use arrow::record_batch::RecordBatch;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::{FlightData, FlightDescriptor};
use futures::TryStreamExt;
use serde_json::{json, Value};
use tensorquill_server::ingest::decode_put;

const ITERATIONS: u64 = 300;
const RUN: &str = "aq5";

fn iterations() -> u64 {
    std::env::var("TENSORQUILL_DECODE_ITERATIONS")
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(ITERATIONS)
}

fn trace(test: &str, seed: u64, iteration: u64, what: &str) {
    if std::env::var_os("TENSORQUILL_DECODE_TRACE").is_some() {
        eprintln!("{test} seed {seed} iteration {iteration}: {what}");
    }
}

/// SplitMix64: a seeded, repeatable stream of numbers.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// A number below `bound` (which must not be 0).
    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
    fn bytes(&mut self, length: usize) -> Vec<u8> {
        (0..length).map(|_| self.next() as u8).collect()
    }
    /// `plus` to `plus + below - 1` random bytes.
    fn some_bytes(&mut self, plus: usize, below: u64) -> Vec<u8> {
        let length = plus + self.below(below) as usize;
        self.bytes(length)
    }
    fn float(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

// --- valid input, as the SDK sends it ------------------------------------------------------------

fn list_of(value: DataType) -> DataType {
    DataType::List(Arc::new(Field::new_list_field(value, true)))
}

/// `flight.py`'s `flight_schema()`: protocol 5's row layout, every column.
fn schema() -> Arc<Schema> {
    let f64s = |names: &[&str]| -> Vec<Field> {
        names
            .iter()
            .map(|name| Field::new(*name, DataType::Float64, true))
            .collect()
    };
    let layer = DataType::Struct(Fields::from(f64s(&["mean", "std", "abs_max", "zero_frac"])));
    let moe = DataType::Struct(Fields::from(vec![
        Field::new("routed_tokens", DataType::Int64, true),
        Field::new("entropy", DataType::Float64, true),
        Field::new("diversity", DataType::Float64, true),
        Field::new("dead_experts", DataType::Int64, true),
        Field::new("dead_frac", DataType::Float64, true),
    ]));
    let histogram = DataType::Struct(Fields::from(vec![
        Field::new("lo", DataType::Float64, true),
        Field::new("hi", DataType::Float64, true),
        Field::new("counts", list_of(DataType::Int64), true),
        Field::new("nonfinite", DataType::Int64, true),
    ]));
    let f64 = || DataType::Float64;
    Arc::new(Schema::new(vec![
        Field::new("schema_version", DataType::Int32, false),
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("ts", f64(), true),
        Field::new("lr", list_of(f64()), true),
        Field::new("grad_norm", f64(), true),
        Field::new("clip_grad_norm", f64(), true),
        Field::new("weight_norm", f64(), true),
        Field::new("weights_unchanged", list_of(DataType::Utf8), true),
        Field::new("step_skipped", DataType::Boolean, true),
        Field::new("grad_scale", f64(), true),
        Field::new("scalars", map_of(f64()), true),
        Field::new("grad_norms", map_of(f64()), true),
        Field::new("weight_norms", map_of(f64()), true),
        Field::new("update_rms", map_of(f64()), true),
        Field::new("moe_top_k", map_of(DataType::Int32), true),
        Field::new("moe_counts", map_of(list_of(DataType::Int64)), true),
        Field::new("replica_spread", map_of(list_of(f64())), true),
        Field::new("layers", map_of(layer), true),
        Field::new("moe_stats", map_of(moe), true),
        Field::new("probe_json", DataType::Utf8, true),
        Field::new("probe_maps", map_of(list_of(list_of(DataType::Float32))), true),
        Field::new("probe_histograms", map_of(histogram), true),
        Field::new("data_json", DataType::Utf8, true),
        Field::new("checkpoint_json", DataType::Utf8, true),
        Field::new("data_wait", f64(), true),
        Field::new("step_time", f64(), true),
        Field::new("system_json", DataType::Utf8, true),
        Field::new("seq", DataType::Int64, true),
        Field::new("record_version", DataType::Int32, true),
        Field::new("extra_json", DataType::Utf8, true),
    ]))
}

/// A run's rows as `record_to_row` makes them, drawn from `rng`: steps of one or two attempts with the
/// columns the detectors read, and now and then a scalar-only row.
fn rows(rng: &mut Rng, count: usize) -> Vec<Value> {
    let attempts: i64 = if rng.chance(30) { 2 } else { 1 };
    let mut out = Vec::new();
    for at in 0..count {
        let attempt = if attempts == 2 && at >= count / 2 { 2 } else { 1 };
        let step = if attempt == 2 {
            (at - count / 2 + count / 4) as i64
        } else {
            at as i64
        };
        let wobble = |rng: &mut Rng, centre: f64| centre * (0.95 + 0.1 * rng.float());
        let grad = wobble(rng, 1.0);
        let mut row = json!({
            "schema_version": 2, "run_id": RUN, "rank": 0, "attempt": attempt, "step": step,
            "ts": 1.7e9 + step as f64, "grad_norm": grad, "lr": [1e-3],
            "clip_grad_norm": grad * 1.2, "step_skipped": false, "grad_scale": 65536.0,
            "scalars": {"train/loss": 2.5 - step as f64 / 400.0},
            "grad_norms": {"p0.weight": wobble(rng, 0.5), "p1.weight": wobble(rng, 0.4)},
            "update_rms": {"p0.weight": wobble(rng, 1e-3), "p1.weight": wobble(rng, 1e-3)},
            "weights_unchanged": [],
            "moe_top_k": {"r0": 2},
            "moe_counts": {"r0": [256, 250, 262, 256]},
            "layers": {"blk0": {"mean": 0.01, "std": wobble(rng, 1.0), "abs_max": wobble(rng, 3.0), "zero_frac": 0.0}},
            "moe_stats": {"r0": {"routed_tokens": 512, "entropy": 1.38, "diversity": 0.99, "dead_experts": 0, "dead_frac": 0.0}},
            "data_json": format!("{{\"batches\":1,\"batch_hash\":\"h{step}\",\"epoch\":0,\"shuffle\":true}}"),
            "data_wait": 0.002, "step_time": 0.1,
            "record_version": 1,
        });
        if step % 5 == 0 {
            row["probe_json"] = json!(
                r#"{"attention":{"blk0":{"max_logit":[4.0,4.1],"entropy":[2.0,2.0],"entropy_share":[0.7,0.7],"masked_rows":0,"invalid_rows":0}}}"#
            );
            row["probe_histograms"] = json!({"blk0": {"lo": 0.0, "hi": 1.0, "counts": [1, 2, 3], "nonfinite": 0}});
            row["probe_maps"] = json!({"blk0": [[0.25, 0.75], [0.5, 0.5]]});
        }
        if step % 10 == 9 {
            row["system_json"] = json!(
                r#"{"cuda":{"allocated":2147483648,"reserved":4294967296,"peak_allocated":3221225472,"total":17179869184,"alloc_retries":0,"ooms":0}}"#
            );
            row["weight_norms"] = json!({"p0.weight": 10.0, "p1.weight": 9.0});
            row["replica_spread"] = json!({"p0.weight": [0.0, 0.0, 0.0]});
            row["checkpoint_json"] = json!(r#"{"save":{"after_step":9,"components":{"model":{"tensors":4}}}}"#);
            row["extra_json"] = json!(r#"{"optimizer_ownership":{"state":"known","unheld":[],"unheld_count":0}}"#);
        }
        out.push(row);
        if rng.chance(5) {
            out.push(json!({
                "schema_version": 2, "run_id": RUN, "rank": 0, "attempt": attempt, "step": step,
                "ts": 1.7e9 + step as f64, "scalars": {"eval/loss": 1.5}, "seq": at as i64, "record_version": 2,
            }));
        }
    }
    out
}

fn batch(rows: &[Value]) -> RecordBatch {
    let text: String = rows.iter().map(|row| format!("{row}\n")).collect();
    let mut reader = arrow::json::ReaderBuilder::new(schema())
        .with_batch_size(rows.len().max(1))
        .build(Cursor::new(text))
        .unwrap();
    let batch = reader.next().unwrap().unwrap();
    assert!(reader.next().is_none());
    batch
}

/// A batch's metadata as the SDK's sender writes it (version 3) for the bytes `[start, end)`. The rows carry no proof
/// columns: `decode_put` reads the metadata and not the rows' places, which ingest checks when it takes a batch.
fn metadata(start: i64, end: i64) -> Vec<u8> {
    let source_id = tensorquill_server::proof::hex(&tensorquill_server::proof::sha256(RUN.as_bytes()));
    format!(
        "{{\"schema_version\":3,\"run_id\":\"{RUN}\",\"rank\":0,\"start_byte_offset\":{start},\"end_byte_offset\":{end},\"source_id\":\"{source_id}\",\"skipped\":[],\"sender_attempt\":1,\"world_size\":1}}"
    )
    .into_bytes()
}

/// The batches as the messages of one `DoPut` stream, as the SDK's sender cuts them: the descriptor
/// and schema first, then each batch with its `app_metadata`.
fn put_messages(batches: &[RecordBatch]) -> Vec<FlightData> {
    futures::executor::block_on(async {
        let descriptor = FlightDescriptor::new_path(vec!["runs".into(), RUN.into(), "rank=0".into()]);
        let mut out: Vec<FlightData> = FlightDataEncoderBuilder::new()
            .with_flight_descriptor(Some(descriptor))
            .with_schema(schema())
            .build(futures::stream::empty())
            .try_collect()
            .await
            .unwrap();
        for (at, batch) in batches.iter().enumerate() {
            let encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
                .with_max_flight_data_size(usize::MAX)
                .build(futures::stream::iter([Ok(batch.clone())]))
                .try_collect()
                .await
                .unwrap();
            for mut message in encoded.into_iter().skip(1) {
                message.app_metadata = metadata(1000 * at as i64, 1000 * (at as i64 + 1)).into();
                out.push(message);
            }
        }
        out
    })
}

fn valid_batches(rng: &mut Rng) -> Vec<RecordBatch> {
    let count = 20 + rng.below(60) as usize;
    let all = rows(rng, count);
    let size = 1 + rng.below(30) as usize;
    all.chunks(size).map(batch).collect()
}

// --- mutation ------------------------------------------------------------------------------------

/// `bytes` changed in one of several ways, drawn from `rng`; what was done, for the message.
fn mutate(rng: &mut Rng, bytes: &mut Vec<u8>) -> String {
    if bytes.is_empty() {
        bytes.extend(rng.some_bytes(1, 16));
        return "filled".into();
    }
    let len = bytes.len() as u64;
    match rng.below(8) {
        0 => {
            let flips = 1 + rng.below(4);
            for _ in 0..flips {
                let at = rng.below(len) as usize;
                bytes[at] ^= 1 << rng.below(8);
            }
            format!("{flips} bits flipped")
        }
        1 => {
            let at = rng.below(len) as usize;
            bytes[at] = rng.next() as u8;
            format!("byte {at} set")
        }
        2 => {
            let at = rng.below(len) as usize;
            bytes[at] = *[0x00, 0xff, 0x7f, 0x80].get(rng.below(4) as usize).unwrap();
            format!("byte {at} set to an edge")
        }
        3 => {
            let to = rng.below(len) as usize;
            bytes.truncate(to);
            format!("cut at {to}")
        }
        4 => {
            let at = rng.below(len) as usize;
            let extra = rng.some_bytes(1, 64);
            bytes.splice(at..at, extra);
            format!("bytes put in at {at}")
        }
        5 => {
            let from = rng.below(len) as usize;
            let to = (from + 1 + rng.below(64) as usize).min(bytes.len());
            bytes.drain(from..to);
            format!("bytes {from}..{to} taken out")
        }
        6 => {
            // A little-endian length or offset made large, as a flatbuffer or IPC prefix holds it.
            let at = rng.below(len.saturating_sub(4).max(1)) as usize;
            let value: u32 = *[u32::MAX, 0x7fff_ffff, 0x8000_0000, 0xffff]
                .get(rng.below(4) as usize)
                .unwrap();
            for (offset, byte) in value.to_le_bytes().iter().enumerate() {
                if let Some(slot) = bytes.get_mut(at + offset) {
                    *slot = *byte;
                }
            }
            format!("u32 {value:#x} written at {at}")
        }
        _ => {
            let from = rng.below(len) as usize;
            let to = (from + 1 + rng.below(128) as usize).min(bytes.len());
            let copy = bytes[from..to].to_vec();
            let at = rng.below(len) as usize;
            bytes.splice(at..at, copy);
            format!("bytes {from}..{to} copied to {at}")
        }
    }
}

/// A valid `DoPut` stream with one part of one message mutated.
fn mutated_put(rng: &mut Rng, _: u64) -> (Vec<FlightData>, String) {
    let mut messages = put_messages(&valid_batches(rng));
    let at = rng.below(messages.len() as u64) as usize;
    let part = rng.below(3);
    let mut bytes = match part {
        0 => messages[at].data_header.to_vec(),
        1 => messages[at].data_body.to_vec(),
        _ => messages[at].app_metadata.to_vec(),
    };
    let what = mutate(rng, &mut bytes);
    match part {
        0 => messages[at].data_header = bytes.into(),
        1 => messages[at].data_body = bytes.into(),
        _ => messages[at].app_metadata = bytes.into(),
    }
    let name = ["data_header", "data_body", "app_metadata"][part as usize];
    (messages, format!("message {at}, {name}: {what}"))
}

// --- the checks ----------------------------------------------------------------------------------

/// How a check ended without a panic: the kind, counted by `never_panics`.
type Outcome = Result<&'static str, String>;

/// The status `decode_put` (the live `run_stream` path) gives for a record batch Arrow's reader refuses.
fn is_malformed(status: &tonic::Status) -> bool {
    status.code() == tonic::Code::InvalidArgument && status.message().starts_with("a malformed record batch")
}

/// The decode of a `DoPut` stream. A panic in it, Arrow's own too since nothing guards the decode, is caught
/// by `run` and fails the test.
fn put_decode(messages: Vec<FlightData>) -> Outcome {
    match decode_put(messages) {
        Ok(_) => Ok("decoded"),
        Err(status) if is_malformed(&status) => Ok("refused as a malformed record batch"),
        Err(_) => Ok("refused"),
    }
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|text| text.to_string()))
        .unwrap_or_else(|| "a panic without a message".into())
}

/// `check` on `input`: its outcome, or the text of a panic.
fn run<T>(check: &impl Fn(T) -> Outcome, input: T) -> Outcome {
    catch_unwind(AssertUnwindSafe(|| check(input))).unwrap_or_else(|payload| Err(panic_text(payload.as_ref())))
}

/// Runs `check` on each input `make` gives for `iterations()` iterations. Every input must give an
/// outcome; a panic fails the test naming its seed and iteration. Until wave AR (lane AR-4) the panics of
/// AQ5-R1 and AQ5-R2 were counted here by their message and let pass; from then until Dec 6, 2026 a guard
/// turned them into the malformed-batch status; since Arrow 60.2.0 AQ5-R1 is Arrow's error and AQ5-R2
/// decodes. The outcomes are printed with their counts.
fn never_panics<T>(
    test: &str,
    seed: u64,
    mut make: impl FnMut(&mut Rng, u64) -> (T, String),
    check: impl Fn(T) -> Outcome,
) {
    let mut rng = Rng::new(seed);
    let mut panicked = Vec::new();
    let mut outcomes: BTreeMap<&str, Vec<u64>> = BTreeMap::new();
    for iteration in 0..iterations() {
        let (input, what) = make(&mut rng, iteration);
        trace(test, seed, iteration, &what);
        match run(&check, input) {
            Ok(outcome) => outcomes.entry(outcome).or_default().push(iteration),
            Err(text) => panicked.push(format!("seed {seed} iteration {iteration}: {what}: {text}")),
        }
    }
    for (outcome, iterations) in &outcomes {
        eprintln!(
            "{test}: {} inputs {outcome} (seed {seed}, first iterations {:?})",
            iterations.len(),
            &iterations[..iterations.len().min(10)]
        );
    }
    assert!(
        panicked.is_empty(),
        "{test}: {} inputs panicked:\n{}",
        panicked.len(),
        panicked.join("\n")
    );
}

#[test]
fn the_valid_input_decodes_to_its_rows() {
    let mut rng = Rng::new(1);
    let batches = valid_batches(&mut rng);
    let sent: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let decoded = decode_put(put_messages(&batches)).expect("a valid stream decodes");
    assert_eq!(decoded.len(), batches.len());
    let rows: usize = decoded
        .iter()
        .map(|batch| {
            batch.step_rows.iter().map(|(_, rows)| rows.num_rows()).sum::<usize>()
                + batch.scalar_rows.iter().map(|(_, rows)| rows.num_rows()).sum::<usize>()
        })
        .sum();
    assert_eq!(
        rows, sent,
        "every row of a valid stream is a step row or a scalar-only row"
    );
    assert!(decoded.iter().all(|batch| batch.dropped.is_empty()));
}

#[test]
fn a_put_stream_refused_by_its_metadata_or_descriptor_is_an_error_not_a_panic() {
    let mut rng = Rng::new(2);
    let batches = valid_batches(&mut rng);
    let mut messages = put_messages(&batches);
    messages[1].app_metadata = b"{\"schema_version\":9,\"run_id\":\"aq5\",\"rank\":0,\"end_byte_offset\":1}"
        .to_vec()
        .into();
    assert!(decode_put(messages).unwrap_err().message().contains("schema_version 9"));
    let mut messages = put_messages(&batches);
    messages[0].flight_descriptor = Some(FlightDescriptor::new_path(vec![
        "runs".into(),
        "../x".into(),
        "rank=0".into(),
    ]));
    assert!(decode_put(messages).is_err());
    assert!(decode_put(Vec::new()).unwrap().is_empty());
}

#[test]
fn random_flight_messages_never_panic_the_put_decode() {
    never_panics(
        "random_messages_put",
        13,
        |rng, _| {
            let count = 1 + rng.below(4) as usize;
            let mut messages = Vec::new();
            for at in 0..count {
                let mut message = FlightData::new()
                    .with_data_header(rng.some_bytes(0, 512))
                    .with_data_body(rng.some_bytes(0, 2048))
                    .with_app_metadata(rng.some_bytes(0, 128));
                if at == 0 && rng.chance(70) {
                    message = message.with_descriptor(FlightDescriptor::new_path(vec![
                        "runs".into(),
                        RUN.into(),
                        "rank=0".into(),
                    ]));
                }
                messages.push(message);
            }
            (messages, format!("{count} random messages"))
        },
        put_decode,
    );
}

#[test]
fn mutated_put_streams_never_panic_the_put_decode() {
    never_panics("mutated_put", 14, mutated_put, put_decode);
}

#[test]
fn mutated_column_values_never_panic_the_put_decode() {
    // The body of a record batch holds the values: a mutation there keeps the stream decodable more
    // often than one in a header, so more of these inputs reach past the decode of the batch.
    never_panics(
        "mutated_body_put",
        15,
        |rng, _| {
            let mut messages = put_messages(&valid_batches(rng));
            let mut what = Vec::new();
            for message in messages.iter_mut().skip(1) {
                if message.data_body.is_empty() || !rng.chance(60) {
                    continue;
                }
                let mut body = message.data_body.to_vec();
                for _ in 0..1 + rng.below(8) {
                    let at = rng.below(body.len() as u64) as usize;
                    body[at] = rng.next() as u8;
                }
                message.data_body = body.into();
                what.push("body bytes set");
            }
            (messages, what.join(", "))
        },
        put_decode,
    );
}

// --- the record batches Arrow's reader refuses (AQ5-R1) ----------------------------------------------
//
// Lane AQ-5 found that `arrow-ipc` 60.1.0's reader panicked (through `arrow-buffer`) on a record batch
// message whose header names buffers its body does not hold (AQ5-R1), or a buffer longer than a whole number
// of its values (AQ5-R2). `arrow-ipc` 60.2.0 returns an error for the first (`Buffer::try_slice_with_length`,
// arrow-rs#11881), and `decode_put` refuses such a batch with the malformed-batch status (`stream_error`), as
// the live stream does; the second decodes since `arrow-data` 60.2.0 takes the trailing bytes (arrow-rs#11944),
// to the rows that were sent (checked on the nine such inputs of a probe of 15,000 mutated streams, Dec 6, 2026).

/// A record batch message whose body is cut short of what its header names.
fn cut_body() -> Vec<FlightData> {
    let mut rng = Rng::new(1);
    let mut messages = put_messages(&valid_batches(&mut rng));
    let body = messages[1].data_body.to_vec();
    messages[1].data_body = body[..body.len() / 2].to_vec().into();
    messages
}

/// Arrow Flight's own decoder over `messages` as one stream, polled to its first error: the text of that
/// error when it is the decoder's refusal of a record batch's bytes, else None.
fn arrow_decoder_refuses_a_batch(messages: Vec<FlightData>) -> Option<String> {
    futures::executor::block_on(async {
        let mut decoder =
            arrow_flight::decode::FlightDataDecoder::new(futures::stream::iter(messages.into_iter().map(Ok)));
        while let Some(message) = futures::StreamExt::next(&mut decoder).await {
            match message {
                Ok(_) => {}
                Err(arrow_flight::error::FlightError::DecodeError(text))
                    if text.starts_with("Error decoding ipc RecordBatch") =>
                {
                    return Some(text)
                }
                Err(arrow_flight::error::FlightError::Arrow(error)) => return Some(format!("Arrow: {error}")),
                Err(_) => return None,
            }
        }
        None
    })
}

#[test]
fn mutated_put_streams_whose_batch_arrow_s_decoder_refuses_give_the_malformed_batch_status() {
    // AQ5-R1 on the live path: every mutated `DoPut` stream of seed 14 on which Arrow
    // Flight's own decoder refuses a record batch is refused by `decode_put` (the decode `run_stream`
    // runs) with the malformed-batch status, counted by Arrow's message.
    let mut rng = Rng::new(14);
    let mut found = Vec::new();
    let mut kinds: BTreeMap<String, u64> = BTreeMap::new();
    for iteration in 0..iterations() {
        let (messages, what) = mutated_put(&mut rng, iteration);
        let Some(arrow_text) = arrow_decoder_refuses_a_batch(messages.clone()) else {
            continue;
        };
        *kinds
            .entry(arrow_text.split(':').take(3).collect::<Vec<_>>().join(":"))
            .or_default() += 1;
        match decode_put(messages) {
            Err(status) if is_malformed(&status) => {}
            other => found.push(format!(
                "iteration {iteration}: {what}: arrow said {arrow_text:?}; decode_put gave {:?}",
                other.map(|batches| batches.len())
            )),
        }
    }
    for (kind, count) in &kinds {
        eprintln!("seed 14: {count} mutated DoPut streams have a batch arrow's decoder refuses with {kind:?}");
    }
    assert!(
        !kinds.is_empty(),
        "no mutated DoPut stream of seed 14 has a batch arrow's decoder refuses"
    );
    assert!(found.is_empty(), "{}", found.join("\n"));
}

/// A record batch message whose header names no buffers: its `buffers` field is taken out of the vtable of its
/// `RecordBatch` table, so the field reads as absent. Arrow's decoder refuses it with its own error
/// (`RecordBatchDecoder::try_new`, "Unable to get buffers from IPC RecordBatch"), not a decode error.
fn no_buffers() -> Vec<FlightData> {
    let mut rng = Rng::new(1);
    let mut messages = put_messages(&valid_batches(&mut rng));
    let mut header = messages[1].data_header.to_vec();
    let u16_at = |bytes: &[u8], at: usize| u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap()) as usize;
    let u32_at = |bytes: &[u8], at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    let vtable_of = |bytes: &[u8], table: usize| {
        (table as isize - i32::from_le_bytes(bytes[table..table + 4].try_into().unwrap()) as isize) as usize
    };
    // The `Message` table's `header` (its third field) points to the `RecordBatch` table, whose `buffers` is its
    // third field too.
    let message = u32_at(&header, 0);
    let slot = message + u16_at(&header, vtable_of(&header, message) + 4 + 2 * 2);
    let batch = slot + u32_at(&header, slot);
    let buffers = vtable_of(&header, batch) + 4 + 2 * 2;
    header[buffers..buffers + 2].copy_from_slice(&[0, 0]);
    let read = arrow::ipc::root_as_message(&header).unwrap();
    assert!(read.header_as_record_batch().unwrap().buffers().is_none());
    messages[1].data_header = header.into();
    messages
}

#[test]
fn a_put_batch_whose_header_names_no_buffers_is_refused_as_a_malformed_batch() {
    let status = decode_put(no_buffers()).unwrap_err();
    assert!(is_malformed(&status), "{status:?}");
}

#[test]
fn a_put_batch_whose_body_is_cut_short_is_refused_without_a_panic() {
    // AQ5-R1 on the live path (turned on in wave AR, lane AR-4).
    let found = run(&put_decode, cut_body());
    assert_eq!(found, Ok("refused as a malformed record batch"));
    let status = decode_put(cut_body()).unwrap_err();
    assert!(is_malformed(&status), "{status:?}");
}
