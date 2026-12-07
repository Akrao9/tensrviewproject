//! The read API's bytes, recorded: every route and variant over one store, read from the store alone and
//! from a level catalog, each body compared byte for byte with what is recorded in
//! `byte_oracle.expected` beside this file. It holds the JSON writer's choices where JSON leaves a choice:
//! the order of an object's members (as given, and a stored document's own order), a key a stored document
//! names twice, non-finite numbers as the SDK's strings, a 32-bit float in its own shortest form, a double's
//! form (`1e+21`, `0.00005`, `1e+16`, `-0.0`), integers past 2^53 and past an `i64`, every escape of a
//! string, and the page tokens (the hex of a JSON text). Recorded on the hand-written writer and again when
//! serde_json replaced it (Dec 6, 2026): the only bytes that changed were the forms of numbers (`1e21` to
//! `1e+21`, `5e-5` to `0.00005`) and two escapes (`\u0008` to `\b`, `\u000c` to `\f`); every body
//! read back the same, members, order and values. A stored document written as it is read (a status, a
//! report) keeps its own bytes.
//!
//! Not recorded: the catalog's own object in `/v1/status` (it names the time the catalog was built), a folder
//! reader's `records` with ranks behind or files listed (an empty one is recorded), and `ranks_omitted` (a run of
//! more than 1,000 ranks).
//!
//! `WRITE_BYTE_ORACLE=1 cargo test --test read_api byte_oracle` writes the file again; read its diff
//! before keeping it.

use std::fmt::Write as _;
use std::net::SocketAddr;
use std::path::Path as FsPath;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::{
    Array, ArrayRef, BooleanArray, Float32Array, Float64Array, Float64Builder, Int64Array, MapBuilder, StringArray,
    StringBuilder, UInt64Array,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use object_store::local::LocalFileSystem;
use object_store::ObjectStore;
use serde_json::Value;
use tensorquill_server::catalog::{self, Catalog, CatalogConfig, CatalogSetting, CatalogStart, CatalogState};
use tensorquill_server::folder::Progress;
use tensorquill_server::http::{self, Api, HttpConfig};
use tensorquill_server::read::{CatalogIndex, Held, HeldRows};
use tensorquill_server::storage::{AttemptEntry, AttemptOrder, PlacedBy, Storage};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const RUN: &str = "oracle";
const OTHER: &str = "oracle-b";

/// A string that needs every kind of escape, and characters that need none (non-ASCII, U+2028, an emoji).
const ODD: &str = "q\"b\\s\u{1}\u{8}\u{c}\n\r\t\u{1f}\u{7f}/é\u{2028}😀";

/// `run.json`: keys out of sorted order, a key named twice, every escape, numbers in several forms.
const MANIFEST: &str = r#"{"run_id": "oracle", "project": "p", "name": "first", "name": "second \"twice\"",
  "run_id_source": "given", "world_size": 2, "zz": {}, "aa": [], "big": 9007199254740993,
  "u": 18446744073709551615, "neg": -9223372036854775808, "f": 1e21, "g": 5e-5, "h": 0.1, "e": 1E+2,
  "z": -0.0, "esc": "\/ \u00e9 \ud83d\ude00 \b\f\u0001 \u2028", "nested": {"b": 1, "a": [1.5, null, true]}}"#;

/// `watchdog.json`, with the same kinds of odd values.
const STATUS: &str = r#"{"schema_version": 1, "run_id": "oracle", "written_at_ms": 2000, "summary": "active",
  "world_size": 2, "zeta": {"b": 2, "a": 1}, "summary": "stalled",
  "ranks": [
    {"rank": 1, "state": "silent", "severity": "warning", "attempt": 1, "last_step": 3, "end_state": {"code": "x\ty"}},
    {"rank": 0, "state": "active", "severity": null, "attempt": 2, "last_step": 13, "host": "n\u00e9ode-1",
     "big": 18446744073709551615, "f": 1e21, "g": 5e-5}
  ],
  "replica": {"z": [], "a": {}}, "note": "\/\b\f\u2028"}"#;

/// Rank 0's `incidents.json`: two entries of one kind (the first is the one kept), keys out of order.
const REPORT_0: &str = r#"{"schema_version": 1, "run_id": "oracle", "rank": 0, "attempt": 2, "last_step": 13,
  "steps": 14, "rebuilds": 0, "rebuilds": 1,
  "incidents": [
    {"step": 4, "kind": "non_finite", "class": "invariant", "sentence": "a \"nan\"\n at step 4 \u00e9", "value": 1e21},
    {"kind": "non_finite", "class": "invariant", "step": 9},
    {"kind": "loss_spike", "step": null, "ratio": 5e-5, "big": 9007199254740993},
    {"kind": "grad_spike", "class": "spike", "step": 2, "zero": -0.0, "empty": {}, "none": []}
  ],
  "kind_checks": {"non_finite": {"value": "checked", "records": 14}, "update_spike": {"value": "unavailable", "why": "\u0001\/"}},
  "zz": 1.0, "aa": 100}"#;

/// Rank 1's `incidents.json`, which names no incident.
const REPORT_1: &str = r#"{"schema_version": 1, "run_id": "oracle", "rank": 1, "attempt": 1, "last_step": 3, "steps": 4,
  "rebuilds": 0, "incidents": [], "kind_checks": {}}"#;

fn put(dir: &FsPath, relative: &str, text: &str) {
    let path = dir.join(relative);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

fn map_type(value: DataType) -> DataType {
    DataType::Map(
        Arc::new(Field::new(
            "entries",
            DataType::Struct(
                vec![
                    Field::new("key", DataType::Utf8, false),
                    Field::new("value", value, true),
                ]
                .into(),
            ),
            false,
        )),
        false,
    )
}

/// The columns Arrow's JSON reader can build from text: protocol 5's typed columns (`lr`, `grad_norms`,
/// `layers`, `moe_stats`), the router counts and the JSON-text columns.
fn text_columns(attempt: i64, rank: i32, steps: &[i64]) -> RecordBatch {
    let struct_of = |fields: &[(&str, DataType)]| {
        DataType::Struct(
            fields
                .iter()
                .map(|(name, kind)| Field::new(*name, kind.clone(), true))
                .collect::<Vec<_>>()
                .into(),
        )
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new(
            "lr",
            DataType::List(Arc::new(Field::new("item", DataType::Float64, true))),
            true,
        ),
        Field::new("grad_norms", map_type(DataType::Float64), true),
        Field::new(
            "layers",
            map_type(struct_of(&[("mean", DataType::Float64), ("std", DataType::Float64)])),
            true,
        ),
        Field::new(
            "moe_stats",
            map_type(struct_of(&[
                ("routed_tokens", DataType::Int64),
                ("entropy", DataType::Float64),
            ])),
            true,
        ),
        Field::new(
            "moe_counts",
            map_type(DataType::List(Arc::new(Field::new("item", DataType::Int64, true)))),
            true,
        ),
        Field::new("probe_json", DataType::Utf8, true),
        Field::new("system_json", DataType::Utf8, true),
        Field::new("extra_json", DataType::Utf8, true),
    ]));
    let mut rows = String::new();
    for &step in steps {
        let probe = if step % 2 == 0 {
            format!(
                r#""{{\"attention\":{{\"blk.0.attn\":{{\"entropy_share\":[0.5,{},\"nan\",\"inf\"],\"max_logit\":[1.5,{}.0,\"-inf\",\"inf\"]}}}}}}""#,
                0.1 * step as f64,
                step
            )
        } else {
            "null".to_string()
        };
        writeln!(
            rows,
            concat!(
                r#"{{"run_id": "{run}", "rank": {rank}, "attempt": {attempt}, "step": {step}, "lr": [{lr}, 1e-5, 1e21], "#,
                r#""grad_norms": {{"w.z": {step}.25, "w.a": 7.0}}, "#,
                r#""layers": {{"z.block": {{"mean": {step}.5, "std": 0.1}}, "a.block": {{"mean": -1.0, "std": null}}}}, "#,
                r#""moe_stats": {{"router.0": {{"routed_tokens": {tokens}, "entropy": 0.25}}}}, "#,
                r#""moe_counts": {{"blk.0.router": [{step}, 1, 2, 3], "blk.1.router": [4, 0, 0, {step}]}}, "#,
                r#""probe_json": {probe}, "#,
                r#""system_json": "{{\"cuda\":{{\"allocated\":{alloc},\"reserved\":9}},\"nvml\":{{\"sm_clock_mhz\":1410,\"throttle\":[\"hw\"]}}}}", "#,
                r#""extra_json": "{{\"token_entropy\":{{\"blk.0.router\":{{\"mean\":{entropy},\"tokens\":64}}}},\"note\":\"\\\u00e9\\n\"}}"}}"#
            ),
            run = RUN,
            rank = rank,
            attempt = attempt,
            step = step,
            lr = 0.001 * (step + 1) as f64,
            tokens = 10 + step,
            probe = probe,
            alloc = step * 1000,
            entropy = 1.0 + step as f64 / 3.0,
        )
        .unwrap();
    }
    arrow::json::ReaderBuilder::new(schema)
        .build(std::io::Cursor::new(rows))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
}

const F64S: [f64; 14] = [
    0.1,
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    1e21,
    5e-5,
    1e16,
    -0.0,
    1e-7,
    123456.789,
    f64::MAX,
    5e-324,
    1e15,
    0.0001,
];

const F32S: [f32; 14] = [
    0.1,
    1e-5,
    5e-5,
    1e16,
    f32::MAX,
    f32::NAN,
    f32::INFINITY,
    1.0,
    0.3,
    1e-45,
    -0.0,
    2.5,
    f32::NEG_INFINITY,
    1e21,
];

const I64S: [i64; 14] = [
    9007199254740993,
    i64::MIN,
    i64::MAX,
    0,
    -1,
    1 << 53,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
];

const U64S: [u64; 14] = [u64::MAX, 1 << 63, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

/// A step's row with the numeric columns added, and the scalars map (one of its values not finite).
fn part(attempt: i64, rank: i32, steps: &[i64]) -> RecordBatch {
    let base = text_columns(attempt, rank, steps);
    let at = |step: i64| (step as usize) % F64S.len();
    let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    for &step in steps {
        for (key, value) in [("zeta/loss", F64S[at(step)]), ("alpha", step as f64 * 0.5)] {
            scalars.keys().append_value(key);
            scalars.values().append_value(value);
        }
        scalars.append(true).unwrap();
    }
    let scalars = scalars.finish();
    let mut fields: Vec<Field> = base
        .schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect();
    let mut columns: Vec<ArrayRef> = base.columns().to_vec();
    let extra: Vec<(Field, ArrayRef)> = vec![
        (
            Field::new("grad_norm", DataType::Float64, true),
            Arc::new(Float64Array::from(
                steps.iter().map(|step| Some(F64S[at(*step)])).collect::<Vec<_>>(),
            )),
        ),
        (
            Field::new("weight_norm", DataType::Float32, true),
            Arc::new(Float32Array::from(
                steps.iter().map(|step| Some(F32S[at(*step)])).collect::<Vec<_>>(),
            )),
        ),
        (
            Field::new("tokens", DataType::Int64, true),
            Arc::new(Int64Array::from(
                steps.iter().map(|step| Some(I64S[at(*step)])).collect::<Vec<_>>(),
            )),
        ),
        (
            Field::new("big_u", DataType::UInt64, true),
            Arc::new(UInt64Array::from(
                steps.iter().map(|step| Some(U64S[at(*step)])).collect::<Vec<_>>(),
            )),
        ),
        (
            Field::new("phase", DataType::Utf8, true),
            Arc::new(StringArray::from(
                steps
                    .iter()
                    .map(|step| match step % 3 {
                        0 => Some(ODD),
                        1 => Some(""),
                        _ => None,
                    })
                    .collect::<Vec<_>>(),
            )),
        ),
        (
            Field::new("flag", DataType::Boolean, true),
            Arc::new(BooleanArray::from(
                steps.iter().map(|step| Some(step % 2 == 0)).collect::<Vec<_>>(),
            )),
        ),
        (
            Field::new("scalars", scalars.data_type().clone(), true),
            Arc::new(scalars),
        ),
    ];
    for (field, column) in extra {
        fields.push(field);
        columns.push(column);
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

/// Scalar-only rows (`seq` set): points logged with an explicit step.
fn scalars_part(attempt: i64, seqs: &[i64]) -> RecordBatch {
    let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    for &seq in seqs {
        scalars.keys().append_value("zeta/loss");
        scalars
            .values()
            .append_value(if seq == 1 { f64::NAN } else { seq as f64 / 7.0 });
        scalars.append(true).unwrap();
    }
    let scalars = scalars.finish();
    let n = seqs.len();
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("run_id", DataType::Utf8, false),
            Field::new("rank", DataType::Int32, false),
            Field::new("attempt", DataType::Int64, false),
            Field::new("step", DataType::Int64, false),
            Field::new("scalars", scalars.data_type().clone(), true),
            Field::new("seq", DataType::Int64, true),
        ])),
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(arrow::array::Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![attempt; n])),
            Arc::new(Int64Array::from(seqs.iter().map(|seq| seq * 2 + 1).collect::<Vec<_>>())),
            Arc::new(scalars),
            Arc::new(Int64Array::from(seqs.to_vec())),
        ],
    )
    .unwrap()
}

async fn fill(dir: &FsPath, storage: &Storage) {
    put(dir, "store.json", r#"{"store_id": "0123abcd"}"#);
    put(dir, &format!("runs/{RUN}/run.json"), MANIFEST);
    put(dir, &format!("runs/{RUN}/watchdog.json"), STATUS);
    put(dir, &format!("runs/{RUN}/rank=0/incidents.json"), REPORT_0);
    put(dir, &format!("runs/{RUN}/rank=1/incidents.json"), REPORT_1);
    put(
        dir,
        &format!("runs/{OTHER}/run.json"),
        r#"{"run_id": "oracle-b", "project": "q", "name": "\u00e9 b"}"#,
    );
    put(
        dir,
        &format!("runs/{OTHER}/watchdog.json"),
        r#"{"schema_version": 1, "run_id": "oracle-b", "written_at_ms": 1000, "summary": "done", "world_size": 1,
           "ranks": [{"rank": 0, "state": "done", "severity": null, "attempt": 1, "last_step": 2}]}"#,
    );
    let steps_1: Vec<i64> = (0..12).collect();
    let steps_2: Vec<i64> = (8..14).collect();
    storage
        .write_part(RUN, 0, 1, &[part(1, 0, &steps_1[..6])], 0, 5)
        .await
        .unwrap();
    storage
        .write_part(RUN, 0, 1, &[part(1, 0, &steps_1[6..])], 6, 11)
        .await
        .unwrap();
    storage
        .write_part(RUN, 0, 2, &[part(2, 0, &steps_2)], 8, 13)
        .await
        .unwrap();
    storage
        .write_scalars(RUN, 0, 1, &[scalars_part(1, &[0, 1, 2])], 0, 2)
        .await
        .unwrap();
    storage
        .write_part(RUN, 1, 1, &[part(1, 1, &[0, 1, 2, 3])], 0, 3)
        .await
        .unwrap();
    let order = |attempts: &[i64]| AttemptOrder {
        entries: attempts
            .iter()
            .map(|attempt| AttemptEntry {
                attempt: *attempt,
                by: PlacedBy::Claim,
                first_seen_ms: 0,
            })
            .collect(),
        on_disk: true,
    };
    storage.write_attempts(RUN, 0, &order(&[1, 2])).await.unwrap();
    storage.write_attempts(RUN, 1, &order(&[1])).await.unwrap();
}

fn config() -> HttpConfig {
    HttpConfig {
        store_id: Some("0123abcd".into()),
        protocol: 8,
        ..HttpConfig::default()
    }
}

async fn listen(api: Api) -> SocketAddr {
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    std::mem::forget(http::start(listener, Arc::new(api)).unwrap());
    address
}

/// One GET: the status and the body's bytes.
async fn get(address: SocketAddr, path: &str) -> (u16, String) {
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let mut answer = Vec::new();
    stream.read_to_end(&mut answer).await.unwrap();
    let answer = String::from_utf8(answer).unwrap();
    let (head, body) = answer.split_once("\r\n\r\n").unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    let body = if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        dechunk(body)
    } else {
        body.to_string()
    };
    (status, body)
}

fn dechunk(mut body: &str) -> String {
    let mut out = String::new();
    loop {
        let (size, rest) = body.split_once("\r\n").unwrap();
        let size = usize::from_str_radix(size.trim(), 16).unwrap();
        if size == 0 {
            return out;
        }
        out.push_str(&rest[..size]);
        body = &rest[size + 2..];
    }
}

/// Every route and variant; a body that names a `next_page_token` is followed with it, up to four pages.
const PATHS: &[&str] = &[
    "/v1/status",
    "/v1/runs",
    "/v1/runs?limit=1",
    "/v1/runs?project=p",
    "/v1/runs?state=done",
    "/v1/runs/oracle",
    "/v1/runs/oracle-b",
    "/v1/runs/oracle/ranks",
    "/v1/runs/oracle/ranks?limit=1",
    "/v1/runs/oracle/status",
    "/v1/runs/oracle/incidents",
    "/v1/runs/oracle-b/incidents",
    "/v1/runs/oracle/ranks/0/report",
    "/v1/runs/oracle/ranks/1/report",
    "/v1/runs/oracle/ranks/0/series?kind=grad_norm",
    "/v1/runs/oracle/ranks/0/series?kind=grad_norm&points=5",
    "/v1/runs/oracle/ranks/0/series?kind=grad_norm&attempts=all",
    "/v1/runs/oracle/ranks/0/series?kind=grad_norm&from_step=2&to_step=9",
    "/v1/runs/oracle/ranks/0/series?kind=weight_norm",
    "/v1/runs/oracle/ranks/0/series?kind=lr",
    "/v1/runs/oracle/ranks/0/series?kind=param_grad&name=w.z",
    "/v1/runs/oracle/ranks/0/series?kind=layer&name=z.block.mean",
    "/v1/runs/oracle/ranks/0/series?kind=layer&name=a.block.std",
    "/v1/runs/oracle/ranks/0/series?kind=moe&name=router.0.routed_tokens",
    "/v1/runs/oracle/ranks/0/series?kind=scalar&name=zeta/loss",
    "/v1/runs/oracle/ranks/0/series?kind=scalar&name=zeta/loss&attempts=all",
    "/v1/runs/oracle/ranks/0/series?kind=scalar&name=alpha&points=5",
    "/v1/runs/oracle/ranks/0/series?kind=attention&name=blk.0.attn.entropy_share",
    "/v1/runs/oracle/ranks/0/series?kind=attention&name=blk.0.attn.max_logit",
    "/v1/runs/oracle/ranks/0/series?kind=memory&name=allocated",
    "/v1/runs/oracle/ranks/0/series?kind=gpu&name=sm_clock_mhz",
    "/v1/runs/oracle/ranks/0/series?kind=token_entropy&name=blk.0.router",
    "/v1/runs/oracle/ranks/1/series?kind=grad_norm",
    "/v1/runs/oracle/ranks/0/rows",
    "/v1/runs/oracle/ranks/0/rows?page_size=5",
    "/v1/runs/oracle/ranks/0/rows?attempts=all&page_size=7",
    "/v1/runs/oracle/ranks/0/rows?columns=grad_norm,weight_norm,tokens,big_u,phase,flag,scalars&from_step=1&to_step=12",
    "/v1/runs/oracle/ranks/0/rows?columns=weight_norm,big_u&page_size=1",
    "/v1/runs/oracle/ranks/0/rows?columns=layers,moe_stats,lr,grad_norms,moe_counts&page_size=2",
    "/v1/runs/oracle/ranks/0/rows?columns=probe_json,system_json,extra_json&to_step=3",
    "/v1/runs/oracle/ranks/0/router?name=blk.0.router",
    "/v1/runs/oracle/ranks/0/router?name=blk.1.router&points=5",
    "/v1/runs/oracle/ranks/0/router?name=blk.0.router&from_step=2&to_step=13&points=5",
    "/v1/runs/oracle/ranks/0/router?name=blk.0.router&points=1",
    "/v1/runs/oracle/ranks/0/router?name=nope",
    "/v1/runs/oracle/ranks/0/series?kind=nope",
    "/v1/runs/oracle/ranks/0/series?kind=layer&name=nodot",
    "/v1/runs/oracle/ranks/0/rows?columns=nope",
    "/v1/runs/oracle/ranks/0/rows?page_token=00",
    "/v1/runs/oracle/ranks/0/rows?page_token=7b2276223a317d",
    "/v1/runs?page_token=zz",
    "/v1/runs?limit=0",
    "/v1/runs/no-such-run",
    "/v1/runs/oracle/ranks/9/report",
    "/v1/runs/oracle/ranks/x/report",
    "/v1/nothing",
];

/// Rows held and not yet written, for rank 0 only: a body's `held` that is not null.
struct Holding;

impl HeldRows for Holding {
    fn held(&self, _run_id: &str, rank: i32) -> Option<Held> {
        (rank == 0).then_some(Held {
            rows: 3,
            first_step: 14,
            last_step: 16,
        })
    }
}

async fn record(address: SocketAddr, label: &str, out: &mut String) {
    for path in PATHS {
        // With rows held and a folder reader: the bodies that name them.
        if label == "held" && !(*path == "/v1/status" || path.contains("/ranks/0/")) {
            continue;
        }
        // The catalog's status names the time it was built, which no store can pin.
        if label == "catalog" && *path == "/v1/status" {
            continue;
        }
        let mut path = path.to_string();
        for _ in 0..4 {
            let (status, body) = get(address, &path).await;
            writeln!(out, "=== {label} GET {path}\n{status}\n{body}").unwrap();
            let token = serde_json::from_str::<Value>(&body)
                .ok()
                .and_then(|body| body.get("next_page_token").and_then(Value::as_str).map(str::to_string));
            let Some(token) = token else { break };
            let base = path
                .split("&page_token=")
                .next()
                .unwrap()
                .split("?page_token=")
                .next()
                .unwrap();
            let glue = if base.contains('?') { '&' } else { '?' };
            path = format!("{base}{glue}page_token={token}");
        }
    }
}

async fn level(catalog: &Catalog) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while catalog.status().state != CatalogState::Ready {
        assert!(Instant::now() < deadline, "the catalog was not level within 30 s");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn every_route_gives_the_recorded_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let store_dir = dir.path().join("store");
    std::fs::create_dir_all(&store_dir).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&store_dir).unwrap());
    let storage = Storage::new(store.clone(), "".into());
    fill(&store_dir, &storage).await;

    let mut got = String::new();
    let plain = listen(Api::new(config(), store.clone(), "".into())).await;
    record(plain, "store", &mut got).await;
    let held = listen(
        Api::new(config(), store.clone(), "".into())
            .with_held(Arc::new(Holding))
            .with_records(Progress::default()),
    )
    .await;
    record(held, "held", &mut got).await;

    let settings = CatalogConfig {
        setting: CatalogSetting::Path(dir.path().join("catalog.sqlite3")),
        ..CatalogConfig::default()
    };
    let (_events, inbox) = catalog::channel(settings.queue);
    let CatalogStart::On(catalog) = Catalog::start(&settings, inbox, storage.clone(), "0123abcd", Some(&store_dir))
        .await
        .unwrap()
    else {
        panic!("the catalog is off")
    };
    level(&catalog).await;
    let indexed =
        listen(Api::new(config(), store.clone(), "".into()).with_index(Arc::new(CatalogIndex::new(catalog.reader()))))
            .await;
    record(indexed, "catalog", &mut got).await;
    catalog.stop().await;

    let file = FsPath::new(env!("CARGO_MANIFEST_DIR")).join("tests/read_api/byte_oracle.expected");
    if std::env::var_os("WRITE_BYTE_ORACLE").is_some() {
        std::fs::write(&file, &got).unwrap();
        return;
    }
    let wanted = std::fs::read_to_string(&file).expect("byte_oracle.expected: write it with WRITE_BYTE_ORACLE=1");
    for (line, (got, wanted)) in got.lines().zip(wanted.lines()).enumerate() {
        assert_eq!(got, wanted, "line {} of byte_oracle.expected", line + 1);
    }
    assert_eq!(got.lines().count(), wanted.lines().count(), "the number of lines");
    assert_eq!(got, wanted);
}
