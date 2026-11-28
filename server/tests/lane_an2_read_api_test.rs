//! Lane AN-2 (`WAVE_AN_CONTRACT.md` sections 2 to 6.3): the read API over a store, read from the store
//! alone (section 2.6). The cases are `sdk/tests/fixtures/wave_an/cases.json`'s; the parts are written
//! through `Storage`, so they are Zstd Parquet as the server writes them.
//!
//! - The bounded series keeps every spike and the first non-finite value of each bucket, and a short
//!   series is whole (`series_keeps_spikes`, `series_short_is_whole`).
//! - The scan pages by step range with named columns, a column some parts lack is null, the attempts are
//!   resolved or all, and a token whose view changed is refused (the `scan_*` cases).
//! - A read stops at the stored rows and names `stored_through` and `held` (`read_stops_at_stored`,
//!   with a held source standing in for lane FR-4's counters).
//! - The scalar series merges the training rows' values and the scalar-only rows' points
//!   (`scalar_series_merge`, `scalar_series_rolled_back`, both scenarios).
//! - Over HTTP: the allowlist, framing, the errors and the runs pages (`host_allowlist`,
//!   `framing_refused`, `api_errors`, `api_runs_page`).
//! - Over a store that counts its requests: a read never writes, the store path lists the store for a
//!   page of runs, and a page served by another [`RunsListing`] (the catalog at the seam) makes no
//!   store request at all.
//! - The attempt order the read side takes equals `Storage::attempt_order` on the same store.
//! - A part this build cannot decode (Snappy) is `503 store_unavailable` (round six: `500` was), and the
//!   server goes on; protocol 5's
//!   typed columns (`lr`, `grad_norms`, `layers`, `moe_stats`) are read by the series and written in their
//!   stored order by the scan.

use std::fmt;
use std::net::SocketAddr;
use std::path::Path as FsPath;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, Float64Array, Float64Builder, Int32Array, Int64Array, MapBuilder, StringArray, StringBuilder,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use futures::FutureExt;
use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions,
    PutOptions, PutPayload, PutResult,
};
use serde_json::{json, Value};
use tensorquill_server::http::{self, Api, HttpConfig};
use tensorquill_server::read::{
    Held, HeldRows, Index, Json, Page, Query, ReadError, RowsQuery, RunsQuery, SeriesQuery, StoreReader,
};
use tensorquill_server::storage::{AttemptEntry, AttemptOrder, PlacedBy, Storage};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const RUN: &str = "an-run";

fn cases() -> Vec<Value> {
    let text = std::fs::read_to_string(
        FsPath::new(env!("CARGO_MANIFEST_DIR")).join("../sdk/tests/fixtures/wave_an/cases.json"),
    )
    .unwrap();
    let document: Value = serde_json::from_str(&text).unwrap();
    document["cases"].as_array().unwrap().clone()
}

fn case(name: &str) -> Value {
    cases()
        .into_iter()
        .find(|case| case["name"] == name)
        .unwrap_or_else(|| panic!("no case {name}"))
}

/// Every number as a float, so `1` and `1.0` compare equal, as they do in Python.
fn norm(value: &Value) -> Value {
    match value {
        Value::Number(number) => json!(number.as_f64().unwrap()),
        Value::Array(items) => Value::Array(items.iter().map(norm).collect()),
        Value::Object(members) => {
            Value::Object(members.iter().map(|(key, value)| (key.clone(), norm(value))).collect())
        }
        other => other.clone(),
    }
}

/// A body, as the reader gives it (JSON text) or as the index does (`Json`).
trait Text {
    fn json_text(&self) -> String;
}

impl Text for Json {
    fn json_text(&self) -> String {
        self.text()
    }
}

impl Text for String {
    fn json_text(&self) -> String {
        self.clone()
    }
}

fn value(json: &impl Text) -> Value {
    serde_json::from_str(&json.json_text()).unwrap()
}

/// One row of a part or a scalars object.
#[derive(Clone, Default)]
struct Row {
    step: i64,
    grad_norm: Option<f64>,
    clip_grad_norm: Option<f64>,
    scalars: Option<Vec<(String, f64)>>,
    seq: Option<i64>,
    layers_json: Option<String>,
}

/// Rows of one attempt as one batch: protocol 5's names for the columns these tests read. `clip` says
/// whether the batch has `clip_grad_norm` at all, `layers` whether it has `layers_json`.
fn batch(attempt: i64, rows: &[Row], clip: bool, layers: bool) -> RecordBatch {
    let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    for row in rows {
        match &row.scalars {
            Some(entries) => {
                for (key, value) in entries {
                    scalars.keys().append_value(key);
                    scalars.values().append_value(*value);
                }
                scalars.append(true).unwrap();
            }
            None => scalars.append(false).unwrap(),
        }
    }
    let scalars = scalars.finish();
    let mut fields = vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("grad_norm", DataType::Float64, true),
    ];
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(vec![RUN; rows.len()])),
        Arc::new(Int32Array::from(vec![0; rows.len()])),
        Arc::new(Int64Array::from(vec![attempt; rows.len()])),
        Arc::new(Int64Array::from(rows.iter().map(|row| row.step).collect::<Vec<_>>())),
        Arc::new(Float64Array::from(
            rows.iter().map(|row| row.grad_norm).collect::<Vec<_>>(),
        )),
    ];
    if clip {
        fields.push(Field::new("clip_grad_norm", DataType::Float64, true));
        columns.push(Arc::new(Float64Array::from(
            rows.iter().map(|row| row.clip_grad_norm).collect::<Vec<_>>(),
        )));
    }
    fields.push(Field::new("scalars", scalars.data_type().clone(), true));
    columns.push(Arc::new(scalars));
    fields.push(Field::new("seq", DataType::Int64, true));
    columns.push(Arc::new(Int64Array::from(
        rows.iter().map(|row| row.seq).collect::<Vec<_>>(),
    )));
    if layers {
        fields.push(Field::new("layers_json", DataType::Utf8, true));
        columns.push(Arc::new(StringArray::from(
            rows.iter().map(|row| row.layers_json.clone()).collect::<Vec<_>>(),
        )));
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

struct Store {
    _dir: tempfile::TempDir,
    store: Arc<dyn ObjectStore>,
    storage: Storage,
}

fn store() -> Store {
    let dir = tempfile::tempdir().unwrap();
    // Every store a server has started on holds its ID (L3); `/healthz` asks for it.
    std::fs::write(dir.path().join("store.json"), br#"{"store_id": "0123"}"#).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    Store {
        storage: Storage::new(store.clone(), "".into()),
        store,
        _dir: dir,
    }
}

impl Store {
    async fn part(&self, attempt: i64, rows: &[Row], clip: bool) {
        let first = rows.iter().map(|row| row.step).min().unwrap();
        let last = rows.iter().map(|row| row.step).max().unwrap();
        self.storage
            .write_part(RUN, 0, attempt, &[batch(attempt, rows, clip, false)], first, last)
            .await
            .unwrap();
    }

    async fn scalars(&self, attempt: i64, rows: &[Row]) {
        let first = rows.iter().filter_map(|row| row.seq).min().unwrap();
        let last = rows.iter().filter_map(|row| row.seq).max().unwrap();
        self.storage
            .write_scalars(RUN, 0, attempt, &[batch(attempt, rows, false, false)], first, last)
            .await
            .unwrap();
    }

    async fn order(&self, attempts: &[i64]) {
        let order = AttemptOrder {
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
        self.storage.write_attempts(RUN, 0, &order).await.unwrap();
    }

    fn reader(&self) -> StoreReader {
        StoreReader::new(self.store.clone(), "".into())
    }

    /// Writes the blocks of a scan case (`{"attempt", "steps", "columns"}`), each as one part.
    async fn blocks(&self, blocks: &Value) {
        for block in blocks.as_array().unwrap() {
            let (first, last) = (block["steps"][0].as_i64().unwrap(), block["steps"][1].as_i64().unwrap());
            let columns = block.get("columns").cloned().unwrap_or(json!({}));
            let rule = |name: &str, step: i64| match &columns[name] {
                Value::String(rule) if rule == "step/10" => Some(step as f64 / 10.0),
                Value::Number(number) => number.as_f64(),
                _ => None,
            };
            let rows: Vec<Row> = (first..=last)
                .map(|step| Row {
                    step,
                    grad_norm: rule("grad_norm", step),
                    clip_grad_norm: rule("clip_grad_norm", step),
                    ..Row::default()
                })
                .collect();
            self.part(
                block["attempt"].as_i64().unwrap(),
                &rows,
                columns.get("clip_grad_norm").is_some(),
            )
            .await;
        }
    }
}

fn rows_query(text: &str) -> RowsQuery {
    RowsQuery::parse(&Query::parse(Some(text))).unwrap()
}

fn series_query(text: &str) -> SeriesQuery {
    SeriesQuery::parse(&Query::parse(Some(text))).unwrap()
}

/// Every page of a scan, as the cases write them: the rows, and whether a token came with them.
async fn pages(reader: &StoreReader, query: &str) -> Vec<Value> {
    let mut out = Vec::new();
    let mut token: Option<String> = None;
    for _ in 0..100 {
        let text = match &token {
            Some(token) => format!("{query}&page_token={token}"),
            None => query.to_string(),
        };
        let page = value(&reader.rows(RUN, 0, &rows_query(&text), None).await.unwrap());
        token = page.get("next_page_token").and_then(Value::as_str).map(String::from);
        out.push(json!({"rows": page["rows"], "next": token.is_some()}));
        if token.is_none() {
            break;
        }
    }
    out
}

fn columns_param(given: &Value) -> String {
    given["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap())
        .collect::<Vec<_>>()
        .join(",")
}

// --- section 3.1 ---------------------------------------------------------------------------------

#[tokio::test]
async fn the_bounded_series_is_the_cases() {
    for name in ["series_keeps_spikes", "series_short_is_whole"] {
        let case = case(name);
        let spec = &case["input"]["series"];
        let set = spec["set"].as_object().unwrap();
        let values: Vec<f64> = (0..spec["steps"].as_i64().unwrap())
            .map(|step| match set.get(&step.to_string()) {
                Some(Value::String(text)) if text == "nan" => f64::NAN,
                Some(value) => value.as_f64().unwrap(),
                None => spec["value"].as_f64().unwrap(),
            })
            .collect();
        let store = store();
        for chunk in values.iter().enumerate().collect::<Vec<_>>().chunks(50) {
            let rows: Vec<Row> = chunk
                .iter()
                .map(|(step, value)| Row {
                    step: *step as i64,
                    grad_norm: Some(**value),
                    ..Row::default()
                })
                .collect();
            store.part(1732400000000, &rows, false).await;
        }
        let got = value(
            &store
                .reader()
                .series(
                    RUN,
                    0,
                    &series_query(&format!("kind=grad_norm&points={}", case["input"]["points"])),
                    None,
                )
                .await
                .unwrap(),
        );
        let got = json!({"points": got["points"], "downsampled": got["downsampled"], "of": got["of"], "buckets": got["buckets"]});
        assert_eq!(norm(&got), norm(&case["expect"]), "{name}");
    }
}

#[tokio::test]
async fn a_protocol_4_layer_is_read_from_its_json_text() {
    let store = store();
    let rows: Vec<Row> = (0..3)
        .map(|step| Row {
            step,
            layers_json: Some(format!(r#"{{"blocks.0": {{"rms": {step}.5}}, "b": {{"rms": "nan"}}}}"#)),
            ..Row::default()
        })
        .collect();
    store
        .storage
        .write_part(RUN, 0, 1, &[batch(1, &rows, false, true)], 0, 2)
        .await
        .unwrap();
    let reader = store.reader();
    let got = value(
        &reader
            .series(RUN, 0, &series_query("kind=layer&name=blocks.0.rms"), None)
            .await
            .unwrap(),
    );
    assert_eq!(norm(&got["points"]), norm(&json!([[0, 0.5], [1, 1.5], [2, 2.5]])));
    let got = value(
        &reader
            .series(RUN, 0, &series_query("kind=layer&name=b.rms"), None)
            .await
            .unwrap(),
    );
    assert_eq!(got["points"], json!([[0, "nan"], [1, "nan"], [2, "nan"]]));
}

// --- section 3.2 ---------------------------------------------------------------------------------

#[tokio::test]
async fn the_scan_pages_by_step_range_and_names_its_columns() {
    for name in ["scan_pages_by_step_range", "scan_named_columns_only"] {
        let case = case(name);
        let given = &case["input"];
        let store = store();
        store.blocks(&given["rows"]).await;
        let mut query = format!("columns={}&page_size={}", columns_param(given), given["page_size"]);
        for key in ["from_step", "to_step"] {
            if let Some(step) = given.get(key) {
                query.push_str(&format!("&{key}={step}"));
            }
        }
        assert_eq!(
            norm(&json!(pages(&store.reader(), &query).await)),
            norm(&case["expect"]["pages"]),
            "{name}"
        );
    }
}

#[tokio::test]
async fn the_scan_resolves_the_attempts_or_keeps_them_all() {
    let case = case("scan_resolved_attempts");
    for (given, expect) in case["input"]
        .as_array()
        .unwrap()
        .iter()
        .zip(case["expect"].as_array().unwrap())
    {
        let store = store();
        store.blocks(&given["rows"]).await;
        let order: Vec<i64> = given["order"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a.as_i64().unwrap())
            .collect();
        store.order(&order).await;
        let query = format!(
            "columns={}&page_size={}&attempts={}",
            columns_param(given),
            given["page_size"],
            given["attempts"].as_str().unwrap()
        );
        assert_eq!(
            norm(&json!(pages(&store.reader(), &query).await)),
            norm(&expect["pages"])
        );
    }
}

#[tokio::test]
async fn a_token_is_refused_when_an_attempt_starts_at_or_below_its_boundary() {
    let case = case("scan_view_changed");
    let given = &case["input"];
    let expect = &case["expect"];
    for (change, after) in given["changes"]
        .as_array()
        .unwrap()
        .iter()
        .zip(expect["after"].as_array().unwrap())
    {
        let store = store();
        store.blocks(&given["before"]).await;
        let reader = store.reader();
        let query = format!("page_size={}", given["page_size"]);
        let first = value(&reader.rows(RUN, 0, &rows_query(&query), None).await.unwrap());
        let steps: Vec<i64> = first["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["step"].as_i64().unwrap())
            .collect();
        assert_eq!(json!(steps), expect["first_page_steps"]);
        let token = first["next_page_token"].as_str().unwrap().to_string();
        store.blocks(&change["added"]).await;
        let order: Vec<i64> = change["order"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a.as_i64().unwrap())
            .collect();
        store.order(&order).await;
        match reader
            .rows(RUN, 0, &rows_query(&format!("{query}&page_token={token}")), None)
            .await
        {
            Err(ReadError { status, code, .. }) => assert_eq!(json!({"status": status, "code": code}), *after),
            Ok(page) => {
                let page = value(&page);
                let got: Vec<Value> = page["rows"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|row| json!([row["attempt"], row["step"]]))
                    .collect();
                assert_eq!(json!({"status": 200, "steps": got}), *after);
            }
        }
    }
}

#[tokio::test]
async fn a_column_no_part_has_is_refused_and_a_token_of_another_query_too() {
    let store = store();
    store
        .blocks(&json!([{"attempt": 1, "steps": [0, 9], "columns": {"grad_norm": "step/10"}}]))
        .await;
    let reader = store.reader();
    let error = reader
        .rows(RUN, 0, &rows_query("columns=no_such"), None)
        .await
        .unwrap_err();
    assert_eq!((error.status, error.code), (400, "unknown_column"));
    let first = value(&reader.rows(RUN, 0, &rows_query("page_size=3"), None).await.unwrap());
    let token = first["next_page_token"].as_str().unwrap();
    let error = reader
        .rows(
            RUN,
            0,
            &rows_query(&format!("page_size=3&from_step=2&page_token={token}")),
            None,
        )
        .await
        .unwrap_err();
    assert_eq!((error.status, error.code), (400, "bad_parameter"));
}

// --- section 4 -----------------------------------------------------------------------------------

struct Holding(Held);

impl HeldRows for Holding {
    fn held(&self, run_id: &str, rank: i32) -> Option<Held> {
        (run_id == RUN && rank == 0).then_some(self.0)
    }
}

#[tokio::test]
async fn a_read_stops_at_the_stored_rows_and_names_what_is_held() {
    let case = case("read_stops_at_stored");
    let given = &case["input"];
    let attempt = given["attempt"].as_i64().unwrap();
    let store = store();
    for part in given["parts"].as_array().unwrap() {
        let rows: Vec<Row> = (part[0].as_i64().unwrap()..=part[1].as_i64().unwrap())
            .map(|step| Row {
                step,
                grad_norm: Some(1.0),
                ..Row::default()
            })
            .collect();
        store.part(attempt, &rows, false).await;
    }
    let held = &given["held"];
    let held = Held {
        rows: held["rows"].as_u64().unwrap(),
        first_step: held["first_step"].as_i64().unwrap(),
        last_step: held["last_step"].as_i64().unwrap(),
    };
    let reader = store.reader();
    let series = value(
        &reader
            .series(RUN, 0, &series_query("kind=grad_norm"), Some(held))
            .await
            .unwrap(),
    );
    let rows = value(
        &reader
            .rows(RUN, 0, &rows_query("page_size=10000"), Holding(held).held(RUN, 0))
            .await
            .unwrap(),
    );
    let expect = &case["expect"];
    for got in [&series, &rows] {
        assert_eq!(got["stored_through"], expect["stored_through"]);
        assert_eq!(got["held"], expect["held"]);
    }
    assert_eq!(
        series["points"].as_array().unwrap().last().unwrap()[0],
        expect["returned_last_step"]
    );
    assert_eq!(
        rows["rows"].as_array().unwrap().last().unwrap()["step"],
        expect["returned_last_step"]
    );
    let unheld = value(
        &reader
            .series(RUN, 0, &series_query("kind=grad_norm"), None)
            .await
            .unwrap(),
    );
    assert_eq!(unheld["held"], Value::Null);
}

// --- section 5 -----------------------------------------------------------------------------------

#[tokio::test]
async fn the_scalar_series_is_the_cases_resolved_and_with_every_attempt() {
    for name in ["scalar_series_merge", "scalar_series_rolled_back"] {
        let case = case(name);
        let scenarios: Vec<(Value, Value)> = match &case["input"] {
            Value::Array(given) => given
                .iter()
                .cloned()
                .zip(case["expect"].as_array().unwrap().iter().cloned())
                .collect(),
            given => vec![(given.clone(), case["expect"].clone())],
        };
        for (given, expect) in scenarios {
            let store = store();
            let order: Vec<i64> = given["order"]
                .as_array()
                .unwrap()
                .iter()
                .map(|a| a.as_i64().unwrap())
                .collect();
            let scalars = |item: &Value| {
                Some(
                    item["scalars"]
                        .as_object()
                        .unwrap()
                        .iter()
                        .map(|(k, v)| (k.clone(), v.as_f64().unwrap()))
                        .collect::<Vec<_>>(),
                )
            };
            for attempt in &order {
                let training: Vec<Row> = given["training"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|item| item["attempt"] == *attempt)
                    .map(|item| Row {
                        step: item["step"].as_i64().unwrap(),
                        grad_norm: Some(1.0),
                        scalars: scalars(item),
                        ..Row::default()
                    })
                    .collect();
                if !training.is_empty() {
                    store.part(*attempt, &training, false).await;
                }
                let mut scalar_only: Vec<Row> = given["scalar_only"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|item| item["attempt"] == *attempt)
                    .map(|item| Row {
                        step: item["step"].as_i64().unwrap(),
                        seq: item["seq"].as_i64(),
                        scalars: scalars(item),
                        ..Row::default()
                    })
                    .collect();
                scalar_only.sort_by_key(|row| row.seq);
                if !scalar_only.is_empty() {
                    store.scalars(*attempt, &scalar_only).await;
                }
            }
            store.order(&order).await;
            let attempts = given.get("attempts").and_then(Value::as_str).unwrap_or("resolved");
            let query = format!(
                "kind=scalar&name={}&attempts={attempts}",
                given["name"].as_str().unwrap()
            );
            let got = value(
                &store
                    .reader()
                    .series(RUN, 0, &series_query(&query), None)
                    .await
                    .unwrap(),
            );
            assert_eq!(norm(&got["points"]), norm(&expect["points"]), "{name} {attempts}");
            assert_eq!(got["downsampled"], json!(false));
        }
    }
}

// --- over HTTP -----------------------------------------------------------------------------------

async fn listen(api: Api) -> SocketAddr {
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    // Kept for the rest of the test process: the read API runs on a runtime of its own.
    std::mem::forget(http::start(listener, Arc::new(api)).unwrap());
    address
}

/// One GET with the `Host` and `Origin` given (no `Host` at all for none): the status, the headers in
/// lower case and the body.
async fn get(
    address: SocketAddr,
    path: &str,
    host: Option<&str>,
    origin: Option<&str>,
) -> (u16, Vec<(String, String)>, String) {
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    let mut request = format!("GET {path} HTTP/1.1\r\n");
    if let Some(host) = host {
        request.push_str(&format!("Host: {host}\r\n"));
    }
    if let Some(origin) = origin {
        request.push_str(&format!("Origin: {origin}\r\n"));
    }
    request.push_str("Connection: close\r\n\r\n");
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut answer = Vec::new();
    stream.read_to_end(&mut answer).await.unwrap();
    let answer = String::from_utf8(answer).unwrap();
    let (head, body) = answer.split_once("\r\n\r\n").unwrap();
    let mut lines = head.lines();
    let status: u16 = lines.next().unwrap().split(' ').nth(1).unwrap().parse().unwrap();
    let headers = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.to_ascii_lowercase(), value.trim().to_string()))
        .collect();
    (status, headers, body.to_string())
}

fn code(body: &str) -> Value {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|body| body.get("error").map(|error| error["code"].clone()))
        .unwrap_or(Value::Null)
}

fn config() -> HttpConfig {
    HttpConfig {
        store_id: Some("0123".into()),
        protocol: 5,
        ..HttpConfig::default()
    }
}

#[tokio::test]
async fn the_allowlist_and_framing_are_the_cases() {
    let allowlist = case("host_allowlist");
    let store = store();
    let mut config = config();
    config.allow_hosts = allowlist["input"]["allow_host"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| http::allow_host_name(name.as_str().unwrap()).unwrap())
        .collect();
    let address = listen(Api::new(config, store.store.clone(), "".into())).await;
    let mut got = Vec::new();
    for request in allowlist["input"]["requests"].as_array().unwrap() {
        let (status, headers, body) = get(
            address,
            request["path"].as_str().unwrap(),
            request["host"].as_str(),
            request.get("origin").and_then(Value::as_str),
        )
        .await;
        got.push(json!({"status": status, "code": code(&body)}));
        let header = |name: &str| {
            headers
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value.clone())
        };
        assert_eq!(header("x-frame-options").as_deref(), Some("DENY"), "{request}");
        assert_eq!(
            header("content-security-policy").as_deref(),
            Some("frame-ancestors 'none'"),
            "{request}"
        );
        assert!(header("access-control-allow-origin").is_none());
    }
    assert_eq!(json!(got), allowlist["expect"]);
    let framing = case("framing_refused");
    for request in framing["input"]["requests"].as_array().unwrap() {
        let host = request
            .get("host")
            .and_then(Value::as_str)
            .map(String::from)
            .unwrap_or(address.to_string());
        let (_, headers, _) = get(address, request["path"].as_str().unwrap(), Some(&host), None).await;
        for (name, wanted) in framing["expect"][0].as_object().unwrap() {
            let found = headers
                .iter()
                .find(|(key, _)| *key == name.to_ascii_lowercase())
                .map(|(_, value)| value.as_str());
            assert_eq!(found, wanted.as_str(), "{request} {name}");
        }
    }
}

#[tokio::test]
async fn the_errors_are_the_cases_and_health_says_ok() {
    let case = case("api_errors");
    let store = store();
    store
        .blocks(&json!([{"attempt": 1, "steps": [0, 9], "columns": {"grad_norm": "step/10"}}]))
        .await;
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let host = address.to_string();
    let mut got = Vec::new();
    for request in case["input"]["requests"].as_array().unwrap() {
        let (status, _, body) = get(address, request["path"].as_str().unwrap(), Some(&host), None).await;
        got.push(json!({"status": status, "code": code(&body)}));
    }
    assert_eq!(json!(got), case["expect"]);
    let (status, headers, body) = get(address, "/healthz", None, None).await;
    assert_eq!((status, body.as_str()), (200, "ok"));
    assert!(headers
        .iter()
        .any(|(name, value)| name == "content-type" && value.starts_with("text/plain")));
    let (_, _, body) = get(address, "/v1/status", Some(&host), None).await;
    let status: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        (
            status["protocol"].clone(),
            status["read_api"].clone(),
            status["store_id"].clone()
        ),
        (json!(5), json!(1), json!("0123"))
    );
    assert_eq!(status["catalog"]["state"], "off");
    for (path, wanted) in [
        ("/v1/nothing", (404, "not_found")),
        ("/v1/runs?typo=1", (400, "bad_parameter")),
        ("/v1/runs/an-run/ranks/0/series?kind=loss", (400, "bad_parameter")),
    ] {
        let (status, _, body) = get(address, path, Some(&host), None).await;
        assert_eq!((status, code(&body)), (wanted.0, json!(wanted.1)), "{path}");
    }
}

fn write_json(dir: &FsPath, relative: &str, document: &Value) {
    let path = dir.join(relative);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, serde_json::to_vec(document).unwrap()).unwrap();
}

#[tokio::test]
async fn the_runs_are_paged_newest_status_first_then_by_run_id() {
    let case = case("api_runs_page");
    let store = store();
    for run in case["input"]["runs"].as_array().unwrap() {
        let id = run["run_id"].as_str().unwrap();
        write_json(
            store._dir.path(),
            &format!("runs/{id}/run.json"),
            &json!({"run_id": id, "project": run["project"]}),
        );
        write_json(
            store._dir.path(),
            &format!("runs/{id}/watchdog.json"),
            &json!({"run_id": id, "written_at_ms": run["status_written_ms"], "summary": "finished", "ranks": [{"rank": 0, "last_step": 9}]}),
        );
        write_json(
            store._dir.path(),
            &format!("runs/{id}/rank=0/incidents.json"),
            &json!({"attempt": 1, "last_step": 9, "incidents": [{"kind": "non_finite", "class": "invariant", "step": 4}], "kind_checks": {"non_finite": {"value": "checked"}}}),
        );
    }
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let host = address.to_string();
    let limit = case["input"]["limit"].as_u64().unwrap();
    let mut pages = Vec::new();
    let mut token: Option<String> = None;
    loop {
        let path = format!(
            "/v1/runs?limit={limit}{}",
            token
                .as_ref()
                .map_or(String::new(), |token| format!("&page_token={token}"))
        );
        let (status, _, body) = get(address, &path, Some(&host), None).await;
        assert_eq!(status, 200, "{body}");
        let page: Value = serde_json::from_str(&body).unwrap();
        pages.push(
            page["runs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|run| run["run_id"].clone())
                .collect::<Vec<_>>(),
        );
        if pages.len() == 1 {
            let first = &page["runs"][0];
            assert_eq!(first["project"], "p");
            assert_eq!(first["state"], "finished");
            assert_eq!(first["last_step"], 9);
            assert_eq!(first["incidents"], json!({"invariant": 1}));
            assert_eq!(
                first["first_incident"],
                json!({"rank": 0, "kind": "non_finite", "class": "invariant", "step": 4})
            );
            assert_eq!(first["kind_checks"], json!({"checked": 1}));
        }
        token = page.get("next_page_token").and_then(Value::as_str).map(String::from);
        if token.is_none() {
            break;
        }
    }
    assert_eq!(json!(pages), case["expect"]);
    let (_, _, body) = get(address, "/v1/runs?project=q", Some(&host), None).await;
    let page: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        page["runs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|run| run["run_id"].clone())
            .collect::<Vec<_>>(),
        [json!("r-c"), json!("r-e")]
    );
}

// --- a store that counts its requests ------------------------------------------------------------

#[derive(Debug, Default)]
struct Counts {
    gets: AtomicUsize,
    lists: AtomicUsize,
    puts: AtomicUsize,
}

#[derive(Debug)]
struct Counting {
    inner: Arc<dyn ObjectStore>,
    counts: Arc<Counts>,
}

impl fmt::Display for Counting {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Counting({})", self.inner)
    }
}

impl ObjectStore for Counting {
    fn put_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<PutResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        self.counts.puts.fetch_add(1, Ordering::SeqCst);
        self.inner.put_opts(location, payload, opts)
    }

    fn put_multipart_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 Path,
        opts: PutMultipartOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<Box<dyn MultipartUpload>>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        self.counts.puts.fetch_add(1, Ordering::SeqCst);
        self.inner.put_multipart_opts(location, opts)
    }

    fn get_opts<'life0, 'life1, 'async_trait>(
        &'life0 self,
        location: &'life1 Path,
        options: GetOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<GetResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        self.counts.gets.fetch_add(1, Ordering::SeqCst);
        self.inner.get_opts(location, options)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.counts.puts.fetch_add(1, Ordering::SeqCst);
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.counts.lists.fetch_add(1, Ordering::SeqCst);
        self.inner.list(prefix)
    }

    fn list_with_delimiter<'life0, 'life1, 'async_trait>(
        &'life0 self,
        prefix: Option<&'life1 Path>,
    ) -> BoxFuture<'async_trait, object_store::Result<ListResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        self.counts.lists.fetch_add(1, Ordering::SeqCst);
        self.inner.list_with_delimiter(prefix)
    }

    fn copy_opts<'life0, 'life1, 'life2, 'async_trait>(
        &'life0 self,
        from: &'life1 Path,
        to: &'life2 Path,
        options: CopyOptions,
    ) -> BoxFuture<'async_trait, object_store::Result<()>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        Self: 'async_trait,
    {
        self.counts.puts.fetch_add(1, Ordering::SeqCst);
        self.inner.copy_opts(from, to, options)
    }
}

/// A page of runs from somewhere else than the store: the catalog's place at the seam.
struct Indexed;

impl Index for Indexed {
    fn runs_page<'a>(&'a self, _query: &'a RunsQuery) -> BoxFuture<'a, Result<Option<Page>, ReadError>> {
        async {
            Ok(Some(Page {
                items: vec![Json::obj().with("run_id", "from-the-index")],
                next_page_token: None,
            }))
        }
        .boxed()
    }

    fn catalog(&self) -> Json {
        Json::obj()
            .with("state", "ready")
            .with("stale", 0i64)
            .with("built_at_ms", 1i64)
    }
}

#[tokio::test]
async fn a_read_never_writes_and_a_first_page_from_an_index_makes_no_store_request() {
    let store = store();
    store
        .blocks(&json!([{"attempt": 1, "steps": [0, 9], "columns": {"grad_norm": "step/10"}}]))
        .await;
    write_json(
        store._dir.path(),
        "runs/an-run/watchdog.json",
        &json!({"written_at_ms": 5, "ranks": [{"rank": 0}]}),
    );
    let counts = Arc::new(Counts::default());
    let counting: Arc<dyn ObjectStore> = Arc::new(Counting {
        inner: store.store.clone(),
        counts: counts.clone(),
    });
    let address = listen(Api::new(config(), counting.clone(), "".into())).await;
    let host = address.to_string();
    for path in [
        "/v1/runs",
        "/v1/runs/an-run",
        "/v1/runs/an-run/ranks",
        "/v1/runs/an-run/status",
        "/v1/runs/an-run/incidents",
        "/v1/runs/an-run/ranks/0/series?kind=grad_norm",
        "/v1/runs/an-run/ranks/0/rows?columns=grad_norm&page_size=3",
        "/healthz",
    ] {
        let (status, _, body) = get(address, path, Some(&host), None).await;
        assert!(status == 200, "{path}: {status} {body}");
    }
    assert_eq!(
        counts.puts.load(Ordering::SeqCst),
        0,
        "a read put, copied or deleted an object"
    );
    // The store path lists the store for a page of runs: `runs/`, then the page's run folders.
    let before = counts.lists.load(Ordering::SeqCst);
    get(address, "/v1/runs", Some(&host), None).await;
    assert_eq!(counts.lists.load(Ordering::SeqCst) - before, 2);
    // Another listing behind the same path: no store request at all.
    let indexed = listen(Api::new(config(), counting, "".into()).with_index(Arc::new(Indexed))).await;
    let host = indexed.to_string();
    let (lists, gets) = (counts.lists.load(Ordering::SeqCst), counts.gets.load(Ordering::SeqCst));
    let (status, _, body) = get(indexed, "/v1/runs", Some(&host), None).await;
    assert_eq!(
        (status, body.as_str()),
        (200, r#"{"runs":[{"run_id":"from-the-index"}]}"#)
    );
    let (_, _, body) = get(indexed, "/v1/status", Some(&host), None).await;
    assert!(
        body.contains(r#""catalog":{"state":"ready","stale":0,"built_at_ms":1}"#),
        "{body}"
    );
    assert_eq!(
        (counts.lists.load(Ordering::SeqCst), counts.gets.load(Ordering::SeqCst)),
        (lists, gets)
    );
}

#[tokio::test]
async fn the_read_side_takes_the_attempt_order_storage_takes() {
    let store = store();
    // attempts.json lists 30 then 10; 20 has parts and is not listed, so it goes just before the newest.
    for (attempt, first) in [(10, 0), (20, 20), (30, 40)] {
        let rows: Vec<Row> = (first..first + 5).map(|step| Row { step, ..Row::default() }).collect();
        store.part(attempt, &rows, false).await;
    }
    store.order(&[30, 10]).await;
    let page = value(
        &store
            .reader()
            .rows(RUN, 0, &rows_query("attempts=all"), None)
            .await
            .unwrap(),
    );
    let mut seen: Vec<i64> = Vec::new();
    for row in page["rows"].as_array().unwrap() {
        let attempt = row["attempt"].as_i64().unwrap();
        if seen.last() != Some(&attempt) {
            seen.push(attempt);
        }
    }
    assert_eq!(seen, store.storage.attempt_order(RUN, 0).await.unwrap().attempts());
    assert_eq!(seen, [30, 20, 10]);
}

// --- a part this build cannot decode, and protocol 5's typed columns ------------------------------

/// A Parquet file of three rows (`run_id`, `rank`, `attempt`, `step`, `grad_norm`) compressed with
/// Snappy, written by pyarrow 26.0.1 on Nov 28, 2026 (`pq.write_table(table, compression="snappy")`): as an
/// outside tool might put one into a store. This build's Parquet has the zstd codec only.
const SNAPPY_PART: [&str; 16] = [
    "504152311504151415184c150215001200000a2406000000616e2d72756e1500151215162c15061510150615061c00000009",
    "2002000000060101060015041508150c4c15021500120000040c000000001500151215162c15061510150615061c00000009",
    "200200000006010106001504151015144c15021500120000081c01000000000000001500151215162c15061510150615061c",
    "000000092002000000060101060015041530152c4c150615001200001800000d013c01000000000000000200000000000000",
    "1500151415182c15061510150615061c0000000a240200000006010203240015041530152c4c150615001200001800000501",
    "04f03f05072800004000000000000008401500151415182c15061510150615061c0000000a24020000000601020324001504",
    "196c35001806736368656d61150a00150c2502180672756e5f696425004c1c00000015022502180472616e6b001504250218",
    "07617474656d7074001504250218047374657000150a25021809677261645f6e6f726d001606191c195c26001c150c193500",
    "061019180672756e5f69641502160616681670263c2608292c15041500150200150015101502003c16241906192600060000",
    "0026001c1502193500061019180472616e6b15021606165c166426a0012678292c15041500150200150015101502003c2906",
    "1926000600000026001c15041935000610191807617474656d7074150216061664166c268c0226dc01292c15041500150200",
    "150015101502003c29061926000600000026001c15041935000610191804737465701502160616860116860126900326c802",
    "292c15041500150200150015101502003c29061926000600000026001c150a1935000610191809677261645f6e6f726d1502",
    "160616860116860126960426ce03292c15041500150200150015101502003c29061926000600000016b4041606260816cc04",
    "002820706172717565742d6370702d6172726f772076657273696f6e2032362e302e31195c1c00001c00001c00001c00001c",
    "000000c701000050415231",
];

fn snappy_part() -> Vec<u8> {
    let text: String = SNAPPY_PART.concat();
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap())
        .collect()
}

#[tokio::test]
async fn a_part_this_build_cannot_decode_is_store_unavailable_and_the_server_goes_on() {
    let store = store();
    let folder = store._dir.path().join("runs/an-run/rank=0/attempt=1");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("part-00000000-00000002.parquet"), snappy_part()).unwrap();
    let address = listen(Api::new(config(), store.store.clone(), "".into())).await;
    let host = address.to_string();
    for path in [
        "/v1/runs/an-run/ranks/0/series?kind=grad_norm",
        "/v1/runs/an-run/ranks/0/rows?columns=grad_norm",
    ] {
        let answer = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            get(address, path, Some(&host), None),
        )
        .await;
        let (status, headers, body) = answer.expect("the request was answered");
        assert_eq!(
            (status, code(&body)),
            (503, json!("store_unavailable")),
            "{path}: {body}"
        );
        // The body names no part and no local path: the cause is in the server's log (section 2.5).
        assert!(
            !body.contains(".parquet") && !body.contains(&*store._dir.path().to_string_lossy()),
            "{body}"
        );
        assert!(headers
            .iter()
            .any(|(name, value)| name == "x-frame-options" && value == "DENY"));
    }
    let (status, _, _) = get(address, "/v1/runs/an-run", Some(&host), None).await;
    assert_eq!(status, 200, "the server goes on serving");
}

/// Protocol 5's typed columns, read from JSON by Arrow's own reader: `lr` a list, `grad_norms` a map,
/// `layers` and `moe_stats` maps of structs. The series reads each kind; the scan writes each map and
/// struct as an object in its stored order (entries `z` before `a`, fields in the schema's order).
#[tokio::test]
async fn protocol_5s_typed_columns_are_read_by_the_series_and_written_in_order_by_the_scan() {
    let entry = |value: DataType| {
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
    };
    let layer = DataType::Struct(
        vec![
            Field::new("mean", DataType::Float64, true),
            Field::new("std", DataType::Float64, true),
        ]
        .into(),
    );
    let moe = DataType::Struct(
        vec![
            Field::new("routed_tokens", DataType::Int64, true),
            Field::new("entropy", DataType::Float64, true),
        ]
        .into(),
    );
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
        Field::new("grad_norms", entry(DataType::Float64), true),
        Field::new("layers", entry(layer), true),
        Field::new("moe_stats", entry(moe), true),
    ]));
    // Written as text, not with `json!`: serde_json's objects here sort their keys, and the point is an
    // order that is not sorted.
    let rows: String = (0..3)
        .map(|step| {
            format!(
                concat!(
                    r#"{{"run_id": "an-run", "rank": 0, "attempt": 1, "step": {step}, "lr": [{lr}, 9.0], "#,
                    r#""grad_norms": {{"w.z": {step}.0, "w.a": 7.0}}, "#,
                    r#""layers": {{"z.block": {{"mean": {step}.5, "std": 1.0}}, "a.block": {{"mean": -1.0, "std": 2.0}}}}, "#,
                    r#""moe_stats": {{"router.0": {{"routed_tokens": {tokens}, "entropy": 0.25}}}}}}"#,
                    "\n"
                ),
                step = step,
                lr = 0.001 * (step + 1) as f64,
                tokens = 10 + step,
            )
        })
        .collect();
    let batch = arrow::json::ReaderBuilder::new(schema)
        .build(std::io::Cursor::new(rows))
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let store = store();
    store.storage.write_part(RUN, 0, 1, &[batch], 0, 2).await.unwrap();
    let reader = store.reader();
    for (query, wanted) in [
        ("kind=lr", json!([[0, 0.001], [1, 0.002], [2, 0.003]])),
        ("kind=param_grad&name=w.z", json!([[0, 0.0], [1, 1.0], [2, 2.0]])),
        ("kind=layer&name=z.block.mean", json!([[0, 0.5], [1, 1.5], [2, 2.5]])),
        (
            "kind=moe&name=router.0.routed_tokens",
            json!([[0, 10], [1, 11], [2, 12]]),
        ),
    ] {
        let got = value(&reader.series(RUN, 0, &series_query(query), None).await.unwrap());
        assert_eq!(norm(&got["points"]), norm(&wanted), "{query}");
    }
    let page = reader
        .rows(RUN, 0, &rows_query("columns=layers,moe_stats,lr&to_step=1"), None)
        .await
        .unwrap();
    assert_eq!(
        page,
        r#"{"rows":[{"run_id":"an-run","rank":0,"attempt":1,"step":0,"layers":{"z.block":{"mean":0.5,"std":1.0},"a.block":{"mean":-1.0,"std":2.0}},"moe_stats":{"router.0":{"routed_tokens":10,"entropy":0.25}},"lr":[0.001,9.0]}],"stored_through":{"attempt":1,"step":2},"held":null}"#
    );
}
