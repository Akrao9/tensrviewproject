//! `GET .../router`, one router's tokens per expert over steps (`read::router_counts`): its body's shape, its bounds,
//! the downsampling rule that keeps a starved or a dominant expert's step in a wide column, the resolved view of two
//! attempts, and its refusals (parameters, run and rank, method, Host and Origin). Then the series kinds read from the
//! JSON-text columns: `attention` (`probe_json`), `memory` and `gpu` (`system_json`) and `token_entropy`
//! (`extra_json`).

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use arrow::array::{
    Array, ArrayRef, Int32Array, Int64Array, Int64Builder, ListBuilder, MapBuilder, StringArray, StringBuilder,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use object_store::local::LocalFileSystem;
use object_store::ObjectStore;
use serde_json::Value;
use tensorquill_server::http::{self, Api, HttpConfig};
use tensorquill_server::storage::Storage;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const RUN: &str = "router-run";

/// One step's row: its step, each router's counts (none for a null list), and the JSON-text columns.
#[derive(Default, Clone)]
struct Row {
    step: i64,
    counts: Vec<(&'static str, Option<Vec<i64>>)>,
    probe: Option<String>,
    system: Option<String>,
    extra: Option<String>,
}

fn batch(rows: &[Row]) -> RecordBatch {
    let mut counts = MapBuilder::new(None, StringBuilder::new(), ListBuilder::new(Int64Builder::new()));
    for row in rows {
        for (router, list) in &row.counts {
            counts.keys().append_value(router);
            match list {
                Some(list) => {
                    for count in list {
                        counts.values().values().append_value(*count);
                    }
                    counts.values().append(true);
                }
                None => counts.values().append(false),
            }
        }
        counts.append(true).unwrap();
    }
    let counts: ArrayRef = Arc::new(counts.finish());
    let text = |pick: fn(&Row) -> Option<String>| -> ArrayRef {
        Arc::new(StringArray::from(rows.iter().map(pick).collect::<Vec<_>>()))
    };
    let n = rows.len();
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("moe_counts", counts.data_type().clone(), true),
        Field::new("probe_json", DataType::Utf8, true),
        Field::new("system_json", DataType::Utf8, true),
        Field::new("extra_json", DataType::Utf8, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![1; n])),
            Arc::new(Int64Array::from(rows.iter().map(|row| row.step).collect::<Vec<_>>())),
            counts,
            text(|row| row.probe.clone()),
            text(|row| row.system.clone()),
            text(|row| row.extra.clone()),
        ],
    )
    .unwrap()
}

struct Store {
    _dir: tempfile::TempDir,
    store: Arc<dyn ObjectStore>,
}

fn store() -> Store {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("store.json"), br#"{"store_id": "0123"}"#).unwrap();
    let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    Store { _dir: dir, store }
}

/// Writes `rows` as parts of `attempt` of at most `each` rows.
async fn write(store: &Store, attempt: i64, rows: &[Row], each: usize) {
    let storage = Storage::new(store.store.clone(), "".into());
    for chunk in rows.chunks(each) {
        let (first, last) = (chunk[0].step, chunk[chunk.len() - 1].step);
        storage
            .write_part(RUN, 0, attempt, &[batch(chunk)], first, last)
            .await
            .unwrap();
    }
}

fn listen(store: &Store) -> SocketAddr {
    let config = HttpConfig {
        store_id: Some("0123".into()),
        ..HttpConfig::default()
    };
    let listener = http::bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let address = listener.local_addr().unwrap();
    std::mem::forget(http::start(listener, Arc::new(Api::new(config, store.store.clone(), "".into()))).unwrap());
    address
}

/// Sends `request` whole and reads the answer to its end: its status, head and body.
async fn send(address: SocketAddr, request: &str) -> (u16, String, String) {
    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut answer = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(20), stream.read_to_end(&mut answer)).await;
    let answer = String::from_utf8_lossy(&answer).to_string();
    let (head, body) = answer.split_once("\r\n\r\n").unwrap_or((&answer, ""));
    let status = head.split(' ').nth(1).and_then(|code| code.parse().ok()).unwrap_or(0);
    (status, head.to_string(), body.to_string())
}

async fn get(address: SocketAddr, path: &str) -> (u16, Value) {
    let (status, _, body) = send(
        address,
        &format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"),
    )
    .await;
    (status, serde_json::from_str(&body).unwrap_or(Value::String(body)))
}

fn even(experts: usize, each: i64) -> Vec<i64> {
    vec![each; experts]
}

fn steps(range: std::ops::Range<i64>, counts: impl Fn(i64) -> Vec<(&'static str, Option<Vec<i64>>)>) -> Vec<Row> {
    range
        .map(|step| Row {
            step,
            counts: counts(step),
            ..Row::default()
        })
        .collect()
}

fn path(query: &str) -> String {
    format!("/v1/runs/{RUN}/ranks/0/router?{query}")
}

#[tokio::test(flavor = "multi_thread")]
async fn the_router_route_gives_each_expert_s_tokens_by_column() {
    let store = store();
    let rows = steps(0..1200, |step| {
        vec![
            ("blk.0.router", Some(vec![step, 1, 2, 3, 4, 5, 6, 7])),
            ("blk.1.router", Some(even(8, 9))),
        ]
    });
    write(&store, 1, &rows, 400).await;
    let address = listen(&store);
    let (status, body) = get(address, &path("name=blk.0.router")).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["router"], "blk.0.router");
    assert_eq!(body["experts"], 8);
    assert_eq!(
        (body["from_step"].clone(), body["to_step"].clone()),
        (0.into(), 1200.into())
    );
    assert_eq!(body["width"], 3);
    assert_eq!(body["downsampled"], true);
    assert_eq!(body["of"], 1200);
    assert_eq!(body["left_out"], 0);
    assert_eq!(body["stored_through"], serde_json::json!({"attempt": 1, "step": 1199}));
    let columns = body["columns"].as_array().unwrap();
    assert_eq!(columns.len(), 400);
    let second = &columns[1];
    assert_eq!(
        (second["first"].clone(), second["last"].clone(), second["steps"].clone()),
        (3.into(), 5.into(), 3.into())
    );
    assert_eq!(second["tokens"], serde_json::json!([12, 3, 6, 9, 12, 15, 18, 21]));
    assert_eq!(second["no_tokens"], 0);
    // Step 3's share of expert 1 is 3 / 31, step 5's 5 / 33: the lowest and the highest of the column, to six
    // significant digits.
    assert_eq!(second["low"][0].as_f64().unwrap(), 0.0967742);
    assert_eq!(second["high"][0].as_f64().unwrap(), 0.151515);
    // Every step a column of its own: no downsampling, the lowest share is the highest.
    let (_, whole) = get(
        address,
        &path("name=blk.0.router&points=2000&from_step=100&to_step=110"),
    )
    .await;
    assert_eq!(
        (whole["width"].clone(), whole["downsampled"].clone()),
        (1.into(), false.into())
    );
    let columns = whole["columns"].as_array().unwrap();
    assert_eq!(columns.len(), 10);
    assert_eq!(columns[0]["first"], 100);
    assert_eq!(columns[0]["low"], columns[0]["high"]);
    // A router the store holds no counts of is no matrix, not an empty one.
    let (status, none) = get(address, &path("name=no.such.router")).await;
    assert_eq!(status, 200);
    assert_eq!((none["experts"].clone(), none["of"].clone()), (Value::Null, 0.into()));
    assert_eq!(none["columns"], serde_json::json!([]));
}

/// The rule: a column keeps each expert's lowest and highest share of one step, so one step on which expert 3 took
/// no token and one on which expert 1 took 90% are seen in columns of 500 steps whose mean share is near even.
#[tokio::test(flavor = "multi_thread")]
async fn a_starved_step_and_a_dominant_step_are_kept_in_a_column_of_500() {
    let store = store();
    let rows = steps(0..10_000, |step| {
        let mut counts = even(8, 100);
        if step == 5_000 {
            counts[2] = 0;
        }
        if step == 7_777 {
            counts = vec![630, 10, 10, 10, 10, 10, 10, 10];
        }
        vec![("r", Some(counts))]
    });
    write(&store, 1, &rows, 1000).await;
    let address = listen(&store);
    let (status, body) = get(address, &path("name=r&points=20")).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["width"], 500);
    let columns = body["columns"].as_array().unwrap();
    assert_eq!(columns.len(), 20);
    for (at, column) in columns.iter().enumerate() {
        let low = column["low"][2].as_f64().unwrap();
        let high = column["high"][0].as_f64().unwrap();
        assert_eq!(low == 0.0, at == 10, "column {at}: {column}");
        assert_eq!(high > 0.8, at == 15, "column {at}: {column}");
    }
    let tokens = |column: &Value, expert: usize| {
        let all: Vec<f64> = column["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t.as_f64().unwrap())
            .collect();
        all[expert] / all.iter().sum::<f64>()
    };
    assert!(tokens(&columns[10], 2) > 0.12);
    assert!(tokens(&columns[15], 0) < 0.14);
}

/// The columns stay within `points` and the cells: 64 experts over 2,000 steps take 512 columns of 4 steps at the
/// most; `points` out of 5 to 2,000 is refused.
#[tokio::test(flavor = "multi_thread")]
async fn the_matrix_is_bounded_by_points_and_cells() {
    let store = store();
    write(&store, 1, &steps(0..2000, |_| vec![("r", Some(even(64, 1)))]), 1000).await;
    let address = listen(&store);
    let (status, body) = get(address, &path("name=r&points=2000")).await;
    assert_eq!(status, 200);
    let columns = body["columns"].as_array().unwrap().len();
    assert_eq!((columns, body["width"].clone()), (500, 4.into()));
    assert!(columns * 64 <= tensorquill_server::read::ROUTER_CELLS);
    for points in ["4", "2001", "x"] {
        let (status, body) = get(address, &path(&format!("name=r&points={points}"))).await;
        assert_eq!(
            (status, body["error"]["code"].clone()),
            (400, "bad_parameter".into()),
            "{points}"
        );
    }
}

/// The resolved view: steps a later attempt wrote again are read from it, as a series reads them.
#[tokio::test(flavor = "multi_thread")]
async fn steps_written_again_by_a_later_attempt_are_read_from_it() {
    let store = store();
    write(&store, 1, &steps(0..100, |_| vec![("r", Some(even(4, 5)))]), 100).await;
    let later: Vec<Row> = steps(50..150, |_| vec![("r", Some(vec![20, 0, 0, 0]))]);
    let storage = Storage::new(store.store.clone(), "".into());
    let mut batch = batch(&later);
    let attempt: ArrayRef = Arc::new(Int64Array::from(vec![2; later.len()]));
    let mut columns: Vec<ArrayRef> = batch.columns().to_vec();
    columns[2] = attempt;
    batch = RecordBatch::try_new(batch.schema(), columns).unwrap();
    storage.write_part(RUN, 0, 2, &[batch], 50, 149).await.unwrap();
    let address = listen(&store);
    let (status, body) = get(address, &path("name=r&points=2000")).await;
    assert_eq!(status, 200, "{body}");
    let columns = body["columns"].as_array().unwrap();
    assert_eq!(columns.len(), 150);
    assert_eq!(columns[49]["tokens"], serde_json::json!([5, 5, 5, 5]));
    assert_eq!(columns[50]["tokens"], serde_json::json!([20, 0, 0, 0]));
    assert_eq!(body["of"], 150);
}

/// The number of experts is the first counts in step order, whichever part's read ends first: a part of 5 experts
/// after one of 4 is left out, read after a much larger earlier part.
#[tokio::test(flavor = "multi_thread")]
async fn the_number_of_experts_is_that_of_the_first_step() {
    let store = store();
    write(&store, 1, &steps(0..2000, |_| vec![("r", Some(even(4, 1)))]), 2000).await;
    write(&store, 1, &steps(2000..2010, |_| vec![("r", Some(even(5, 1)))]), 10).await;
    let address = listen(&store);
    for _ in 0..5 {
        let (status, body) = get(address, &path("name=r")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            (body["experts"].clone(), body["left_out"].clone()),
            (4.into(), 10.into())
        );
        assert_eq!(body["first_left_out"], 2000);
    }
}

/// A null list, a negative count or another number of experts is not drawn: counted in `left_out` with its first
/// step.
#[tokio::test(flavor = "multi_thread")]
async fn counts_that_cannot_be_drawn_are_counted_not_drawn() {
    let store = store();
    let rows = steps(0..10, |step| match step {
        3 => vec![("r", None)],
        4 => vec![("r", Some(vec![1, -1, 1, 1]))],
        5 => vec![("r", Some(even(5, 1)))],
        _ => vec![("r", Some(even(4, 1)))],
    });
    write(&store, 1, &rows, 10).await;
    let address = listen(&store);
    let (_, body) = get(address, &path("name=r")).await;
    assert_eq!((body["of"].clone(), body["left_out"].clone()), (7.into(), 3.into()));
    assert_eq!(body["first_left_out"], 3);
    assert!(body["columns"][3].is_null() && body["columns"][5].is_null());
}

#[tokio::test(flavor = "multi_thread")]
async fn the_router_route_is_refused_as_its_neighbours_are() {
    let store = store();
    write(&store, 1, &steps(0..10, |_| vec![("r", Some(even(4, 1)))]), 10).await;
    let address = listen(&store);
    for (query, status, code) in [
        ("", 400, "bad_parameter"),
        ("name=", 400, "bad_parameter"),
        ("name=r&attempts=all", 400, "bad_parameter"),
        ("name=r&kind=moe", 400, "bad_parameter"),
        ("name=r&name=r", 400, "bad_parameter"),
        ("name=r&from_step=9&to_step=2", 400, "bad_parameter"),
        ("name=r&to_step=-9223372036854775808", 200, "none"),
    ] {
        let (got, body) = get(address, &path(query)).await;
        if status == 200 {
            // The lowest step there is: no step below it, and no overflow on the way.
            assert_eq!((got, body["of"].clone()), (200, 0.into()), "{query}: {body}");
            continue;
        }
        assert_eq!(
            (got, body["error"]["code"].clone()),
            (status, code.into()),
            "{query}: {body}"
        );
    }
    for (path, code) in [
        ("/v1/runs/no-run/ranks/0/router?name=r".to_string(), "run_not_found"),
        (format!("/v1/runs/{RUN}/ranks/7/router?name=r"), "rank_not_found"),
    ] {
        let (status, body) = get(address, &path).await;
        assert_eq!((status, body["error"]["code"].clone()), (404, code.into()), "{path}");
    }
    let wanted = path("name=r");
    for (request, status, code) in [
        (
            format!("GET {wanted} HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n"),
            403,
            "host_not_allowed",
        ),
        (
            format!(
                "GET {wanted} HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://evil.example\r\nConnection: close\r\n\r\n"
            ),
            403,
            "origin_not_allowed",
        ),
        (
            format!("POST {wanted} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"),
            405,
            "method_not_allowed",
        ),
    ] {
        let (got, _, body) = send(address, &request).await;
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!((got, body["error"]["code"].clone()), (status, code.into()), "{request}");
    }
    let (status, head, body) = send(
        address,
        &format!("HEAD {wanted} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"),
    )
    .await;
    assert_eq!(status, 200, "{head}");
    assert!(body.is_empty(), "{body}");
}

/// The series read from JSON-text columns: an attention statistic of a probe step (the mean of the heads' finite
/// shares, the largest finite logit; "nan", "inf" and "-inf" are left out), a CUDA memory and an NVML number of a flush's last row, and a router's mean
/// token entropy, which travels in `extra_json`.
#[tokio::test(flavor = "multi_thread")]
async fn attention_memory_gpu_and_token_entropy_are_series() {
    let store = store();
    let rows: Vec<Row> = (0..6)
        .map(|step| Row {
            step,
            counts: vec![],
            probe: (step % 2 == 0).then(|| {
                format!(
                    r#"{{"attention":{{"blk.0.attn":{{"entropy_share":[0.5,{},"nan","inf"],"max_logit":[1.5,{}.0,"-inf","inf"]}}}}}}"#,
                    0.1 * step as f64,
                    step
                )
            }),
            system: (step == 2 || step == 5).then(|| {
                format!(r#"{{"cuda":{{"allocated":{},"reserved":9}},"nvml":{{"sm_clock_mhz":1410,"throttle":["hw_slowdown"]}}}}"#, step * 1000)
            }),
            extra: Some(if step == 4 {
                r#"{"token_entropy":{"r":{"mean":null,"tokens":0,"called":false}}}"#.to_string()
            } else {
                format!(r#"{{"token_entropy":{{"r":{{"mean":{},"tokens":64}}}}}}"#, 1.0 + step as f64)
            }),
        })
        .collect();
    write(&store, 1, &rows, 6).await;
    let address = listen(&store);
    let series = |query: &'static str| async move {
        let (status, body) = get(address, &format!("/v1/runs/{RUN}/ranks/0/series?{query}")).await;
        assert_eq!(status, 200, "{query}: {body}");
        body["points"].clone()
    };
    assert_eq!(
        series("kind=attention&name=blk.0.attn.entropy_share").await,
        serde_json::json!([[0, 0.25], [2, 0.35], [4, 0.45]])
    );
    assert_eq!(
        series("kind=attention&name=blk.0.attn.max_logit").await,
        serde_json::json!([[0, 1.5], [2, 2.0], [4, 4.0]])
    );
    assert_eq!(
        series("kind=memory&name=allocated").await,
        serde_json::json!([[2, 2000.0], [5, 5000.0]])
    );
    assert_eq!(
        series("kind=gpu&name=sm_clock_mhz").await,
        serde_json::json!([[2, 1410.0], [5, 1410.0]])
    );
    assert_eq!(series("kind=gpu&name=throttle").await, serde_json::json!([]));
    assert_eq!(
        series("kind=token_entropy&name=r").await,
        serde_json::json!([[0, 1.0], [1, 2.0], [2, 3.0], [3, 4.0], [5, 6.0]])
    );
    for query in [
        "kind=attention&name=blk.0.attn.map",
        "kind=attention&name=blk",
        "kind=memory",
        "kind=token_entropy",
    ] {
        let (status, body) = get(address, &format!("/v1/runs/{RUN}/ranks/0/series?{query}")).await;
        assert_eq!(
            (status, body["error"]["code"].clone()),
            (400, "bad_parameter".into()),
            "{query}"
        );
    }
}
