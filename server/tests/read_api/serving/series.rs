//! Series: logged scalars, series read whole, out of step order, over two attempts or many small objects,
//! and the budget they are sorted within.

use super::*;

// --- Lane AN-2, round two: the findings of the review of round one, each a test written before its fix.

/// Item 8: a logged scalar is what Python's `evidence.scalar_series` gives on the same rows. The rows are
/// those `flight.record_to_row` made on Nov 28, 2026 of four records whose `scalars` were `{"loss": 2.0}`,
/// `{"loss": 1.5, "big": 2**53 + 1}`, `{"loss": 1.0, "flag": True}` and `{"flag": True}`: the column holds
/// `big` rounded, and `extra_json` holds it exactly and `flag`. `scalar_series` of that store gave
/// `{"loss": [[0, 2.0], [1, 1.5], [2, 1.0]], "big": [[1, 9007199254740993]], "flag": [[2, true], [3, true]]}`.
#[tokio::test(flavor = "multi_thread")]
async fn a_scalar_in_extra_json_is_read_as_python_reads_it() {
    use arrow::datatypes::{DataType, Field, Schema};
    let store = bare_store();
    let map = DataType::Map(
        Arc::new(Field::new(
            "entries",
            DataType::Struct(
                vec![
                    Field::new("key", DataType::Utf8, false),
                    Field::new("value", DataType::Float64, true),
                ]
                .into(),
            ),
            false,
        )),
        false,
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("scalars", map, true),
        Field::new("extra_json", DataType::Utf8, true),
    ]));
    let rows = concat!(
        r#"{"run_id": "an-run", "rank": 0, "attempt": 1, "step": 0, "scalars": {"loss": 2.0}, "extra_json": null}"#,
        "\n",
        r#"{"run_id": "an-run", "rank": 0, "attempt": 1, "step": 1, "scalars": {"loss": 1.5, "big": 9007199254740992.0}, "extra_json": "{\"scalars\":{\"big\":9007199254740993}}"}"#,
        "\n",
        r#"{"run_id": "an-run", "rank": 0, "attempt": 1, "step": 2, "scalars": {"loss": 1.0}, "extra_json": "{\"scalars\":{\"flag\":true}}"}"#,
        "\n",
        r#"{"run_id": "an-run", "rank": 0, "attempt": 1, "step": 3, "scalars": {}, "extra_json": "{\"scalars\":{\"flag\":true}}"}"#,
        "\n",
    );
    let batch = arrow::json::ReaderBuilder::new(schema)
        .build(std::io::Cursor::new(rows))
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let storage = tensorquill_server::storage::Storage::new(store.store.clone(), "".into());
    storage.write_part(RUN, 0, 1, &[batch], 0, 3).await.unwrap();
    let address = listen(&store).await;
    for (name, wanted) in [
        ("loss", "[[0,2.0],[1,1.5],[2,1.0]]"),
        ("big", "[[1,9007199254740993]]"),
        ("flag", "[[2,true],[3,true]]"),
    ] {
        let (status, body) = get_closed(
            address,
            &format!("/v1/runs/an-run/ranks/0/series?kind=scalar&name={name}"),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        let points = body
            .split_once("\"points\":")
            .unwrap()
            .1
            .split_once(",\"downsampled\"")
            .unwrap()
            .0;
        assert_eq!(points, wanted, "{name}");
    }
}

// --- Lane AN-2, round four: the second review of the read API. Each test was run failing on the round-three tree
// (`554c310`) before its fix, but where the report says otherwise.

/// Item 11, as round five has it: a series is read whole, with no cap on the points it holds; `of` is
/// every point and the body says nothing of a cut.
#[tokio::test(flavor = "multi_thread")]
async fn a_series_is_read_whole_with_no_cap_on_its_points() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    for first in [0i64, 100, 200] {
        let steps: Vec<i64> = (first..first + 100).collect();
        storage
            .write_part(RUN, 0, 1, &[wide_batch(&steps)], first, first + 99)
            .await
            .unwrap();
    }
    let address = listen_on(quick(), store.store.clone());
    for (points, kept) in [(10_000usize, 300usize), (20, 0)] {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(
                format!("GET /v1/runs/an-run/ranks/0/series?kind=grad_norm&points={points} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                    .as_bytes(),
            )
            .await
            .unwrap();
        let (status, body) = answer(&mut stream, Duration::from_secs(10)).await.unwrap();
        assert_eq!(status, 200, "{body}");
        let series: Value = serde_json::from_str(&body).unwrap();
        assert!(
            series.get("truncated").is_none() && series.get("points_held").is_none(),
            "{body}"
        );
        assert_eq!(series["of"], 300);
        let steps: Vec<i64> = series["points"]
            .as_array()
            .unwrap()
            .iter()
            .map(|point| point[0].as_i64().unwrap())
            .collect();
        if kept > 0 {
            assert_eq!(steps, (0..300).collect::<Vec<i64>>());
        } else {
            assert_eq!((steps.first(), steps.last()), (Some(&0), Some(&299)), "{body}");
            assert!(steps.len() <= 20);
        }
    }
}

// --- Lane AN-2, round five: the third review of the read API. Each test was run failing on the round-four join
// (`b7947bb`) before its fix, but where the report says otherwise.

/// One run's single part of `n` rows, `step` and `grad_norm` and a `scalars` map with `loss`.
fn long_batch(n: i64) -> RecordBatch {
    use arrow::array::{Float64Builder, MapBuilder, StringBuilder};
    let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    for step in 0..n {
        scalars.keys().append_value("loss");
        scalars.values().append_value(step as f64);
        scalars.append(true).unwrap();
    }
    let scalars = scalars.finish();
    let n = n as usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("scalars", scalars.data_type().clone(), true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![1; n])),
            Arc::new(Int64Array::from((0..n as i64).collect::<Vec<_>>())),
            Arc::new(Float64Array::from(
                (0..n as i64).map(|step| step as f64).collect::<Vec<_>>(),
            )),
            Arc::new(scalars),
        ],
    )
    .unwrap()
}

/// Item 4: a series of 1,200,000 points is read whole: `of` is every point in range, the last point is
/// kept, and nothing says it was cut; a logged scalar's scalar-only points beyond the training rows are
/// in it, the last point among them.
#[tokio::test(flavor = "multi_thread")]
async fn a_long_series_is_read_whole_and_its_scalar_only_points_are_in_it() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    const N: i64 = 1_200_000;
    storage.write_part(RUN, 0, 1, &[long_batch(N)], 0, N - 1).await.unwrap();
    // A scalar-only object: steps 5 and 1,300,000.
    {
        use arrow::array::{Float64Builder, MapBuilder, StringBuilder};
        let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
        for value in [-1.0, -2.0] {
            scalars.keys().append_value("loss");
            scalars.values().append_value(value);
            scalars.append(true).unwrap();
        }
        let scalars = scalars.finish();
        let schema = Arc::new(Schema::new(vec![
            Field::new("run_id", DataType::Utf8, false),
            Field::new("rank", DataType::Int32, false),
            Field::new("attempt", DataType::Int64, false),
            Field::new("step", DataType::Int64, false),
            Field::new("scalars", scalars.data_type().clone(), true),
            Field::new("seq", DataType::Int64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![RUN; 2])),
                Arc::new(Int32Array::from(vec![0; 2])),
                Arc::new(Int64Array::from(vec![1; 2])),
                Arc::new(Int64Array::from(vec![5, 1_300_000])),
                Arc::new(scalars),
                Arc::new(Int64Array::from(vec![0, 1])),
            ],
        )
        .unwrap();
        storage.write_scalars(RUN, 0, 1, &[batch], 0, 1).await.unwrap();
    }
    let address = listen_on(
        HttpConfig {
            idle_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    let get = |path: String| async move {
        let mut stream = TcpStream::connect(address).await.unwrap();
        stream
            .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let (status, body) = answer(&mut stream, Duration::from_secs(120)).await.unwrap();
        assert_eq!(status, 200, "{body}");
        serde_json::from_str::<Value>(&body).unwrap()
    };
    let series = get("/v1/runs/an-run/ranks/0/series?kind=grad_norm&points=20".into()).await;
    assert_eq!(series["of"], N, "{series}");
    assert!(series.get("truncated").is_none(), "{series}");
    let points = series["points"].as_array().unwrap();
    assert!(points.len() <= 20);
    assert_eq!(points.last().unwrap()[0], N - 1);
    assert_eq!(points.first().unwrap()[0], 0);
    let scalar = get("/v1/runs/an-run/ranks/0/series?kind=scalar&name=loss&points=20".into()).await;
    assert_eq!(scalar["of"], N + 1, "{scalar}");
    let points = scalar["points"].as_array().unwrap();
    assert_eq!(points.last().unwrap(), &serde_json::json!([1_300_000, -2.0]));
    // The lowest value of the first bucket is the scalar-only point at step 5, which stands over the
    // training value there.
    assert!(points.contains(&serde_json::json!([5, -1.0])), "{scalar}");
}

/// A part of `grad_norm` only: `values[i]` at `steps[i]`, of `attempt`.
fn steps_batch(attempt: i64, steps: &[i64], values: &[f64]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("grad_norm", DataType::Float64, true),
    ]));
    let n = steps.len();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![attempt; n])),
            Arc::new(Int64Array::from(steps.to_vec())),
            Arc::new(Float64Array::from(values.to_vec())),
        ],
    )
    .unwrap()
}

/// GET `path` on a connection of its own: the body as JSON, which must be a 200.
async fn json_of(address: SocketAddr, path: &str) -> Value {
    let mut stream = TcpStream::connect(address).await.unwrap();
    stream
        .write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let (status, body) = answer(&mut stream, Duration::from_secs(20)).await.unwrap();
    assert_eq!(status, 200, "{path}: {body}");
    serde_json::from_str(&body).unwrap()
}

fn steps_of(series: &Value) -> Vec<i64> {
    series["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|point| point[0].as_i64().unwrap())
        .collect()
}

/// Item 4: a part whose rows are out of step order, or two parts of one attempt that hold a step twice,
/// are read with every point held (the streaming pass notices the order is broken), and `of` counts the
/// points the body was downsampled from.
#[tokio::test(flavor = "multi_thread")]
async fn a_series_out_of_order_or_with_a_step_twice_is_read_held_and_its_of_is_its_points() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    let shuffled = [5i64, 6, 7, 8, 9, 0, 1, 2, 3, 4];
    let values: Vec<f64> = shuffled.iter().map(|step| *step as f64).collect();
    storage
        .write_part(RUN, 0, 1, &[steps_batch(1, &shuffled, &values)], 0, 9)
        .await
        .unwrap();
    let address = listen_on(quick(), store.store.clone());
    let whole = json_of(address, "/v1/runs/an-run/ranks/0/series?kind=grad_norm&points=100").await;
    assert_eq!(
        (whole["of"].clone(), steps_of(&whole)),
        (serde_json::json!(10), (0..10).collect::<Vec<_>>()),
        "{whole}"
    );
    let few = json_of(address, "/v1/runs/an-run/ranks/0/series?kind=grad_norm&points=5").await;
    assert_eq!(
        (few["of"].clone(), few["buckets"].clone(), steps_of(&few)),
        (serde_json::json!(10), serde_json::json!(1), vec![0, 9]),
        "{few}"
    );
    // A step twice: two parts of one attempt, part-10-14 and part-14-18.
    storage
        .write_part(RUN, 1, 1, &[steps_batch(1, &[10, 11, 12, 13, 14], &[1.0; 5])], 10, 14)
        .await
        .unwrap();
    storage
        .write_part(RUN, 1, 1, &[steps_batch(1, &[14, 15, 16, 17, 18], &[2.0; 5])], 14, 18)
        .await
        .unwrap();
    let twice = json_of(address, "/v1/runs/an-run/ranks/1/series?kind=grad_norm&points=100").await;
    assert_eq!(twice["of"], 10, "{twice}");
    assert_eq!(steps_of(&twice), [10, 11, 12, 13, 14, 14, 15, 16, 17, 18], "{twice}");
}

/// Item 4: with two attempts, a series reads the resolved points (the first attempt cut where the second
/// begins) and with `attempts=all` every attempt's, in the attempts' order; `of` is each one's count,
/// downsampled or not.
#[tokio::test(flavor = "multi_thread")]
async fn a_series_of_two_attempts_streams_the_resolved_points_and_every_attempts() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    let first: Vec<i64> = (0..10).collect();
    let second: Vec<i64> = (5..15).collect();
    storage
        .write_part(
            RUN,
            0,
            1,
            &[steps_batch(
                1,
                &first,
                &first.iter().map(|s| *s as f64).collect::<Vec<_>>(),
            )],
            0,
            9,
        )
        .await
        .unwrap();
    storage
        .write_part(
            RUN,
            0,
            2,
            &[steps_batch(
                2,
                &second,
                &second.iter().map(|s| 100.0 + *s as f64).collect::<Vec<_>>(),
            )],
            5,
            14,
        )
        .await
        .unwrap();
    let address = listen_on(quick(), store.store.clone());
    let resolved = json_of(address, "/v1/runs/an-run/ranks/0/series?kind=grad_norm&points=100").await;
    assert_eq!(resolved["of"], 15, "{resolved}");
    assert_eq!(steps_of(&resolved), (0..15).collect::<Vec<_>>());
    assert_eq!(resolved["points"][5], serde_json::json!([5, 105.0]));
    let all = json_of(
        address,
        "/v1/runs/an-run/ranks/0/series?kind=grad_norm&points=100&attempts=all",
    )
    .await;
    assert_eq!(all["of"], 20, "{all}");
    let points = all["points"].as_array().unwrap();
    assert_eq!(
        (points[0].clone(), points[9].clone(), points[10].clone()),
        (
            serde_json::json!([1, 0, 0.0]),
            serde_json::json!([1, 9, 9.0]),
            serde_json::json!([2, 5, 105.0])
        )
    );
    let few = json_of(
        address,
        "/v1/runs/an-run/ranks/0/series?kind=grad_norm&points=8&attempts=all",
    )
    .await;
    assert_eq!(
        (few["of"].clone(), few["buckets"].clone()),
        (serde_json::json!(20), serde_json::json!(2)),
        "{few}"
    );
    let kept: Vec<Value> = few["points"].as_array().unwrap().clone();
    assert_eq!(kept.first().unwrap(), &serde_json::json!([1, 0, 0.0]));
    assert_eq!(kept.last().unwrap(), &serde_json::json!([2, 14, 114.0]));
}

// --- Lane AN-2, round six: the fourth review of the read API. Each test was run failing on the round-five join
// (`a54b24b`) before its fix, but where the report says otherwise.

/// `n` scalar-only points of `loss` in one scalars object, steps 0 to n - 1.
async fn scalar_only(store: &Store, n: usize) {
    use arrow::array::{Float64Builder, MapBuilder, StringBuilder};
    let storage = Storage::new(store.store.clone(), "".into());
    let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    for at in 0..n {
        scalars.keys().append_value("loss");
        scalars.values().append_value((at % 1009) as f64);
        scalars.append(true).unwrap();
    }
    let scalars = scalars.finish();
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("scalars", scalars.data_type().clone(), true),
        Field::new("seq", DataType::Int64, true),
    ]));
    let steps: Vec<i64> = (0..n as i64).collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![1; n])),
            Arc::new(Int64Array::from(steps.clone())),
            Arc::new(scalars),
            Arc::new(Int64Array::from(steps)),
        ],
    )
    .unwrap();
    storage
        .write_scalars(RUN, 0, 1, &[batch], 0, n as i64 - 1)
        .await
        .unwrap();
    storage.write_part(RUN, 0, 1, &[wide_batch(&[0])], 0, 0).await.unwrap();
}

/// Item 3: with two clients looping on a series of 1,000,000 scalar-only points, `/healthz` answers
/// within the bound every time over 12 s (its merge runs on the blocking pool, not on a worker).
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_long_scalar_series_leaves_health_answering() {
    let store = store();
    scalar_only(&store, 1_000_000).await;
    let state = tempfile::tempdir().unwrap();
    let (mut child, address) = spawn_binary_with_tmpdir(store.dir.path(), state.path());
    let path = "/v1/runs/an-run/ranks/0/series?kind=scalar&name=loss&points=1000";
    let first = get(address, path, Duration::from_secs(120)).await;
    assert_eq!(first.as_ref().map(|(s, _)| *s), Some(200), "{first:?}");
    let loops: Vec<_> = (0..2)
        .map(|_| {
            tokio::spawn(async move {
                let began = Instant::now();
                while began.elapsed() < Duration::from_secs(13) {
                    let _ = get(address, path, Duration::from_secs(120)).await;
                }
            })
        })
        .collect();
    let (worst, polls) = health_while(address, Duration::from_secs(12)).await;
    for client in loops {
        client.abort();
    }
    let _ = child.kill();
    let _ = child.wait();
    eprintln!("HEALTH worst {worst:?} of {polls}");
    assert!(worst < HEALTH_BOUND, "the worst /healthz of {polls} took {worst:?}");
}

/// A store that counts the GETs of each object.
#[derive(Debug)]
pub(super) struct Counting {
    pub(super) inner: Arc<dyn ObjectStore>,
    pub(super) gets: Arc<std::sync::Mutex<std::collections::HashMap<String, usize>>>,
}

impl std::fmt::Display for Counting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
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
        *self.gets.lock().unwrap().entry(location.to_string()).or_default() += 1;
        self.inner.get_opts(location, options)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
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
        self.inner.copy_opts(from, to, options)
    }
}

/// Item 11: a series over small parts fetches each part once (what the count pass fetched is kept).
#[tokio::test(flavor = "multi_thread")]
async fn a_series_over_small_parts_fetches_each_part_once() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    for step in 0..300i64 {
        storage
            .write_part(RUN, 0, 1, &[wide_batch(&[step])], step, step)
            .await
            .unwrap();
    }
    let gets = Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
    let counting: Arc<dyn ObjectStore> = Arc::new(Counting {
        inner: store.store.clone(),
        gets: Arc::clone(&gets),
    });
    let address = listen_on(quick(), counting);
    let (status, body) = get(
        address,
        "/v1/runs/an-run/ranks/0/series?kind=grad_norm&points=20",
        Duration::from_secs(60),
    )
    .await
    .unwrap();
    assert_eq!(status, 200, "{body}");
    let series: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(series["of"], 300);
    let gets = gets.lock().unwrap();
    let twice: Vec<_> = gets
        .iter()
        .filter(|(key, n)| key.contains("part-") && **n > 1)
        .collect();
    assert!(
        twice.is_empty(),
        "{} parts fetched more than once, as {:?}",
        twice.len(),
        twice.first()
    );
}

/// Item 3: a scalar series over a thousand small scalars objects (the writer's one a flush) and one whose
/// steps go back gives the merged points in step order, the later `seq` standing at a step.
#[tokio::test(flavor = "multi_thread")]
async fn a_scalar_series_over_many_small_objects_and_one_out_of_order_is_merged_in_step_order() {
    use arrow::array::{Float64Builder, MapBuilder, StringBuilder};
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage.write_part(RUN, 0, 1, &[wide_batch(&[0])], 0, 0).await.unwrap();
    let object = |steps: &[i64], seqs: &[i64], values: &[f64]| {
        let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
        for value in values {
            scalars.keys().append_value("loss");
            scalars.values().append_value(*value);
            scalars.append(true).unwrap();
        }
        let scalars = scalars.finish();
        let n = steps.len();
        let schema = Arc::new(Schema::new(vec![
            Field::new("run_id", DataType::Utf8, false),
            Field::new("rank", DataType::Int32, false),
            Field::new("attempt", DataType::Int64, false),
            Field::new("step", DataType::Int64, false),
            Field::new("scalars", scalars.data_type().clone(), true),
            Field::new("seq", DataType::Int64, true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![RUN; n])),
                Arc::new(Int32Array::from(vec![0; n])),
                Arc::new(Int64Array::from(vec![1; n])),
                Arc::new(Int64Array::from(steps.to_vec())),
                Arc::new(scalars),
                Arc::new(Int64Array::from(seqs.to_vec())),
            ],
        )
        .unwrap()
    };
    for at in 0..1000i64 {
        storage
            .write_scalars(RUN, 0, 1, &[object(&[10 + at], &[at], &[at as f64])], at, at)
            .await
            .unwrap();
    }
    // Steps that go back, and a later seq at a step another object has (step 500 stands at -1).
    storage
        .write_scalars(
            RUN,
            0,
            1,
            &[object(&[2000, 1500, 510], &[5000, 5001, 5002], &[1.0, 2.0, -1.0])],
            5000,
            5002,
        )
        .await
        .unwrap();
    let address = listen_on(quick(), store.store.clone());
    let (status, body) = get(
        address,
        "/v1/runs/an-run/ranks/0/series?kind=scalar&name=loss&points=10000",
        Duration::from_secs(60),
    )
    .await
    .unwrap();
    assert_eq!(status, 200, "{body}");
    let series: Value = serde_json::from_str(&body).unwrap();
    let points = series["points"].as_array().unwrap();
    assert_eq!(series["of"], 1002, "{}", &series.to_string()[..300]);
    let steps: Vec<i64> = points.iter().map(|point| point[0].as_i64().unwrap()).collect();
    let mut sorted = steps.clone();
    sorted.sort();
    assert_eq!(steps, sorted);
    assert!(points.contains(&serde_json::json!([510, -1.0])), "the later seq stands");
    assert!(points.contains(&serde_json::json!([1500, 2.0])) && points.contains(&serde_json::json!([2000, 1.0])));
}

// --- Lane AN-2, round seven: the fifth review of the read API. Each test was run failing on the round-six join
// (`05d8470`) before its fix, but where the report says otherwise.

/// Item 4: a scalars object of 1,000,000 points whose steps go back is sorted within a budget of
/// 32 MiB (20 bytes a point) and its series answered.
#[tokio::test(flavor = "multi_thread")]
async fn a_large_scalars_object_out_of_step_order_is_sorted_within_the_budget() {
    use arrow::array::{Float64Builder, MapBuilder, StringBuilder};
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage.write_part(RUN, 0, 1, &[wide_batch(&[0])], 0, 0).await.unwrap();
    let n = 1_000_000usize;
    let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    for at in 0..n {
        scalars.keys().append_value("loss");
        scalars.values().append_value((at % 1009) as f64);
        scalars.append(true).unwrap();
    }
    let scalars = scalars.finish();
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("scalars", scalars.data_type().clone(), true),
        Field::new("seq", DataType::Int64, true),
    ]));
    // Steps in reverse: every step goes back.
    let steps: Vec<i64> = (0..n as i64).rev().collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![1; n])),
            Arc::new(Int64Array::from(steps)),
            Arc::new(scalars),
            Arc::new(Int64Array::from((0..n as i64).collect::<Vec<i64>>())),
        ],
    )
    .unwrap();
    storage
        .write_scalars(RUN, 0, 1, &[batch], 0, n as i64 - 1)
        .await
        .unwrap();
    let address = listen_on(
        HttpConfig {
            body_budget: 32 * 1024 * 1024,
            idle_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    let (status, body) = get(
        address,
        "/v1/runs/an-run/ranks/0/series?kind=scalar&name=loss&points=20",
        Duration::from_secs(120),
    )
    .await
    .unwrap();
    assert_eq!(status, 200, "{body}");
    let series: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(series["of"], n);
}

/// A scalars object of `n` points whose steps go back, from `first` (its `seq`s) and `top` (its first step).
fn reversed_scalars(first: i64, top: i64, n: usize) -> RecordBatch {
    use arrow::array::{Float64Builder, MapBuilder, StringBuilder};
    let mut scalars = MapBuilder::new(None, StringBuilder::new(), Float64Builder::new());
    for at in 0..n {
        scalars.keys().append_value("loss");
        scalars.values().append_value((at % 1009) as f64);
        scalars.append(true).unwrap();
    }
    let scalars = scalars.finish();
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("scalars", scalars.data_type().clone(), true),
        Field::new("seq", DataType::Int64, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![1; n])),
            Arc::new(Int64Array::from((0..n as i64).map(|at| top - at).collect::<Vec<i64>>())),
            Arc::new(scalars),
            Arc::new(Int64Array::from((first..first + n as i64).collect::<Vec<i64>>())),
        ],
    )
    .unwrap()
}

/// Item 4: what objects out of step order hold to be sorted is counted for the read, not for each object:
/// two objects of 600,000 points each (12 MB held each at 20 bytes a point) are within a 16 MiB budget
/// one at a time and past it together, so the series is refused (`store_unavailable`) rather than held.
#[tokio::test(flavor = "multi_thread")]
async fn objects_out_of_step_order_are_held_against_one_budget_together() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    storage.write_part(RUN, 0, 1, &[wide_batch(&[0])], 0, 0).await.unwrap();
    let n = 600_000usize;
    storage
        .write_scalars(RUN, 0, 1, &[reversed_scalars(0, n as i64, n)], 0, n as i64 - 1)
        .await
        .unwrap();
    storage
        .write_scalars(
            RUN,
            0,
            1,
            &[reversed_scalars(n as i64, 2 * n as i64, n)],
            n as i64,
            2 * n as i64 - 1,
        )
        .await
        .unwrap();
    let address = listen_on(
        HttpConfig {
            body_budget: 16 * 1024 * 1024,
            idle_timeout: Duration::from_secs(60),
            ..quick()
        },
        store.store.clone(),
    );
    let (status, body) = get(
        address,
        "/v1/runs/an-run/ranks/0/series?kind=scalar&name=loss&points=20",
        Duration::from_secs(120),
    )
    .await
    .unwrap();
    assert_eq!(status, 503, "{body}");
    assert!(body.contains("out of step order"), "{body}");
    assert!(
        body.contains("would hold 1200000 points"),
        "the read's count, both objects': {body}"
    );
}
