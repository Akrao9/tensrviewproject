use super::*;

/// A key named twice keeps its first place and its last value, in a small object and past 16 keys.
#[test]
fn a_key_named_twice_keeps_its_first_place_and_its_last_value() {
    let small = Json::parse(br#"{"a": 1, "b": 2, "a": 3}"#).unwrap();
    assert_eq!(small.text(), r#"{"a":3,"b":2}"#);
    let keys: Vec<String> = (0..20).map(|at| format!("\"k{at}\": {at}")).collect();
    let big = Json::parse(format!("{{{}, \"k3\": 99, \"k19\": -1}}", keys.join(", ")).as_bytes()).unwrap();
    assert_eq!(big.get("k3").and_then(Json::as_i64), Some(99));
    assert_eq!(big.get("k19").and_then(Json::as_i64), Some(-1));
    assert!(matches!(&big, Json::Obj(members) if members.len() == 20 && members[3].0 == "k3"));
}

/// A part ingest writes is counted from its footer: `grad_norm` with a null among its rows, and none
/// when a row group crosses the range's end or the attempt's cutoff, or the kind is not a column.
#[tokio::test]
async fn a_part_is_counted_from_its_footer_where_the_footer_gives_the_count() {
    use arrow::array::{Float64Array, Int32Array, Int64Array, StringArray};
    use arrow::datatypes::{Field, Schema};
    let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let storage = crate::storage::Storage::new(Arc::clone(&store), Path::from(""));
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("grad_norm", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec!["r"; 10])),
            Arc::new(Int32Array::from(vec![0; 10])),
            Arc::new(Int64Array::from(vec![1; 10])),
            Arc::new(Int64Array::from((0..10).collect::<Vec<i64>>())),
            Arc::new(Float64Array::from(
                (0..10).map(|s| (s != 3).then_some(s as f64)).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    storage.write_part("r", 0, 1, &[batch], 0, 9).await.unwrap();
    let reader = StoreReader::new(store, Path::from(""));
    let view = reader.rank_view("r", 0).await.unwrap();
    let part = view.parts[0].clone();
    let plan = |kind: Kind, to: Option<i64>| SeriesPlan {
        kind,
        from: None,
        to,
        all: false,
        cutoffs: view.cutoffs.clone(),
        positions: view.positions(),
    };
    let count = |plan: SeriesPlan| {
        let reader = &reader;
        let part = part.clone();
        async move { reader.footer_count(&part, &plan).await.unwrap() }
    };
    assert_eq!(count(plan(Kind::Column("grad_norm"), None)).await, Some(9));
    assert_eq!(count(plan(Kind::Column("weight_norm"), None)).await, Some(0));
    assert_eq!(count(plan(Kind::Column("grad_norm"), Some(5))).await, None);
    assert_eq!(count(plan(Kind::Scalar("loss".into()), None)).await, None);
}

/// A part whose footer counts more bytes than any part holds (here a column of one row that says it is
/// `i64::MAX` bytes uncompressed) is refused as unreadable when a page of rows is sized, and a footer whose sizes
/// add past an `i64` likewise. Until Dec 3, 2026 the width was added past what a `usize` holds, a panic in a
/// debug build and a wrapped estimate in a release one.
#[tokio::test]
async fn a_footer_that_counts_past_any_part_is_unreadable_when_a_page_is_sized() {
    use arrow::array::{Float64Array, Int32Array, Int64Array, StringArray};
    use arrow::datatypes::{Field, Schema};
    use object_store::PutPayload;
    use parquet::file::metadata::ParquetMetaDataWriter;
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("grad_norm", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec!["r"])),
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(Int64Array::from(vec![0])),
            Arc::new(Float64Array::from(vec![Some(1.0)])),
        ],
    )
    .unwrap();
    // `grad_norm`'s uncompressed size in every row group set to `sizes` in turn, one more group per size.
    let forged = |sizes: Vec<i64>| {
        let batch = batch.clone();
        async move {
            let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
            let storage = crate::storage::Storage::new(Arc::clone(&store), Path::from(""));
            storage.write_part("r", 0, 1, &[batch], 0, 0).await.unwrap();
            let reader = StoreReader::new(Arc::clone(&store), Path::from(""));
            let location = reader.rank_view("r", 0).await.unwrap().parts[0].location.clone();
            let bytes = store.get(&location).await.unwrap().bytes().await.unwrap();
            let metadata = ParquetMetaDataReader::new().parse_and_finish(&bytes).unwrap();
            let footer = u32::from_le_bytes(bytes[bytes.len() - 8..bytes.len() - 4].try_into().unwrap()) as usize;
            let mut builder = metadata.into_builder();
            let group = builder.take_row_groups().remove(0);
            let at = group
                .schema_descr()
                .columns()
                .iter()
                .position(|column| column.name() == "grad_norm")
                .unwrap();
            for size in sizes {
                let mut columns = group.columns().to_vec();
                columns[at] = columns[at]
                    .clone()
                    .into_builder()
                    .set_total_uncompressed_size(size)
                    .build()
                    .unwrap();
                builder = builder.add_row_group(
                    group
                        .clone()
                        .into_builder()
                        .set_column_metadata(columns)
                        .build()
                        .unwrap(),
                );
            }
            let mut written = bytes[..bytes.len() - 8 - footer].to_vec();
            ParquetMetaDataWriter::new(&mut written, &builder.build())
                .finish()
                .unwrap();
            store.put(&location, PutPayload::from(written)).await.unwrap();
            let query = RowsQuery::parse(&Query::parse(Some("columns=grad_norm"))).unwrap();
            StoreReader::new(store, Path::from(""))
                .rows_estimate("r", 0, &query)
                .await
                .err()
        }
    };
    // The same rewrite with a size a part can hold is sized as before.
    assert!(forged(vec![64]).await.is_none());
    // A width past what a `usize` holds; a group's columns past an `i64`; a column's groups past one.
    for sizes in [
        vec![7_000_000_000_000_000_000],
        vec![i64::MAX],
        vec![i64::MAX / 2 + 1, i64::MAX / 2 + 1],
    ] {
        let refused = forged(sizes.clone()).await.expect("refused");
        assert_eq!((refused.status, refused.code), (503, "store_unavailable"), "{sizes:?}");
        assert!(
            refused
                .cause
                .as_deref()
                .unwrap_or("")
                .contains("counts more bytes than any part holds"),
            "{sizes:?}: {refused}"
        );
    }
}

/// A document written compact as it is read: white space between tokens out, every other byte as
/// stored (numbers, escapes, a key named twice), `behind` written `true` at its place or last, in any
/// split of the input.
#[test]
fn a_document_is_written_compact_as_it_is_read_with_behind_where_it_belongs() {
    let run = |text: &str, behind: bool| {
        let bytes = text.as_bytes();
        let whole = {
            let mut out = Vec::new();
            Compactor::new(behind).feed(bytes, &mut out);
            String::from_utf8(out).unwrap()
        };
        for split in 1..bytes.len() {
            let mut out = Vec::new();
            let mut compactor = Compactor::new(behind);
            compactor.feed(&bytes[..split], &mut out);
            compactor.feed(&bytes[split..], &mut out);
            assert_eq!(String::from_utf8(out).unwrap(), whole, "{text:?} split at {split}");
        }
        whole
    };
    let stored = "{ \"a\" : -0, \"b\": [1E5, 18446744073709551616, \"x y \\\" } , \"],\n \"a\": {\"behind\": 1} }";
    assert_eq!(
        run(stored, false),
        "{\"a\":-0,\"b\":[1E5,18446744073709551616,\"x y \\\" } , \"],\"a\":{\"behind\":1}}"
    );
    assert_eq!(
        run(stored, true),
        "{\"a\":-0,\"b\":[1E5,18446744073709551616,\"x y \\\" } , \"],\"a\":{\"behind\":1},\"behind\":true}"
    );
    assert_eq!(
        run("{\"behind\": {\"x\": [1, 2]}, \"n\": 1}", true),
        "{\"behind\":true,\"n\":1}"
    );
    assert_eq!(run("{\"n\": 1, \"behind\": false}", true), "{\"n\":1,\"behind\":true}");
    assert_eq!(run("{ }", true), "{\"behind\":true}");
}

/// The streaming downsampler keeps the points `downsample` keeps over the same values, for lengths
/// around the limit and values with ties and non-finite ones.
#[test]
fn the_buckets_kept_while_reading_are_downsamples_own() {
    let mut seed = 7u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed >> 33
    };
    for n in [0usize, 1, 2, 5, 6, 19, 20, 21, 64, 1000, 4099] {
        for limit in [5usize, 8, 20, 1000] {
            let values: Vec<f64> = (0..n)
                .map(|_| match next() % 10 {
                    0 => f64::NAN,
                    1 => f64::INFINITY,
                    _ => (next() % 7) as f64,
                })
                .collect();
            let (chosen, buckets) = downsample(&values, limit);
            let mut bucketer = Bucketer::new(n, limit, BTreeMap::new());
            for (step, value) in values.iter().enumerate() {
                bucketer.training((0, step as i64), 1, step as i64, Json::Float(*value));
            }
            bucketer.finish();
            assert_eq!(bucketer.seen, n);
            assert_eq!(bucketer.buckets, buckets, "{n} {limit}");
            let kept: Vec<usize> = bucketer.points().iter().map(|(_, step, _)| *step as usize).collect();
            assert_eq!(kept, chosen, "{n} points, limit {limit}");
        }
    }
}

/// A scalar-only point stands over a training value at its step, and one at a step of its own is
/// merged in step order; a training point out of order is noticed.
#[test]
fn scalar_only_points_are_merged_in_step_order_and_disorder_is_noticed() {
    let scalars = BTreeMap::from([((0, 1), (2, 0, Json::Float(-1.0))), ((0, 9), (2, 1, Json::Float(-2.0)))]);
    let mut bucketer = Bucketer::new(5, 100, scalars);
    for step in [0i64, 1, 2, 3] {
        bucketer.training((0, step), 1, step, Json::Float(step as f64));
    }
    bucketer.finish();
    let points: Vec<(i64, f64)> = bucketer
        .points()
        .into_iter()
        .map(|(_, step, value)| (step, value.as_f64().unwrap()))
        .collect();
    assert_eq!(points, [(0, 0.0), (1, -1.0), (2, 2.0), (3, 3.0), (9, -2.0)]);
    let mut bucketer = Bucketer::new(2, 100, BTreeMap::new());
    bucketer.training((0, 5), 1, 5, Json::Float(0.0));
    bucketer.training((0, 5), 1, 5, Json::Float(0.0));
    assert!(bucketer.disorder);
}

#[test]
fn json_keeps_the_order_it_reads_and_writes_non_finite_numbers_as_the_sdk_does() {
    let document = Json::parse(br#"{"z": 1, "a": [1.5, null, "x"], "m": {"b": 2, "a": 3}}"#).unwrap();
    assert_eq!(document.text(), r#"{"z":1,"a":[1.5,null,"x"],"m":{"b":2,"a":3}}"#);
    let numbers = Json::Arr(vec![
        Json::Float(f64::NAN),
        Json::Float(f64::INFINITY),
        Json::Float(f64::NEG_INFINITY),
        Json::Float(1.0),
        Json::Float32(0.1),
    ]);
    assert_eq!(numbers.text(), r#"["nan","inf","-inf",1.0,0.1]"#);
    assert_eq!(Json::parse(b"9007199254740993").unwrap().text(), "9007199254740993");
}

#[test]
fn a_token_reads_back_and_anything_else_is_refused() {
    let token = token_of(&Json::obj().with("v", 1i64).with("q", "x").with("s", 3i64));
    assert!(token.bytes().all(|byte| byte.is_ascii_hexdigit()));
    assert_eq!(token_from(&token).unwrap().get("s").and_then(Json::as_i64), Some(3));
    for bad in ["", "zz", "abc", "7b7d"] {
        let error = token_from(bad).unwrap_err();
        assert_eq!((error.status, error.code), (400, "bad_parameter"), "{bad}");
    }
}

#[test]
fn a_rank_has_one_spelling_and_a_limit() {
    assert_eq!(parse_rank("0"), Ok(0));
    assert_eq!(parse_rank("99999"), Ok(99_999));
    for bad in [
        "100000",
        "-1",
        "x",
        "1.5",
        "",
        "00",
        "+0",
        "01",
        " 1",
        "99999999999999999999",
    ] {
        assert_eq!(parse_rank(bad).unwrap_err().code, "bad_parameter", "{bad}");
    }
}

#[test]
fn a_run_id_no_run_can_have_is_told_before_the_store() {
    assert!(possible_run_id("an-run_1.2"));
    for bad in ["", ".", "..", "a/b", "a b", "é", &"a".repeat(256)] {
        assert!(!possible_run_id(bad), "{bad}");
    }
    assert!(possible_run_id(&"a".repeat(255)));
}

#[test]
fn the_listing_orders_the_lowest_and_highest_times_without_arithmetic() {
    let mut keys = [
        listing_key(Some(i64::MIN), "a"),
        listing_key(None, "n"),
        listing_key(Some(i64::MAX), "z"),
        listing_key(Some(0), "m"),
    ];
    keys.sort();
    let order: Vec<&str> = keys.iter().map(|key| key.2.as_str()).collect();
    assert_eq!(order, ["z", "m", "a", "n"]);
}

#[test]
fn the_cutoffs_are_resolves_and_an_attempt_of_scalar_rows_only_cuts_nothing() {
    let cut = cutoffs(&[(1, Some(0)), (2, None), (3, Some(6))]);
    assert_eq!((cut[&1], cut[&2], cut[&3]), (Some(6), Some(6), None));
    // As `resolve_attempts` in `evidence.py` gives them, and as `detect.rs`'s `resolve` gave them while the server
    // had detectors (compared here until Nov 30, 2026): each attempt is cut at the first step of the next.
    let both = cutoffs(&[(1, Some(0)), (3, Some(6))]);
    assert_eq!((both[&1], both[&3]), (Some(6), None));
}

#[test]
fn a_query_refuses_what_its_path_does_not_take_and_a_value_out_of_range() {
    let query = Query::parse(Some("limit=5&typo=1"));
    assert_eq!(query.only(&["limit"]).unwrap_err().code, "bad_parameter");
    let query = Query::parse(Some("limit=5&limit=6"));
    assert!(query.only(&["limit"]).unwrap_err().message.contains("more than once"));
    let query = Query::parse(Some("limit=0"));
    assert_eq!(
        query.int("limit", Some(100), 1, 1000).unwrap_err().code,
        "bad_parameter"
    );
    assert_eq!(Query::parse(None).int("limit", Some(100), 1, 1000), Ok(Some(100)));
}

#[test]
fn a_kind_needs_its_name_and_a_plain_kind_takes_none() {
    assert_eq!(
        Kind::parse(Some("layer"), Some("model.blocks.0.mlp.rms")).unwrap(),
        Kind::Layer("model.blocks.0.mlp".into(), "rms".into())
    );
    assert_eq!(Kind::parse(Some("grad_norm"), None).unwrap(), Kind::Column("grad_norm"));
    for (kind, name) in [
        (Some("layer"), Some("nodot")),
        (Some("scalar"), None),
        (Some("grad_norm"), Some("x")),
        (None, None),
        (Some("loss"), None),
    ] {
        assert_eq!(
            Kind::parse(kind, name).unwrap_err().code,
            "bad_parameter",
            "{kind:?} {name:?}"
        );
    }
}

#[test]
fn an_error_body_carries_no_cause() {
    let error = ReadError::store("/a/local/path: permission denied");
    assert!(!error.body().contains("/a/local/path"));
    assert!(error.to_string().contains("/a/local/path"));
}
