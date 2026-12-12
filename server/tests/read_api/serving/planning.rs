//! What planning a page or a series costs beside what it reads: the footers a one-row page reads from a rank of
//! many parts, and the bytes a narrow series reserves beside large parts it does not read. Each test prints its
//! counts (run with `--nocapture` to see them).

use std::collections::HashMap;
use std::sync::Mutex;

use super::series::Counting;
use super::*;
use tensorquill_server::read::{Query, RowsQuery, SeriesQuery, StoreReader};

type Gets = Arc<Mutex<HashMap<String, usize>>>;

fn counted(store: &Store) -> (Arc<dyn ObjectStore>, Gets) {
    let gets: Gets = Arc::default();
    let counting: Arc<dyn ObjectStore> = Arc::new(Counting {
        inner: store.store.clone(),
        gets: Arc::clone(&gets),
    });
    (counting, gets)
}

/// The parts asked of the store since the last call, and the requests made of them; the count starts again.
fn taken(gets: &Gets) -> (usize, usize) {
    let mut gets = gets.lock().unwrap();
    let parts: Vec<usize> = gets
        .iter()
        .filter(|(key, _)| key.contains("part-"))
        .map(|(_, n)| *n)
        .collect();
    gets.clear();
    (parts.len(), parts.iter().sum())
}

/// Rows of `attempt`, one a step, with `grad_norm` and a string of `blob` bytes that does not compress.
fn rows_of(attempt: i64, steps: &[i64], blob: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        Field::new("grad_norm", DataType::Float64, true),
        Field::new("blob", DataType::Utf8, true),
    ]));
    let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ (attempt as u64) ^ ((steps.first().copied().unwrap_or(0) as u64) << 20);
    let mut text = || {
        (0..blob)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                char::from(b'a' + ((seed >> 59) as u8 % 26))
            })
            .collect::<String>()
    };
    let n = steps.len();
    let blobs: Vec<String> = (0..n).map(|_| text()).collect();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![RUN; n])),
            Arc::new(Int32Array::from(vec![0; n])),
            Arc::new(Int64Array::from(vec![attempt; n])),
            Arc::new(Int64Array::from(steps.to_vec())),
            Arc::new(Float64Array::from(
                steps.iter().map(|step| *step as f64).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(blobs)),
        ],
    )
    .unwrap()
}

async fn part(storage: &Storage, attempt: i64, first: i64, last: i64, blob: usize) {
    let steps: Vec<i64> = (first..=last).collect();
    storage
        .write_part(RUN, 0, attempt, &[rows_of(attempt, &steps, blob)], first, last)
        .await
        .unwrap();
}

/// A one-row page of a rank of 200 one-row parts reads the footers of the parts its page takes (the row and the
/// one past it), not the sixteen `FOOTERS_AT_ONCE` lets the estimate read ahead, from its first page, a page
/// after a token, a window and every attempt's rows; its rows are the same.
#[tokio::test(flavor = "multi_thread")]
async fn a_one_row_page_reads_the_footers_of_the_parts_it_takes_and_no_more() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    for step in 0..200i64 {
        part(&storage, 1, step, step, 64).await;
    }
    let (counting, gets) = counted(&store);
    let reader = StoreReader::new(counting, "".into());
    let first = RowsQuery::parse(&Query::parse(Some("columns=grad_norm&page_size=1"))).unwrap();
    let page: Value = serde_json::from_str(&reader.rows(RUN, 0, &first, None).await.unwrap()).unwrap();
    let token = page["next_page_token"].as_str().expect("a next page").to_string();
    taken(&gets);
    for asked in [
        "columns=grad_norm&page_size=1".to_string(),
        format!("columns=grad_norm&page_size=1&page_token={token}"),
        "columns=grad_norm&page_size=1&from_step=150&to_step=160".to_string(),
        "columns=grad_norm&page_size=1&attempts=all".to_string(),
    ] {
        let query = RowsQuery::parse(&Query::parse(Some(&asked))).unwrap();
        let prepared = reader.rows_estimate(RUN, 0, &query).await.unwrap();
        let (footers, footer_requests) = taken(&gets);
        let reserved = prepared.cost();
        let body = reader.rows_prepared(RUN, 0, &query, None, prepared).await.unwrap();
        let (read, read_requests) = taken(&gets);
        drop(body);
        let page: Value = serde_json::from_str(&reader.rows(RUN, 0, &query, None).await.unwrap()).unwrap();
        taken(&gets);
        eprintln!(
            "{asked}: the estimate read the footers of {footers} parts in {footer_requests} requests and reserved \
             {reserved} bytes; the page read {read} parts in {read_requests} requests; rows {}",
            page["rows"]
        );
        assert_eq!(page["rows"].as_array().map(Vec::len), Some(1), "{asked}: {page}");
        assert!(
            footers <= 2,
            "{asked}: the estimate read the footers of {footers} parts for a one-row page"
        );
    }
}

/// What a series of steps 0 to 9 reserves, read from a small part beside eight parts of about a megabyte each
/// that it does not read: past its window, or of an attempt a later one replaced from step 0. A series of every
/// attempt reads the one replaced part in its window and reserves for it, and for none of the other seven.
#[tokio::test(flavor = "multi_thread")]
async fn a_narrow_series_reserves_for_the_parts_it_reads_and_not_for_large_parts_outside_it() {
    let alone = store();
    part(&Storage::new(alone.store.clone(), "".into()), 2, 0, 9, 64).await;
    let past = store();
    let storage = Storage::new(past.store.clone(), "".into());
    part(&storage, 2, 0, 9, 64).await;
    for at in 0..8i64 {
        part(&storage, 2, 1000 + at * 50, 1000 + at * 50 + 49, 20_000).await;
    }
    let replaced = store();
    let storage = Storage::new(replaced.store.clone(), "".into());
    for at in 0..8i64 {
        part(&storage, 1, at * 50, at * 50 + 49, 20_000).await;
    }
    part(&storage, 2, 0, 9, 64).await;
    let cost = |store: &Store, asked: &'static str| {
        let reader = StoreReader::new(store.store.clone(), "".into());
        async move {
            let query = SeriesQuery::parse(&Query::parse(Some(asked))).unwrap();
            let cost = reader.series_estimate(RUN, 0, &query).await.unwrap().cost();
            let body: Value = serde_json::from_str(&reader.series(RUN, 0, &query, None).await.unwrap()).unwrap();
            (cost, body["points"].clone())
        }
    };
    let window = "kind=grad_norm&from_step=0&to_step=10&points=5";
    let (base, points) = cost(&alone, window).await;
    let (beside_past, past_points) = cost(&past, window).await;
    let (beside_replaced, replaced_points) = cost(&replaced, window).await;
    let (every_attempt, _) = cost(&replaced, "kind=grad_norm&from_step=0&to_step=10&points=5&attempts=all").await;
    eprintln!(
        "a series of steps 0 to 9 reserved {base} bytes alone, {beside_past} beside eight large parts past it, \
         {beside_replaced} beside eight large parts replaced; every attempt's series reserved {every_attempt}"
    );
    assert_eq!((&past_points, &replaced_points), (&points, &points));
    let slack = 64 * 1024;
    assert!(
        beside_past <= base + slack,
        "{beside_past} reserved beside parts past the window, {base} alone"
    );
    assert!(
        beside_replaced <= base + slack,
        "{beside_replaced} reserved beside replaced parts, {base} alone"
    );
    assert!(
        every_attempt > base + 500_000 && every_attempt < base + 1_000_000,
        "every attempt's series reads one replaced part: {every_attempt}"
    );
}

/// One-row pages walked with their tokens over sparse steps and two attempts that overlap give the rows one
/// page of every row gives, resolved and of every attempt, each estimate reading at most two footers; a token
/// given before a later attempt was stored is refused as `view_changed`.
#[tokio::test(flavor = "multi_thread")]
async fn one_row_pages_over_sparse_steps_and_overlapping_attempts_give_every_row_once() {
    let store = store();
    let storage = Storage::new(store.store.clone(), "".into());
    for (attempt, steps) in [
        (1i64, vec![0i64, 3, 6]),
        (1, vec![10, 40, 70]),
        (1, vec![80, 81]),
        (2, vec![50, 60]),
        (2, vec![90]),
    ] {
        storage
            .write_part(
                RUN,
                0,
                attempt,
                &[rows_of(attempt, &steps, 64)],
                steps[0],
                *steps.last().unwrap(),
            )
            .await
            .unwrap();
    }
    let (counting, gets) = counted(&store);
    let reader = StoreReader::new(counting, "".into());
    let rows_of_page = |page: &Value| -> Vec<(i64, i64)> {
        page["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| (row["attempt"].as_i64().unwrap(), row["step"].as_i64().unwrap()))
            .collect()
    };
    for every in ["", "&attempts=all"] {
        let whole = RowsQuery::parse(&Query::parse(Some(&format!("columns=grad_norm&page_size=1000{every}")))).unwrap();
        let whole: Value = serde_json::from_str(&reader.rows(RUN, 0, &whole, None).await.unwrap()).unwrap();
        let wanted = rows_of_page(&whole);
        let mut walked = Vec::new();
        let mut token: Option<String> = None;
        loop {
            let asked = match &token {
                Some(token) => format!("columns=grad_norm&page_size=1{every}&page_token={token}"),
                None => format!("columns=grad_norm&page_size=1{every}"),
            };
            let query = RowsQuery::parse(&Query::parse(Some(&asked))).unwrap();
            taken(&gets);
            let prepared = reader.rows_estimate(RUN, 0, &query).await.unwrap();
            let (footers, _) = taken(&gets);
            assert!(footers <= 2, "{asked}: {footers} footers");
            drop(prepared);
            let page: Value = serde_json::from_str(&reader.rows(RUN, 0, &query, None).await.unwrap()).unwrap();
            walked.extend(rows_of_page(&page));
            match page["next_page_token"].as_str() {
                Some(next) => token = Some(next.to_string()),
                None => break,
            }
        }
        assert_eq!(walked, wanted, "attempts{every}");
        assert!(wanted.len() >= 8, "{wanted:?}");
    }
    let first = RowsQuery::parse(&Query::parse(Some("columns=grad_norm&page_size=1"))).unwrap();
    let page: Value = serde_json::from_str(&reader.rows(RUN, 0, &first, None).await.unwrap()).unwrap();
    let token = page["next_page_token"].as_str().unwrap().to_string();
    storage
        .write_part(RUN, 0, 3, &[rows_of(3, &[0], 64)], 0, 0)
        .await
        .unwrap();
    let after = RowsQuery::parse(&Query::parse(Some(&format!(
        "columns=grad_norm&page_size=1&page_token={token}"
    ))))
    .unwrap();
    let refused = reader
        .rows(RUN, 0, &after, None)
        .await
        .expect_err("a token of a view that changed");
    assert_eq!((refused.status, refused.code), (409, "view_changed"));
}

/// A scalars object of `steps`, `seqs` and `loss` values, as the writer stores scalar-only rows.
fn scalar_rows(steps: &[i64], seqs: &[i64], values: &[f64]) -> RecordBatch {
    use arrow::array::{Float64Builder, MapBuilder, StringBuilder};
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
}

/// A logged scalar's series of steps 0 to 9 counts every scalars object, whatever its name's `seq` range (one named
/// `5000` holds step 3), and reserves the same beside eight large parts past its window as without them, with the
/// same points; without that object it reserves less and lacks step 3.
#[tokio::test(flavor = "multi_thread")]
async fn a_narrow_scalar_series_counts_every_scalars_object_and_not_large_parts_outside_it() {
    let made = |large: bool, far: bool| async move {
        let store = store();
        let storage = Storage::new(store.store.clone(), "".into());
        part(&storage, 1, 0, 9, 64).await;
        storage
            .write_scalars(
                RUN,
                0,
                1,
                &[scalar_rows(&[0, 1, 2], &[100, 101, 102], &[1.0, 2.0, 3.0])],
                100,
                102,
            )
            .await
            .unwrap();
        if far {
            storage
                .write_scalars(RUN, 0, 1, &[scalar_rows(&[3], &[5000], &[4.0])], 5000, 5000)
                .await
                .unwrap();
        }
        if large {
            for at in 0..8i64 {
                part(&storage, 1, 1000 + at * 50, 1000 + at * 50 + 49, 20_000).await;
            }
        }
        store
    };
    let read = |store: Store| async move {
        let store = store;
        let reader = StoreReader::new(store.store.clone(), "".into());
        let query = SeriesQuery::parse(&Query::parse(Some(
            "kind=scalar&name=loss&from_step=0&to_step=10&points=5",
        )))
        .unwrap();
        let cost = reader.series_estimate(RUN, 0, &query).await.unwrap().cost();
        let body: Value = serde_json::from_str(&reader.series(RUN, 0, &query, None).await.unwrap()).unwrap();
        (cost, body["points"].clone())
    };
    let (alone, points) = read(made(false, true).await).await;
    let (beside, beside_points) = read(made(true, true).await).await;
    let (without, without_points) = read(made(false, false).await).await;
    eprintln!("a scalar series of steps 0 to 9 reserved {alone} bytes, {beside} beside eight large parts past it, {without} without the scalars object named 5000");
    assert_eq!(beside_points, points);
    assert!(
        beside <= alone + 64 * 1024,
        "{beside} beside large parts past the window, {alone} without them"
    );
    assert!(
        without < alone,
        "the scalars object named 5000 is counted: {without} without it, {alone} with it"
    );
    assert!(points.as_array().unwrap().iter().any(|point| point[0] == 3), "{points}");
    assert!(
        !without_points.as_array().unwrap().iter().any(|point| point[0] == 3),
        "{without_points}"
    );
}
