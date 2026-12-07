//! Lane S2, round 6 (Dec 5, 2026, the coordinator's fault model after the review of round 5): the files the attempt's
//! ledger names are the truth about what is stored; a listing only finds orphans and takes up an attempt stored before
//! the ledger. Against the store double: a listing that leaves out the newest part the ledger names does not lower
//! the step watermark; a row about to be told late or gap asks for the ledger's files that cover its key and that the
//! listing did not show, each at most once for the attempt.

use std::sync::atomic::Ordering;
use std::time::Instant;

use serde_json::json;

use super::*;

async fn reply(put: &mut Put) -> serde_json::Value {
    match tokio::time::timeout(Duration::from_secs(600), put.acks.next())
        .await
        .expect("a reply")
    {
        Some(Ok(result)) => serde_json::from_slice::<serde_json::Value>(&result.app_metadata).unwrap(),
        other => panic!("{other:?}"),
    }
}

fn one_by_one() -> IngestConfig {
    IngestConfig {
        flush_steps: 1,
        ..manual()
    }
}

async fn part_names(store: &Arc<TestStore>) -> Vec<String> {
    let all: Vec<object_store::ObjectMeta> = store.inner.list(None).try_collect().await.unwrap();
    let mut names: Vec<String> = all
        .into_iter()
        .filter_map(|meta| meta.location.filename().map(String::from))
        .filter(|name| name.starts_with("part-"))
        .collect();
    names.sort();
    names
}

/// Steps 0..n stored one part a step by one server, which is then stopped.
async fn one_part_a_step(store: &Arc<TestStore>, n: i64) {
    let server = start_on(store.clone(), one_by_one(), None).await;
    let mut put = open(&server, 0).await;
    for step in 0..n {
        put.send(batch(0, step..step + 1), step + 1).await;
        assert_eq!(put.ack().await, Ok(step + 1));
    }
    drop(put);
    server.ingest.shutdown().await.unwrap();
}

/// Steps 0 to 4 and 5 to 9 stored as two parts; another server takes the rank up while every listing leaves the newest
/// part out (as LocalFileSystem's walk passes over what it cannot stat), which the ledger names. A replay of steps 5
/// to 7 is not stored again: the watermark is floored at the last step the ledger's parts name (9), and the rows are
/// judged against the part, asked for by name.
#[tokio::test]
async fn a_listing_that_leaves_out_the_newest_part_the_ledger_names_does_not_lower_the_watermark() {
    let store = TestStore::new();
    {
        let server = start_on(store.clone(), one_by_one(), None).await;
        let mut put = open(&server, 0).await;
        put.send(batch(0, 0..5), 5).await;
        assert_eq!(put.ack().await, Ok(5));
        put.send(batch(0, 5..10), 10).await;
        assert_eq!(put.ack().await, Ok(10));
        drop(put);
        server.ingest.shutdown().await.unwrap();
    }
    let before = part_names(&store).await;
    assert_eq!(
        before,
        ["part-00000000-00000004.parquet", "part-00000005-00000009.parquet"]
    );
    store
        .knobs
        .hidden
        .lock()
        .unwrap()
        .insert("part-00000005-00000009.parquet".to_string());
    let server = start_on(store.clone(), one_by_one(), None).await;
    let mut put = open(&server, 0).await;
    // From the sender's offset of step 5.
    put.at = 5;
    put.send(batch(0, 5..8), 8).await;
    let told = reply(&mut put).await;
    assert_eq!(told["verdicts"]["stored"], json!(0), "{told}");
    assert_eq!(told["verdicts"]["replayed"], json!(3), "{told}");
    assert_eq!(part_names(&store).await, before, "nothing stored a second time");
}

/// 300 parts of one row; every listing of the folder leaves the parts out. A replay batch of 50 rows asks for the
/// ledger's files that cover its keys by name, one HEAD a hidden file at most, and a second batch of the same rows
/// asks for none.
#[tokio::test]
async fn a_hidden_file_is_asked_for_at_most_once_for_the_attempt() {
    let store = TestStore::new();
    one_part_a_step(&store, 300).await;
    store.knobs.short_listings.store(true, Ordering::SeqCst);
    let server = start_on(store.clone(), one_by_one(), None).await;
    for round in 0..2 {
        let heads = store.knobs.heads.load(Ordering::SeqCst);
        let mut put = open(&server, 0).await;
        put.at = 100;
        put.send(batch(0, 100..150), 150).await;
        let told = reply(&mut put).await;
        assert_eq!(told["verdicts"]["replayed"], json!(50), "{told}");
        let asked = store.knobs.heads.load(Ordering::SeqCst) - heads;
        eprintln!("round {round}: {asked} HEADs for 50 replayed rows over 300 hidden parts");
        assert!(asked <= if round == 0 { 50 } else { 0 }, "round {round}: {asked} HEADs");
    }
}

/// 2,000 parts of one row, 50 of them left out of every listing; one replay batch of the 50 hidden rows: 50 HEADs at
/// most, and the time is printed.
#[tokio::test]
async fn two_thousand_parts_fifty_hidden_one_replay_batch() {
    let store = TestStore::new();
    let began = Instant::now();
    one_part_a_step(&store, 2_000).await;
    eprintln!("2,000 parts stored in {:.1} s", began.elapsed().as_secs_f64());
    let names = part_names(&store).await;
    let hidden: Vec<String> = names
        .iter()
        .filter(|name| {
            let first: i64 = name[5..13].parse().unwrap();
            (1_000..1_050).contains(&first)
        })
        .cloned()
        .collect();
    assert_eq!(hidden.len(), 50);
    store.knobs.hidden.lock().unwrap().extend(hidden);
    let server = start_on(store.clone(), one_by_one(), None).await;
    let heads = store.knobs.heads.load(Ordering::SeqCst);
    let began = Instant::now();
    let mut put = open(&server, 0).await;
    put.at = 1_000;
    put.send(batch(0, 1_000..1_050), 1_050).await;
    let told = reply(&mut put).await;
    let asked = store.knobs.heads.load(Ordering::SeqCst) - heads;
    eprintln!(
        "one replay batch of 50 rows over 2,000 parts, 50 hidden: {asked} HEADs, {:.3} s",
        began.elapsed().as_secs_f64()
    );
    assert_eq!(told["verdicts"]["replayed"], json!(50), "{told}");
    assert!(asked <= 50, "{asked} HEADs");
}
