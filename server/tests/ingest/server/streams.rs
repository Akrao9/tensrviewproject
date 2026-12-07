//! Rows on the stream: steps sent again and resumed attempts, the step watermark, parts written by count
//! and by time, the offset acknowledged on its own stream, attempt claims, heartbeats, and rows dropped for a
//! null key.

use super::*;

#[tokio::test]
async fn resending_steps_writes_no_duplicate_rows() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;

    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 1000).await;
    assert_eq!(put.finish().await, vec![1000]);

    // The acknowledgement was lost: the sender starts over from byte 0.
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..50), 1000).await;
    assert_eq!(
        put.ack().await,
        Ok(1000),
        "nothing new to store, so it is confirmed at once"
    );
    // Overlaps what is stored, sent from step 40's offset (each of the first fifty steps is twenty bytes), so the rows
    // stored are sent at their places again.
    put.at = 800;
    put.send(batch(0, 40..60), 1200).await;
    assert_eq!(put.finish().await, vec![1200]);

    assert_eq!(stored_steps(dir.path())[&0], (0..60).collect::<Vec<_>>());
    assert_eq!(
        part_names(dir.path()),
        [
            "runs/run-a/rank=0/attempt=0/part-00000000-00000049.parquet",
            "runs/run-a/rank=0/attempt=0/part-00000050-00000059.parquet"
        ]
    );
    assert_eq!(server.ingest.buffered_bytes(), 0);
}

#[tokio::test]
async fn a_resumed_attempt_keeps_the_steps_it_writes_again() {
    let dir = tempfile::tempdir().unwrap();
    let first = rows(100, 0..150);
    let resumed = rows(200, 100..180); // restarted from the checkpoint at step 100
    let whole_file: Vec<_> = first.iter().chain(&resumed).copied().collect();
    let expected = [
        "runs/run-a/rank=0/attempt=100/part-00000000-00000149.parquet",
        "runs/run-a/rank=0/attempt=200/part-00000100-00000179.parquet",
    ];
    {
        let server = start(dir.path(), manual(), None).await;
        let mut put = open_attempts(&server).await;
        put.send(attempt_batch(&first), 1000).await;
        assert_eq!(put.finish().await, vec![1000]);
        let mut put = open_attempts(&server).await;
        put.send(attempt_batch(&resumed), 1600).await;
        assert_eq!(put.finish().await, vec![1600]);
        assert_eq!(part_names(dir.path()), expected);

        // The offset file was lost: the sender resends the file from byte 0, both attempts
        // in one batch. Each row is checked against its own attempt, so nothing is new. (One batch is another cut than
        // the two the rows were stored in, so their places differ and the proof judges them conflicts, which this test
        // does not read.)
        let mut put = open_attempts(&server).await;
        put.send(attempt_batch(&whole_file), 1600).await;
        assert_eq!(put.ack().await, Ok(1600));
        put.finish().await;
    }
    // A restarted server finds each attempt's watermark in that attempt's parts.
    let server = start(dir.path(), manual(), None).await;
    let mut put = open_attempts(&server).await;
    put.send(attempt_batch(&whole_file), 1600).await;
    assert_eq!(put.ack().await, Ok(1600));
    // One batch that ends one attempt and starts the next is written as two parts.
    let mut tail = rows(200, 180..185);
    tail.extend(rows(300, 50..60));
    put.send(attempt_batch(&tail), 1900).await;
    assert_eq!(put.finish().await, vec![1900]);

    let names = part_names(dir.path());
    assert_eq!(names[..2], expected);
    assert_eq!(
        names[2..],
        [
            "runs/run-a/rank=0/attempt=200/part-00000180-00000184.parquet",
            "runs/run-a/rank=0/attempt=300/part-00000050-00000059.parquet",
        ]
    );
    assert_eq!(stored_steps(dir.path())[&0].len(), 150 + 80 + 5 + 10);
    assert_eq!(server.ingest.buffered_bytes(), 0);
}

/// `(attempt, last_step, gaps)` of rank 0 in the status, once its last step is `step`.
async fn progress_at(server: &TestServer, step: i64) -> (i64, i64, usize) {
    until_within(&format!("last_step {step}"), SLOW_BOUND, || {
        server
            .ingest
            .watchdog_statuses()
            .get(RUN)
            .is_some_and(|status| status["ranks"][0]["last_step"] == step)
    })
    .await;
    let status = &server.ingest.watchdog_statuses()[RUN];
    (
        status["ranks"][0]["attempt"].as_i64().unwrap(),
        status["ranks"][0]["last_step"].as_i64().unwrap(),
        status["restart"][0]["gaps_seconds"].as_array().unwrap().len(),
    )
}

/// The status's `last_step` is the newest attempt's once that attempt stores rows, also when it
/// resumed from a checkpoint below the steps an earlier attempt reached, and when one batch ends
/// an attempt and starts the next. (Until Nov 18, 2026 it was the highest step of any attempt,
/// so a resumed job read as the old attempt's step until it passed it.) Each batch is one gap,
/// however many attempts it holds, so the stall timing is what it was.
#[tokio::test]
async fn the_status_follows_the_newest_attempts_step_once_it_stores_rows() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), watch_config(60_000), None).await;
    let mut put = open_attempts(&server).await;
    put.send(attempt_batch(&rows(100, 0..150)), 1000).await;
    assert_eq!(progress_at(&server, 149).await, (100, 149, 1));
    // Resumed from the checkpoint at step 100.
    put.send(attempt_batch(&rows(200, 100..110)), 1100).await;
    assert_eq!(progress_at(&server, 109).await, (200, 109, 2));
    // One batch that ends attempt 200 and starts attempt 300 from step 50.
    let mut tail = rows(200, 110..120);
    tail.extend(rows(300, 50..60));
    put.send(attempt_batch(&tail), 1200).await;
    assert_eq!(progress_at(&server, 59).await, (300, 59, 3));
    // A part holds one attempt: each change of attempt wrote the rows before it.
    assert_eq!(put.finish().await, vec![1000, 1100, 1200]);
}

#[tokio::test]
async fn a_restarted_server_reads_its_watermark_from_the_parquet_footers() {
    let dir = tempfile::tempdir().unwrap();
    {
        let server = start(dir.path(), manual(), None).await;
        let mut put = open(&server, 3).await;
        put.send(batch(3, 0..50), 500).await;
        put.send(batch(3, 50..120), 900).await;
        assert_eq!(put.finish().await, vec![900]);
    }
    let server = start(dir.path(), manual(), None).await; // knows nothing in memory
    let mut put = open(&server, 3).await;
    // Steps 100 to 119 are sent again in another cut, at other places than they were stored at: the proof judges them
    // conflicts, which this test does not read (it holds that they are not stored twice).
    put.send(batch(3, 100..130), 1000).await;
    assert_eq!(put.finish().await, vec![1000]);
    let mut other = open(&server, 4).await; // another rank has its own watermark
    other.send(batch(4, 0..10), 77).await;
    assert_eq!(other.finish().await, vec![77]);

    let steps = stored_steps(dir.path());
    assert_eq!(steps[&3], (0..130).collect::<Vec<_>>());
    assert_eq!(steps[&4], (0..10).collect::<Vec<_>>());
    assert_eq!(part_names(dir.path()).len(), 3);
}

#[tokio::test]
async fn repeated_and_out_of_order_steps_inside_one_batch_are_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;
    let mut put = open(&server, 0).await;
    // A step twice in one batch is two lines of the source: the second, at another place, is judged a conflict with
    // the first, which this test does not read (until Dec 6, 2026, under version 1, it was compared by its values).
    put.send(batch(0, [0, 1, 1, 2, 0, 3]), 10).await;
    put.finish().await;
    assert_eq!(stored_steps(dir.path())[&0], [0, 1, 2, 3]);
}

#[tokio::test]
async fn a_part_is_written_every_500_steps_and_acknowledged_only_then() {
    assert_eq!(DEFAULT_FLUSH_STEPS, 500);
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        flush_interval: Duration::from_secs(3600),
        ..Default::default()
    };
    let server = start(dir.path(), config, None).await;
    let mut put = open(&server, 0).await;
    for i in 0..9 {
        put.send(batch(0, i * 50..(i + 1) * 50), (i + 1) * 100).await;
    }
    assert!(
        put.no_ack_within(Duration::from_millis(300)).await,
        "450 steps are only buffered"
    );
    assert!(part_files(dir.path()).is_empty());
    put.send(batch(0, 450..500), 1000).await;
    assert_eq!(put.ack().await, Ok(1000));
    assert_eq!(
        part_names(dir.path()),
        ["runs/run-a/rank=0/attempt=0/part-00000000-00000499.parquet"]
    );

    let file = std::fs::File::open(&part_files(dir.path())[0]).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
    let column = reader.metadata().row_group(0).column(0);
    assert!(matches!(column.compression(), Compression::ZSTD(_)));
    assert_eq!(reader.metadata().file_metadata().num_rows(), 500);
    drop(put);
}

#[tokio::test]
async fn a_part_is_written_after_the_flush_interval_while_the_stream_stays_open() {
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        flush_interval: Duration::from_millis(200),
        ..Default::default()
    };
    let server = start(dir.path(), config, None).await;
    let mut put = open(&server, 0).await;
    put.send(batch(0, 0..7), 70).await;
    assert_eq!(put.ack().await, Ok(70));
    assert_eq!(
        part_names(dir.path()),
        ["runs/run-a/rank=0/attempt=0/part-00000000-00000006.parquet"]
    );
    put.send(batch(0, 7..9), 90).await;
    assert_eq!(put.ack().await, Ok(90));
    assert_eq!(stored_steps(dir.path())[&0], (0..9).collect::<Vec<_>>());
}

#[tokio::test]
async fn a_heartbeat_names_the_phase_and_a_bad_one_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), watch_config(60_000), None).await;
    let mut flight = client(&server).await;
    let beat = |body: &str| Action::new("heartbeat", body.to_string());
    flight
        .do_action(beat(&format!(
            "{{\"run_id\":\"{RUN}\",\"rank\":0,\"phase\":\"checkpoint\",\"interval_seconds\":15}}"
        )))
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let ranks = &server.ingest.watchdog_statuses()[RUN]["ranks"];
    assert_eq!(
        (ranks[0]["phase"].as_str(), ranks[0]["rank"].as_i64()),
        (Some("checkpoint"), Some(0))
    );
    assert!(ranks[0]["heartbeat_age_seconds"].is_number());
    // The phase comes back to training and the pause is on record.
    flight
        .do_action(beat(&format!(
            "{{\"run_id\":\"{RUN}\",\"rank\":0,\"phase\":\"train\"}}"
        )))
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(
        server.ingest.watchdog_statuses()[RUN]["pauses"]["checkpoint"]["count"],
        1
    );
    // Refused: another action, bad JSON, a run ID that is not a plain name.
    for action in [
        Action::new("shutdown", "{}".to_string()),
        beat("not json"),
        beat("{\"run_id\":\"../x\",\"rank\":0}"),
        beat(&format!("{{\"run_id\":\"{RUN}\",\"rank\":-1}}")),
    ] {
        assert!(flight.do_action(action).await.is_err());
    }
}

// --- Lane V6 (Nov 19, 2026): the server's watchdog and ingest ----------------------------------

/// L4. An offset is acknowledged only on the stream that sent it. A stream that ended in an error
/// before its rows were stored left its offset held, and the next stream of the rank was told
/// that offset (here 1,000, where it had sent 300). Two streams of one rank open at once are the
/// same: each is told only its own offsets, and each its own (lane S2, Dec 5, 2026).
#[tokio::test]
async fn an_offset_is_acknowledged_only_on_the_stream_that_sent_it() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), manual(), None).await;
    let mut dead = open(&server, 0).await;
    dead.send(batch(0, 0..10), 1000).await; // buffered, not stored
    dead.send_with_metadata(batch(0, 10..20), world_metadata(0, 1, 2000).replace(RUN, "another-run"))
        .await;
    assert_eq!(dead.ack().await, Err(Code::InvalidArgument));
    let mut next = open(&server, 0).await;
    next.send(batch(0, 10..15), 300).await;
    assert_eq!(next.finish().await, [300]);
    assert_eq!(stored_steps(dir.path())[&0], (0..15).collect::<Vec<_>>());

    let mut first = open(&server, 1).await;
    first.send(batch(1, 0..10), 1000).await;
    until("rank 1's first rows taken", || {
        server.ingest.watchdog_statuses()[RUN]["ranks"][1]["last_step"] == 9
    })
    .await;
    let mut second = open(&server, 1).await;
    second.send(batch(1, 10..15), 300).await;
    assert_eq!(second.finish().await, [300]);
    // The first stream's rows were stored with the second's, and the first, still open, is told its own offset
    // then (lane S2, decided Dec 5, 2026: each open stream of a rank is owed its own offset; until then the second
    // stream's batch dropped it, and the first was told only once it sent again). A resend of rows the server has
    // is acknowledged at once, as before.
    assert_eq!(first.ack().await, Ok(1000));
    first.at = 0;
    first.send(batch(1, 0..10), 1000).await;
    assert_eq!(first.ack().await, Ok(1000));
    assert_eq!(first.finish().await, Vec::<i64>::new());
    assert_eq!(stored_steps(dir.path())[&1], (0..15).collect::<Vec<_>>());
}

// ---------------------------------------------------------------------------------------------
// Contract 1 (RS05, decided Nov 19, 2026): the order of a rank's attempts, through Flight.

async fn beat_attempt(server: &TestServer, attempt: i64) -> Result<(), tonic::Status> {
    let mut flight = client(server).await;
    let body =
        format!("{{\"run_id\":\"{RUN}\",\"rank\":0,\"phase\":\"train\",\"interval_seconds\":5,\"attempt\":{attempt}}}");
    match flight.do_action(Action::new("heartbeat", body)).await {
        Ok(replies) => {
            replies.try_collect::<Vec<_>>().await.unwrap();
            Ok(())
        }
        Err(FlightError::Tonic(status)) => Err(*status),
        Err(other) => panic!("{other}"),
    }
}

fn sender_metadata(sender_attempt: i64, end: i64) -> String {
    format!(
        "{{\"run_id\":\"{RUN}\",\"rank\":0,\"min_step\":null,\"max_step\":null,\"end_byte_offset\":{end},\"sender_attempt\":{sender_attempt}}}"
    )
}

#[tokio::test]
async fn w2_a_claim_whose_order_cannot_be_stored_is_refused_and_leaves_nothing_behind() {
    use std::sync::atomic::Ordering;
    let store = TestStore::new();
    store.knobs.fail_order_puts.store(1, Ordering::SeqCst);
    let server = start_on(store.clone(), watch_config(60_000), None).await;
    let refused = beat_attempt(&server, 7).await.unwrap_err();
    assert_eq!(refused.code(), Code::Unavailable, "{refused:?}");
    assert!(
        !server.ingest.watchdog_statuses().contains_key(RUN),
        "a refused beat places nothing and leaves no rank"
    );
    // The sender's next beat goes through: the order is stored, then the attempt owns the rank.
    beat_attempt(&server, 7).await.unwrap();
    assert_eq!(server.ingest.watchdog_statuses()[RUN]["ranks"][0]["attempt"], 7);
    assert_eq!(store.knobs.order_puts.load(Ordering::SeqCst), 2);
    // A batch that would place a new attempt is refused the same way, and its rows are not taken.
    store.knobs.fail_order_puts.store(1, Ordering::SeqCst);
    let mut put = open_attempts(&server).await;
    put.send_with_metadata(attempt_batch(&rows(9, 0..5)), sender_metadata(9, 100))
        .await;
    assert_eq!(put.ack().await, Err(Code::Unavailable));
    assert_eq!(server.ingest.buffered_bytes(), 0);
    assert_eq!(server.ingest.watchdog_statuses()[RUN]["ranks"][0]["attempt"], 7);
}

#[tokio::test]
async fn w2_an_earlier_attempts_stream_that_ends_cleanly_after_a_new_claim_does_not_finish_the_rank() {
    // RS01's open case: attempt 1's stream is open when attempt 2's first beat comes, then it
    // closes cleanly. Until Nov 19, 2026 the rank read finished.
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        flush_steps: 1,
        ..watch_config(60_000)
    };
    let server = start(dir.path(), config, None).await;
    beat_attempt(&server, 1).await.unwrap();
    let mut put = open_attempts(&server).await;
    put.send_with_metadata(attempt_batch(&rows(1, 0..10)), sender_metadata(1, 100))
        .await;
    assert_eq!(put.ack().await, Ok(100));
    beat_attempt(&server, 2).await.unwrap();
    assert_eq!(put.finish().await, Vec::<i64>::new());
    let mut entry = serde_json::Value::Null;
    until("the earlier stream's end to be seen", || {
        entry = server.ingest.watchdog_statuses()[RUN]["ranks"][0].clone();
        entry["stream"] != "open"
    })
    .await;
    assert_eq!(
        (
            entry["attempt"].as_i64(),
            entry["state"].as_str(),
            entry["last_step"].clone()
        ),
        (Some(2), Some("reconnecting"), serde_json::Value::Null),
        "{entry}"
    );
    // A late row of attempt 1 is stored and counted, and not progress.
    let mut late = open_attempts(&server).await;
    late.send_with_metadata(attempt_batch(&rows(1, 10..11)), sender_metadata(1, 200))
        .await;
    assert_eq!(late.ack().await, Ok(200));
    let entry = &server.ingest.watchdog_statuses()[RUN]["ranks"][0];
    assert_eq!(
        (entry["attempt"].as_i64(), entry["superseded_rows"].as_i64()),
        (Some(2), Some(1)),
        "{entry}"
    );
    let order: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.path().join("runs").join(RUN).join("rank=0").join("attempts.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(order["attempts"][0]["attempt"], 1);
    assert_eq!(order["attempts"][1]["attempt"], 2);
}

#[tokio::test]
async fn w2_a_new_attempt_whose_rows_beat_its_first_heartbeat_owns_the_rank_with_a_sender_that_names_none() {
    // Every SDK before Nov 19, 2026 names no `sender_attempt`. Attempt 1 is claimed and steps; the
    // job starts again as attempt 2, whose rows reach the server before any beat naming it.
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        flush_steps: 1,
        ..watch_config(60_000)
    };
    let server = start(dir.path(), config, None).await;
    beat_attempt(&server, 1).await.unwrap();
    let mut put = open_attempts(&server).await;
    put.send(attempt_batch(&rows(1, 0..10)), 100).await;
    assert_eq!(put.ack().await, Ok(100));
    put.send(attempt_batch(&rows(2, 5..8)), 200).await;
    assert_eq!(put.ack().await, Ok(200));
    beat_attempt(&server, 2).await.unwrap();
    let entry = &server.ingest.watchdog_statuses()[RUN]["ranks"][0];
    assert_eq!(
        (
            entry["attempt"].as_i64(),
            entry["last_step"].as_i64(),
            entry["state"].as_str()
        ),
        (Some(2), Some(7), Some("active")),
        "{entry}"
    );
}

// --- Lane X6 (Nov 19, 2026): the server's watchdog and ingest ----------------------------------

/// `attempt_schema()` with every key column nullable, as a sender other than the SDK may send it.
fn nullable_key_schema() -> Arc<Schema> {
    let fields: Vec<Field> = attempt_schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone().with_nullable(true))
        .collect();
    Arc::new(Schema::new(fields))
}

/// Rows of rank 0 in `nullable_key_schema()`: `(run_id, rank, attempt, step)`, any of them null.
#[allow(clippy::type_complexity)]
fn nullable_key_batch(rows: &[(Option<&str>, Option<i32>, Option<i64>, Option<i64>)]) -> RecordBatch {
    let n = rows.len();
    RecordBatch::try_new(
        nullable_key_schema(),
        vec![
            Arc::new(Int32Array::from(vec![1; n])),
            Arc::new(StringArray::from(rows.iter().map(|row| row.0).collect::<Vec<_>>())),
            Arc::new(Int32Array::from(rows.iter().map(|row| row.1).collect::<Vec<_>>())),
            Arc::new(Int64Array::from(rows.iter().map(|row| row.2).collect::<Vec<_>>())),
            Arc::new(Int64Array::from(rows.iter().map(|row| row.3).collect::<Vec<_>>())),
            Arc::new(Float64Array::from(vec![0.5; n])),
            Arc::new(StringArray::from(vec!["{}"; n])),
        ],
    )
    .unwrap()
}

/// RS10, live half. A row whose run, rank, step or attempt is null is dropped and counted by the
/// key, and the other rows of its batch are stored and acknowledged: the stream goes on. Until
/// Nov 19, 2026 the whole batch was refused with `INVALID_ARGUMENT`, which ended the stream, and
/// the sender, which sends the same rows again from its offset, could store nothing more for the
/// rank. A column that is missing or of another type is still refused: no row of it can be read.
#[tokio::test]
async fn a_row_with_a_null_key_is_dropped_and_counted_and_the_rest_of_its_batch_is_stored() {
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        flush_steps: 1,
        ..manual()
    };
    let server = start(dir.path(), config, None).await;
    let mut put = open_with(&server.address, RUN, 0, None, nullable_key_schema()).await;
    let good = |step: i64| (Some(RUN), Some(0), Some(1), Some(step));
    put.send(
        nullable_key_batch(&[
            good(0),
            good(1),
            (Some(RUN), Some(0), Some(1), None), // no step
            good(3),
            (None, Some(0), Some(1), Some(4)), // no run
            good(5),
            (Some(RUN), None, Some(1), Some(6)), // no rank
            (Some(RUN), Some(0), None, Some(7)), // no attempt
            (None, Some(0), Some(1), None),      // no run and no step: counted once, by the run
            good(9),
        ]),
        100,
    )
    .await;
    assert_eq!(put.ack().await, Ok(100), "the batch was refused");
    // A batch whose every row is dropped is acknowledged, so its sender does not send it forever.
    put.send(nullable_key_batch(&[(Some(RUN), Some(0), Some(1), None)]), 200)
        .await;
    assert_eq!(put.ack().await, Ok(200));
    // The stream goes on.
    put.send(nullable_key_batch(&[good(10), good(11)]), 300).await;
    assert_eq!(put.ack().await, Ok(300));
    put.finish().await;
    assert_eq!(stored_steps(dir.path())[&0], vec![0, 1, 3, 5, 9, 10, 11]);
    assert_eq!(
        server.ingest.dropped_rows(),
        BTreeMap::from([
            ("attempt".to_string(), 1),
            ("rank".to_string(), 1),
            ("run_id".to_string(), 2),
            ("step".to_string(), 2),
        ])
    );
    // A key column of another type is refused, as before, naming the column.
    let mut put = open_with(&server.address, RUN, 0, None, put_schema_of_mistyped_attempt()).await;
    let mistyped = RecordBatch::try_new(
        put_schema_of_mistyped_attempt(),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(StringArray::from(vec![RUN])),
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(StringArray::from(vec!["1"])),
            Arc::new(Int64Array::from(vec![20])),
        ],
    )
    .unwrap();
    // From the sender's offset, 300.
    put.at = 300;
    put.send(mistyped, 400).await;
    // RS10's transport (DETECTOR_RULES_CONTRACT.md part 8): the refused bytes are named first.
    let refusal = tokio::time::timeout(Duration::from_secs(20), put.acks.next())
        .await
        .expect("no reply")
        .expect("a reply")
        .expect("the refusal before the status");
    let refusal: serde_json::Value = serde_json::from_slice(&refusal.app_metadata).unwrap();
    assert_eq!(
        refusal["refused"],
        serde_json::json!({"start_byte_offset": 300, "end_byte_offset": 400, "column": "attempt"})
    );
    assert_eq!(put.ack().await, Err(Code::InvalidArgument));
    assert_eq!(stored_steps(dir.path())[&0], vec![0, 1, 3, 5, 9, 10, 11]);
}

/// The key columns, with `attempt` as text.
fn put_schema_of_mistyped_attempt() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("schema_version", DataType::Int32, false),
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Utf8, false),
        Field::new("step", DataType::Int64, false),
    ]))
}

// --- Lane Y4 (Nov 20, 2026): dropped rows in the status, a report whose write failed -----------

/// One batch of `run_id` rank 0 in `nullable_key_schema()`, with its own `app_metadata`.
async fn send_for(put: &mut Put, run_id: &str, batch: RecordBatch, end_byte_offset: i64) {
    let metadata = format!(
        "{{\"run_id\":\"{run_id}\",\"rank\":0,\"min_step\":null,\"max_step\":null,\"end_byte_offset\":{end_byte_offset}}}"
    );
    put.send_with_metadata(batch, metadata).await;
}

/// Rank 0's `(dropped_rows, dropped_row_keys)` in the `watchdog.json` of `run_id`.
fn dropped_in(root: &Path, run_id: &str) -> (serde_json::Value, serde_json::Value) {
    let status = json_file(&root.join("runs").join(run_id).join("watchdog.json"));
    let rank = &status["ranks"][0];
    assert_eq!(rank["rank"], 0, "{status}");
    (rank["dropped_rows"].clone(), rank["dropped_row_keys"].clone())
}

/// RS10's open part. The rows live ingest drops for a null key are counted in the rank's entry of
/// its own run's `watchdog.json`, by the key, and the count survives a restart. Two runs at once:
/// a drop in one changes only that run's count. Until Nov 20, 2026 the count reached only stderr.
#[tokio::test]
async fn rows_dropped_for_a_null_key_are_counted_in_their_own_runs_status() {
    let dir = tempfile::tempdir().unwrap();
    let config = IngestConfig {
        flush_steps: 1,
        ..manual()
    };
    let other = "run-b";
    let server = start(dir.path(), config.clone(), None).await;
    let mut a = open_with(&server.address, RUN, 0, None, nullable_key_schema()).await;
    let mut b = open_with(&server.address, other, 0, None, nullable_key_schema()).await;
    let row = |run: &'static str, step: i64| (Some(run), Some(0), Some(1), Some(step));
    send_for(
        &mut a,
        RUN,
        nullable_key_batch(&[
            row(RUN, 0),
            (Some(RUN), Some(0), Some(1), None), // no step
            (None, Some(0), Some(1), Some(2)),   // no run
            (Some(RUN), Some(0), Some(1), None), // no step
            row(RUN, 4),
        ]),
        100,
    )
    .await;
    assert_eq!(a.ack().await, Ok(100));
    send_for(&mut b, other, nullable_key_batch(&[row(other, 0), row(other, 1)]), 100).await;
    assert_eq!(b.ack().await, Ok(100));
    server.ingest.write_watchdog().await;
    assert_eq!(
        dropped_in(dir.path(), RUN),
        (serde_json::json!(3), serde_json::json!({"run_id": 1, "step": 2}))
    );
    // A run that dropped nothing shows no count: its status is as before.
    assert_eq!(
        dropped_in(dir.path(), other),
        (serde_json::Value::Null, serde_json::Value::Null)
    );

    // A drop in the other run: only that run's count changes, and the status is written again
    // for it at once (the count is part of what makes a status new).
    send_for(
        &mut b,
        other,
        nullable_key_batch(&[(Some(other), None, Some(1), Some(2)), row(other, 3)]),
        200,
    )
    .await;
    assert_eq!(b.ack().await, Ok(200));
    server.ingest.write_watchdog().await;
    assert_eq!(
        dropped_in(dir.path(), other),
        (serde_json::json!(1), serde_json::json!({"rank": 1}))
    );
    assert_eq!(
        dropped_in(dir.path(), RUN),
        (serde_json::json!(3), serde_json::json!({"run_id": 1, "step": 2}))
    );

    // A restarted server takes the counts up from the status it reads.
    a.finish().await;
    b.finish().await;
    drop(server);
    let new = start(dir.path(), config, None).await;
    assert_eq!(new.ingest.restore_watchdog().await.unwrap(), 2);
    let statuses = new.ingest.watchdog_statuses();
    assert_eq!(statuses[RUN]["ranks"][0]["dropped_rows"], 3, "{}", statuses[RUN]);
    assert_eq!(
        statuses[RUN]["ranks"][0]["dropped_row_keys"],
        serde_json::json!({"run_id": 1, "step": 2})
    );
    assert_eq!(statuses[other]["ranks"][0]["dropped_rows"], 1, "{}", statuses[other]);
}

/// RS10's stderr line. Each rank of each run has its own limit on the dropped-row line: a second
/// rank that drops rows inside the first rank's 10 s gets a line of its own. Until Nov 20, 2026 one
/// limit served every rank, and the second rank's drop showed only in a later line's total, if a
/// later line came.
#[cfg(unix)]
#[tokio::test]
async fn each_rank_gets_its_own_dropped_row_line_on_stderr() {
    use std::io::{BufRead, BufReader, Read};
    let dir = tempfile::tempdir().unwrap();
    // A state folder of the test's own: no catalog in the user's state folder.
    let state_home = tempfile::tempdir().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensorquill-server"))
        .env("XDG_STATE_HOME", state_home.path())
        .args(["--listen", "127.0.0.1:0", "--watchdog-seconds", "0"])
        .arg("--store")
        .arg(dir.path())
        .env_remove("TENSORQUILL_TOKEN")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    let address = line
        .trim()
        .strip_prefix("tensorquill-server listening on ")
        .unwrap_or_else(|| panic!("{line}"))
        .to_string();
    let address = format!("http://{address}");
    // Both batches are sent before either is acknowledged, which the binary does at its timed
    // flush (10 s), so the two drops come well inside one interval.
    let mut puts = Vec::new();
    for rank in [0, 1] {
        let mut put = open_with(&address, RUN, rank, None, nullable_key_schema()).await;
        put.send(
            nullable_key_batch(&[
                (Some(RUN), Some(rank), Some(1), Some(0)),
                (Some(RUN), Some(rank), Some(1), None),
            ]),
            10,
        )
        .await;
        puts.push(put);
    }
    for (rank, mut put) in puts.into_iter().enumerate() {
        assert_eq!(put.ack().await, Ok(10), "rank {rank}");
        put.finish().await;
    }
    let _ = child.kill();
    let _ = child.wait();
    let mut stderr = String::new();
    child.stderr.take().unwrap().read_to_string(&mut stderr).unwrap();
    for rank in [0, 1] {
        assert!(
            stderr.contains(&format!(
                "{RUN} rank {rank}: dropped rows that cannot be stored: 1 with a null step"
            )),
            "no line for rank {rank}: {stderr}"
        );
    }
}
