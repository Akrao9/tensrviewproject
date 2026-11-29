//! The end message on today's stream (section 9), and a newer attempt over an older attempt's end.

use super::*;

// --- protocol 5's rows, as the SDK's sender sends them -------------------------------------------

/// `messages` with metadata given as bytes, which need not be UTF-8.
fn messages_raw(run: &str, batch: RecordBatch, metadata: &[u8], first: bool) -> Vec<FlightData> {
    let mut encoded = messages(run, batch, "{}", first);
    for message in encoded.iter_mut().skip(usize::from(first)) {
        message.app_metadata = metadata.to_vec().into();
    }
    encoded
}

// --- a server in this process ---------------------------------------------------------------------

/// The keys this lane adds to a rank's entry: none of them is written for a stream from a sender older than
/// the end message, so its entry is as before.
const NEW_KEYS: [&str; 5] = [
    "ended",
    "liveness",
    "liveness_reason",
    "lines_skipped",
    "lines_left_out",
];

// --- section 9: the end message on today's stream ---------------------------------------------------

/// One `end_*` case's stream: rows 0 to 2 (none for `rows: 0`), then the end batch when the case has one,
/// then a clean close, or a batch the server refuses (another run's) for a close in an error.
async fn send_case(server: &Server, run: &str, stream: &Value) -> (Vec<i64>, Option<tonic::Status>) {
    let declared = stream["end_version"] == true;
    let rows = stream["rows"].as_i64().unwrap_or(3);
    let mut all = Vec::new();
    let mut first = true;
    let mut end = 0;
    if rows > 0 {
        end = 10 * rows;
        let steps = 0..rows;
        let text = metadata(run, &steps, end, declared, None);
        all.extend(messages(run, batch(run, steps), &text, first));
        first = false;
    }
    if let Some(rank_end) = stream["rank_end"].as_object() {
        let text = metadata(run, &(0..0), end, declared, Some(&Value::Object(rank_end.clone())));
        all.extend(messages(run, batch(run, 0..0), &text, first));
        first = false;
    }
    if stream["close"] == "error" {
        let text = metadata("another-run", &(rows..rows + 1), end + 10, declared, None);
        all.extend(messages(run, batch(run, rows..rows + 1), &text, first));
    }
    put(&server.address, all).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_end_case_reads_as_the_case_says_on_a_stream() {
    for case in cases("end_message") {
        let name = case["name"].as_str().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let server = start(dir.path(), config()).await;
        let run = format!("fr4-{}", name.replace('_', "-"));
        let (acks, ended) = send_case(&server, &run, &case["stream"]).await;
        let expect = &case["expect"];
        if case["stream"]["close"] == "error" {
            assert_eq!(
                ended.as_ref().map(|status| status.code()),
                Some(tonic::Code::InvalidArgument),
                "{name}"
            );
        } else {
            assert!(ended.is_none(), "{name}: the call ended with {ended:?}");
            assert!(!acks.is_empty(), "{name}: nothing acknowledged");
        }
        let got = entry(&server, &run);
        assert_eq!(got["state"], expect["state"], "{name}: {got}");
        match expect.get("ended") {
            Some(ended) => assert_eq!(&got["ended"], ended, "{name}: {got}"),
            None => assert!(got.get("ended").is_none(), "{name}: {got}"),
        }
        if let Some(then) = expect.get("then") {
            // As a dropped stream: `lost` once the floor has passed, `ended` kept.
            tokio::time::sleep(FLOOR + Duration::from_millis(100)).await;
            let later = entry(&server, &run);
            assert_eq!(&later["state"], then, "{name}: {later}");
            assert_eq!(later.get("ended"), expect.get("ended"), "{name}: {later}");
            assert_eq!(later["stream"], "dropped", "{name}: {later}");
        }
        if let Some(stopped) = expect["ended"]
            .as_object()
            .filter(|end| end["state"] == "capture_stopped")
        {
            // The stop is the rank's, as a heartbeat's would be: reason and step in `capture_stopped`, and the
            // run reads `capture_stopped`.
            assert_eq!(got["capture_stopped"]["reason"], stopped["reason"], "{name}: {got}");
            assert_eq!(got["capture_stopped"]["step"], stopped["step"], "{name}: {got}");
            assert_eq!(
                server.ingest.watchdog_statuses()[&run]["summary"],
                "capture_stopped",
                "{name}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_from_an_older_sender_reads_as_before_with_no_new_key() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let run = "fr4-older";
    let text = metadata(run, &(0..3), 30, false, None);
    let (acks, ended) = put(&server.address, messages(run, batch(run, 0..3), &text, true)).await;
    assert!(ended.is_none());
    assert_eq!(acks, [30]);
    let got = entry(&server, run);
    assert_eq!(got["state"], "finished");
    assert_eq!(got["stream"], "finished");
    for key in NEW_KEYS {
        assert!(got.get(key).is_none(), "{key} in {got}");
    }
    let status = &server.ingest.watchdog_statuses()[run];
    assert_eq!(status["summary"], "finished");
    // A rank_end on a stream that never declared the version is still that rank's end.
    let run = "fr4-undeclared-end";
    let closed = json!({"state": "closed", "outcome": "closed"});
    let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, false, None), true);
    all.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 30, false, Some(&closed)),
        false,
    ));
    let (_, ended) = put(&server.address, all).await;
    assert!(ended.is_none());
    assert_eq!(entry(&server, run)["ended"], closed);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_batch_after_rows_is_acknowledged_to_the_rows_end_and_stores_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let run = "fr4-end-after-rows";
    let closed = json!({"state": "closed", "outcome": "closed"});
    let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
    all.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 30, true, Some(&closed)),
        false,
    ));
    let (acks, ended) = put(&server.address, all).await;
    assert!(ended.is_none(), "{ended:?}");
    assert_eq!(acks.last(), Some(&30), "{acks:?}");
    assert!(acks.iter().all(|offset| *offset == 30), "{acks:?}");
    assert_eq!(stored_steps(dir.path(), run), [0, 1, 2]);
    assert_eq!(entry(&server, run)["state"], "finished");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_is_cleared_when_a_stream_of_the_rank_opens_again() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let run = "fr4-reopened";
    let stopped = json!({"state": "capture_stopped", "reason": "sink_error", "step": 2});
    let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
    all.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 30, true, Some(&stopped)),
        false,
    ));
    let (_, ended) = put(&server.address, all).await;
    assert!(ended.is_none());
    assert_eq!(entry(&server, run)["ended"], stopped);
    // The same attempt's sender opens its stream again and closes it cleanly with its own end.
    let closed = json!({"state": "closed", "outcome": "closed"});
    let mut again = messages(run, batch(run, 3..5), &metadata(run, &(3..5), 50, true, None), true);
    again.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 50, true, Some(&closed)),
        false,
    ));
    let (_, ended) = put(&server.address, again).await;
    assert!(ended.is_none());
    let got = entry(&server, run);
    assert_eq!(got["ended"], closed, "{got}");
    // The stop stays with the attempt (a session never resumes capture), so the rank still reads it.
    assert_eq!(got["state"], "capture_stopped", "{got}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_that_cannot_be_read_is_no_end() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let deep = format!("{}{}", "[".repeat(300), "]".repeat(300));
    for (name, rank_end) in [
        ("fr4-end-a-word", "\"closed\"".to_string()),
        ("fr4-end-no-state", json!({"outcome": "closed"}).to_string()),
        ("fr4-end-unknown-state", json!({"state": "vanished"}).to_string()),
        // Nested past serde_json's limit of 128 levels: an unknown key so nested is taken by the base, so it
        // is taken here, and is no end.
        ("fr4-end-deep", deep.clone()),
        (
            "fr4-end-deep-state",
            format!("{{\"state\": {deep}, \"reason\": {deep}}}"),
        ),
    ] {
        let mut all = messages(name, batch(name, 0..3), &metadata(name, &(0..3), 30, true, None), true);
        let text = metadata(name, &(0..0), 30, true, None);
        let text = format!("{}, \"rank_end\": {rank_end}}}", &text[..text.len() - 1]);
        all.extend(messages(name, batch(name, 0..0), &text, false));
        let (acks, ended) = put(&server.address, all).await;
        // Taken as any batch is: the metadata's other keys are read, and the stream is answered.
        assert!(ended.is_none(), "{name}: {ended:?}");
        assert_eq!(acks.last(), Some(&30), "{name}");
        let got = entry(&server, name);
        assert_eq!(got["state"], "reconnecting", "{name}: {got}");
        assert_eq!(
            got["ended"],
            json!({"state": "without_notice", "seen": "clean_close_without_end"}),
            "{name}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_version_of_any_value_but_null_declares_the_end_message() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let deep = format!("{}{}", "[".repeat(300), "]".repeat(300));
    for (name, version, declared) in [
        ("fr4-version-two", "2".to_string(), true),
        ("fr4-version-word", "\"one\"".to_string(), true),
        ("fr4-version-deep", deep, true),
        ("fr4-version-null", "null".to_string(), false),
    ] {
        let text = metadata(name, &(0..3), 30, false, None);
        let text = format!("{}, \"end_version\": {version}}}", &text[..text.len() - 1]);
        let (acks, ended) = put(&server.address, messages(name, batch(name, 0..3), &text, true)).await;
        assert!(ended.is_none(), "{name}: {ended:?}");
        assert_eq!(acks, [30], "{name}");
        let got = entry(&server, name);
        if declared {
            assert_eq!(got["state"], "reconnecting", "{name}: {got}");
            assert_eq!(got["ended"]["state"], "without_notice", "{name}: {got}");
        } else {
            assert_eq!(got["state"], "finished", "{name}: {got}");
            assert!(got.get("ended").is_none(), "{name}: {got}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_keeps_its_bounds_whatever_the_sender_wrote() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let run = "fr4-long-words";
    let long = "x".repeat(5000);
    let rank_end = json!({"state": "capture_stopped", "reason": long, "step": -4, "extra": {"a": [1, 2, 3]}});
    let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
    all.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 30, true, Some(&rank_end)),
        false,
    ));
    let (_, ended) = put(&server.address, all).await;
    assert!(ended.is_none());
    let got = entry(&server, run);
    assert_eq!(got["state"], "capture_stopped");
    // The reason cut as a heartbeat's is, a step that names no step written null, no other key kept.
    assert_eq!(
        got["ended"],
        json!({"state": "capture_stopped", "reason": "x".repeat(40), "step": null})
    );
    let run = "fr4-long-exception";
    let rank_end = json!({"state": "closed", "outcome": "raised", "exception": "E".repeat(500)});
    let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
    all.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 30, true, Some(&rank_end)),
        false,
    ));
    let (_, ended) = put(&server.address, all).await;
    assert!(ended.is_none());
    let got = entry(&server, run);
    assert_eq!(got["state"], "finished");
    assert_eq!(
        got["ended"],
        json!({"state": "closed", "outcome": "raised", "exception": "E".repeat(100)})
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_is_written_in_the_status_file_and_kept_over_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let old = start(
        dir.path(),
        IngestConfig {
            watchdog_interval: Duration::from_secs(10),
            ..config()
        },
    )
    .await;
    let run = "fr4-restart";
    let closed = json!({"state": "closed", "outcome": "raised", "exception": "RuntimeError"});
    let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
    all.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 30, true, Some(&closed)),
        false,
    ));
    let (_, ended) = put(&old.address, all).await;
    assert!(ended.is_none());
    // A second rank with its stream open, so the run is not finished and a restarted server takes it up.
    let descriptor = FlightDescriptor::new_path(vec!["runs".into(), run.into(), "rank=1".into()]);
    let one = {
        let text = json!({"schema_version": 2, "run_id": run, "rank": 1, "min_step": 0, "max_step": 0,
                          "end_byte_offset": 10, "sender_attempt": ATTEMPT})
        .to_string();
        let row = json!({"schema_version": 2, "run_id": run, "rank": 1, "attempt": ATTEMPT, "step": 0,
                         "ts": 0.0, "grad_norm": 1.0, "record_version": 1});
        let mut reader = arrow::json::ReaderBuilder::new(schema())
            .build(Cursor::new(format!("{row}\n")))
            .unwrap();
        let rows = reader.next().unwrap().unwrap();
        let mut encoded: Vec<FlightData> = FlightDataEncoderBuilder::new()
            .with_flight_descriptor(Some(descriptor))
            .build(futures::stream::iter([Ok(rows)]))
            .try_collect()
            .await
            .unwrap();
        for message in encoded.iter_mut().skip(1) {
            message.app_metadata = text.clone().into();
        }
        encoded
    };
    let (sender, outgoing) = mpsc::unbounded_channel::<Result<FlightData, FlightError>>();
    for message in one {
        sender.send(Ok(message)).unwrap();
    }
    let channel = Channel::from_shared(old.address.clone())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut flight = FlightClient::new(channel);
    let mut acks = flight.do_put(UnboundedReceiverStream::new(outgoing)).await.unwrap();
    let _ = tokio::time::timeout(BOUND, acks.next())
        .await
        .expect("no acknowledgement");
    old.ingest.write_watchdog().await;
    let written: Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("runs").join(run).join("watchdog.json")).unwrap())
            .unwrap();
    assert_eq!(written["ranks"][0]["ended"], closed, "{written}");
    assert_eq!(written["ranks"][0]["state"], "finished");
    drop(sender);
    drop(old);

    let new = start(dir.path(), config()).await;
    assert_eq!(new.ingest.restore_watchdog().await.unwrap(), 1);
    let got = entry(&new, run);
    assert_eq!(got["state"], "finished", "{got}");
    assert_eq!(got["ended"], closed, "{got}");
}

// --- round 2 of the lane's review ------------------------------------------------------------------------

/// Item 8 a: an end that arrived on a stream that then ends in an error is no end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_followed_by_a_stream_error_is_no_end() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    for (run, rank_end) in [
        ("fr4-end-then-error", json!({"state": "closed", "outcome": "closed"})),
        (
            "fr4-stop-then-error",
            json!({"state": "capture_stopped", "reason": "sink_error", "step": 2}),
        ),
    ] {
        let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
        all.extend(messages(
            run,
            batch(run, 0..0),
            &metadata(run, &(0..0), 30, true, Some(&rank_end)),
            false,
        ));
        let stream = open_stream(&server.address, all, 2).await;
        stream.fail(run).await;
        until("the stream's end", || entry(&server, run)["stream"] == "dropped").await;
        let got = entry(&server, run);
        assert_eq!(got["state"], "reconnecting", "{run}: {got}");
        assert!(got.get("ended").is_none(), "{run}: {got}");
        assert!(got.get("capture_stopped").is_none(), "{run}: {got}");
        until("the rank lost", || entry(&server, run)["state"] == "lost").await;
    }
}

/// Item 2: no value of either end key refuses a batch the base took: the rows are stored and
/// acknowledged as on the base. An `end_version` that cannot be read declares the end message (the key is
/// there, and only a sender of the end message writes it); a `rank_end` that cannot be read is no end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_value_of_the_end_keys_refuses_a_batch_the_base_took() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let digits = format!("1{}", "0".repeat(399));
    // A lone surrogate escape: a backslash, then "ud800".
    let surrogate = format!("{}{}", "\\", "ud800");
    let values: Vec<(&str, Vec<u8>)> = vec![
        ("lone-surrogate", format!("\"{surrogate}\"").into_bytes()),
        ("lone-surrogate-key", format!("{{\"{surrogate}\": 1}}").into_bytes()),
        ("invalid-utf8", b"\"\xff\xfe\"".to_vec()),
        ("past-the-float-range", b"1e999".to_vec()),
        ("four-hundred-digits", digits.clone().into_bytes()),
    ];
    // end_version: each value on the rows' batch, and the key twice.
    let mut cases: Vec<(String, Vec<u8>)> = values
        .iter()
        .map(|(name, value)| {
            (
                format!("fr4-version-{name}"),
                [b", \"end_version\": ".to_vec(), value.clone()].concat(),
            )
        })
        .collect();
    cases.push((
        "fr4-version-twice".to_string(),
        b", \"end_version\": 1, \"end_version\": 1".to_vec(),
    ));
    for (run, extra) in &cases {
        let base = metadata(run, &(0..3), 30, false, None);
        let text = [base.as_bytes()[..base.len() - 1].to_vec(), extra.clone(), b"}".to_vec()].concat();
        let (acks, ended) = put(&server.address, messages_raw(run, batch(run, 0..3), &text, true)).await;
        assert!(ended.is_none(), "{run}: refused {ended:?}");
        assert_eq!(acks, [30], "{run}");
        assert_eq!(stored_steps(dir.path(), run), [0, 1, 2], "{run}");
        let got = entry(&server, run);
        assert_eq!(got["state"], "reconnecting", "{run}: {got}");
        assert_eq!(got["ended"]["state"], "without_notice", "{run}: {got}");
    }
    // rank_end: each value where an end keeps it (a word, a key, a step), and the key twice.
    let mut ends: Vec<(String, Vec<u8>)> = Vec::new();
    for (name, value) in &values {
        let in_place = if name.contains("key") {
            [
                b"{\"state\": \"closed\", ".to_vec(),
                value[1..value.len() - 1].to_vec(),
                b"}".to_vec(),
            ]
            .concat()
        } else if value.first() == Some(&b'"') {
            [
                b"{\"state\": \"closed\", \"outcome\": ".to_vec(),
                value.clone(),
                b"}".to_vec(),
            ]
            .concat()
        } else {
            [
                b"{\"state\": \"capture_stopped\", \"reason\": \"sink_error\", \"step\": ".to_vec(),
                value.clone(),
                b"}".to_vec(),
            ]
            .concat()
        };
        ends.push((
            format!("fr4-end-{name}"),
            [b", \"rank_end\": ".to_vec(), in_place].concat(),
        ));
    }
    ends.push((
        "fr4-end-twice".to_string(),
        b", \"rank_end\": {\"state\": \"closed\", \"outcome\": \"closed\"}, \"rank_end\": {\"state\": \"closed\", \"outcome\": \"closed\"}"
            .to_vec(),
    ));
    for (run, extra) in &ends {
        let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
        let base = metadata(run, &(0..0), 30, true, None);
        let text = [base.as_bytes()[..base.len() - 1].to_vec(), extra.clone(), b"}".to_vec()].concat();
        all.extend(messages_raw(run, batch(run, 0..0), &text, false));
        let (acks, ended) = put(&server.address, all).await;
        assert!(ended.is_none(), "{run}: refused {ended:?}");
        assert_eq!(acks.last(), Some(&30), "{run}");
        assert_eq!(stored_steps(dir.path(), run), [0, 1, 2], "{run}");
        let got = entry(&server, run);
        assert_eq!(got["state"], "reconnecting", "{run}: {got}");
        assert_eq!(got["ended"]["state"], "without_notice", "{run}: {got}");
    }
}

/// Item 5: an end that arrived on a stream whose input ended without error is the rank's end for its
/// attempt; an older connection of the rank that is still counted and then ends in an error does not
/// unsay it. Both orders, closed and capture stopped.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_end_is_kept_when_an_older_connection_of_the_rank_errors_after_it() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    for (name, rank_end, state) in [
        ("closed", json!({"state": "closed", "outcome": "closed"}), "finished"),
        (
            "stopped",
            json!({"state": "capture_stopped", "reason": "sink_error", "step": 4}),
            "capture_stopped",
        ),
    ] {
        for older_fails_first in [false, true] {
            let run = format!("fr4-two-connections-{name}-{older_fails_first}");
            let run = run.as_str();
            let older = open_stream(
                &server.address,
                messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true),
                1,
            )
            .await;
            if older_fails_first {
                older.fail(run).await;
                let mut newer = messages(run, batch(run, 3..5), &metadata(run, &(3..5), 50, true, None), true);
                newer.extend(messages(
                    run,
                    batch(run, 0..0),
                    &metadata(run, &(0..0), 50, true, Some(&rank_end)),
                    false,
                ));
                let (_, ended) = put(&server.address, newer).await;
                assert!(ended.is_none());
            } else {
                let mut newer = messages(run, batch(run, 3..5), &metadata(run, &(3..5), 50, true, None), true);
                newer.extend(messages(
                    run,
                    batch(run, 0..0),
                    &metadata(run, &(0..0), 50, true, Some(&rank_end)),
                    false,
                ));
                let (_, ended) = put(&server.address, newer).await;
                assert!(ended.is_none());
                older.fail(run).await;
                until("the older connection's end", || entry(&server, run)["stream"] != "open").await;
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            let got = entry(&server, run);
            assert_eq!(got["state"], state, "{run}: {got}");
            assert_eq!(got["ended"], rank_end, "{run}: {got}");
            assert_eq!(got["stream"], "finished", "{run}: {got}");
            tokio::time::sleep(FLOOR + Duration::from_millis(200)).await;
            assert_eq!(entry(&server, run)["state"], state, "{run}, after the floor");
        }
    }
}

/// Item 1, through the watchdog's own calls on the cases' clock: every way a newer attempt comes to own
/// the rank leaves the older attempt's end, and the rank is judged anew (a killed newer attempt reads
/// `lost`, F7).
#[test]
fn every_way_a_newer_attempt_takes_the_rank_leaves_the_older_attempt_s_end() {
    let key = folder_key();
    let newer = ATTEMPT + 1;
    let ended_by_the_folder = |t0: Instant| {
        let dog = Watchdog::new(WatchdogConfig::default());
        dog.batch(&key, ATTEMPT, Some(9), None, t0);
        dog.folder_beat(&key, &folder_beat(1, 10, 15.0), t0);
        let stopped = RankEnd::capture_stopped("sink_error", Some(9));
        assert!(dog.folder_end(&key, Some(stopped), Some(ATTEMPT), at(t0, 1.0)));
        assert_eq!(folder_entry(&dog, at(t0, 1.0))["state"], "capture_stopped");
        dog
    };
    let t0 = Instant::now();
    // Rows of the newer attempt, before its beat is looked at.
    let dog = ended_by_the_folder(t0);
    dog.batch(&key, newer, Some(0), None, at(t0, 100.0));
    let got = folder_entry(&dog, at(t0, 100.0));
    assert_eq!(got["attempt"], newer, "{got}");
    assert!(
        got.get("ended").is_none() && got.get("capture_stopped").is_none(),
        "{got}"
    );
    assert!(
        !["finished", "capture_stopped"].contains(&got["state"].as_str().unwrap()),
        "{got}"
    );
    // Its beat, then nothing more: it is killed.
    let mut beat = folder_beat(1, 0, 15.0);
    beat.attempt = Some(newer);
    dog.folder_beat(&key, &beat, at(t0, 101.0));
    assert_eq!(folder_entry(&dog, at(t0, 101.0))["stream"], "open");
    assert_eq!(folder_entry(&dog, at(t0, 101.0 + 45.0 + 300.1))["state"], "lost");
    assert_eq!(folder_entry(&dog, at(t0, 5_000.0))["state"], "lost");
    // Rows of the newer attempt and no beat of it ever: reconnecting, then lost, never the old end.
    let dog = ended_by_the_folder(t0);
    dog.batch(&key, newer, Some(0), None, at(t0, 100.0));
    assert_eq!(folder_entry(&dog, at(t0, 100.0 + 45.0 + 300.1))["state"], "lost");
    // Its beat first.
    let dog = ended_by_the_folder(t0);
    dog.folder_beat(&key, &beat, at(t0, 100.0));
    let got = folder_entry(&dog, at(t0, 100.0));
    assert!(
        got.get("ended").is_none() && got.get("capture_stopped").is_none(),
        "{got}"
    );
    assert_eq!(got["stream"], "open", "{got}");
    // Its own end.
    let dog = ended_by_the_folder(t0);
    let closed = RankEnd::closed("closed", None);
    assert!(dog.folder_end(&key, Some(closed.clone()), Some(newer), at(t0, 100.0)));
    let got = folder_entry(&dog, at(t0, 100.0));
    assert_eq!(
        (got["state"].clone(), got["ended"].clone()),
        (json!("finished"), closed.to_json()),
        "{got}"
    );
    assert!(got.get("capture_stopped").is_none(), "{got}");
    // A stream's end, then a stream of the newer attempt that opens and sends its rows.
    let dog = Watchdog::new(WatchdogConfig::default());
    let streamed = ("fr4-streamed".to_string(), 0);
    dog.stream_opened(&streamed, t0);
    dog.batch(&streamed, ATTEMPT, Some(9), None, t0);
    let stopped = RankEnd::capture_stopped("sink_error", Some(9));
    dog.stream_closed(&streamed, StreamClose::Clean(Some(stopped)), at(t0, 1.0));
    assert_eq!(
        dog.statuses(at(t0, 1.0), true)["fr4-streamed"]["ranks"][0]["state"],
        "capture_stopped"
    );
    dog.stream_opened(&streamed, at(t0, 100.0));
    dog.batch(&streamed, newer, Some(0), None, at(t0, 100.0));
    let got = dog.statuses(at(t0, 100.0), true)["fr4-streamed"]["ranks"][0].clone();
    assert!(
        got.get("ended").is_none() && got.get("capture_stopped").is_none(),
        "{got}"
    );
    assert_eq!(got["state"], "active", "{got}");
    // A restart, then the store's order naming the newer attempt.
    let dog = ended_by_the_folder(t0);
    dog.batch(&(FOLDER_RUN.to_string(), 1), ATTEMPT, Some(9), None, t0);
    let status = dog.statuses(at(t0, 2.0), true)[FOLDER_RUN].clone();
    let restarted = Watchdog::new(WatchdogConfig::default());
    assert_eq!(restarted.restore(FOLDER_RUN, &status, at(t0, 3.0)), Ok(true));
    assert_eq!(
        folder_entry(&restarted, at(t0, 3.0))["ended"]["state"],
        "capture_stopped"
    );
    let mut order = tensorquill_server::storage::AttemptOrder::default();
    order.place_claim(ATTEMPT, 1);
    order.place_claim(newer, 2);
    order.on_disk = true;
    restarted.load_order(&key, order, at(t0, 4.0));
    let got = folder_entry(&restarted, at(t0, 4.0));
    assert_eq!(got["attempt"], newer, "{got}");
    assert!(
        got.get("ended").is_none() && got.get("capture_stopped").is_none(),
        "{got}"
    );
    assert!(
        !["finished", "capture_stopped"].contains(&got["state"].as_str().unwrap()),
        "{got}"
    );
}

/// Item 1 through the folder's entries and a stream: the newer attempt's rows taken by `FolderRows` before
/// its beat is looked at, and a newer attempt's stream after a stream's end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_newer_attempt_s_rows_leave_the_older_end_through_ingest_and_over_a_stream() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(dir.path(), config()).await;
    let ingest = &server.ingest;
    let newer = ATTEMPT + 1;
    let run = "fr4-newer-rows";
    let mut rows = ingest.folder_rows(run, 0).unwrap();
    rows.put(batch(run, 0..3), folder_metadata(run, &(0..3), 30).as_bytes())
        .await
        .unwrap();
    let beat = read_beat_file(
        json!({"marker": "tensorquill_beat", "version": 1, "run_id": run, "rank": 0, "attempt": ATTEMPT,
               "phase": "train", "work": 3, "beat": 1, "interval_seconds": 15.0})
        .to_string()
        .as_bytes(),
        run,
        0,
    )
    .unwrap();
    assert!(ingest.folder_beat(run, 0, &beat).await.unwrap());
    assert!(ingest
        .folder_end(run, 0, Some(RankEnd::closed("closed", None)), Some(ATTEMPT))
        .await
        .unwrap());
    assert_eq!(entry(&server, run)["state"], "finished");
    rows.put(
        batch_of(run, 0, newer, 0..2),
        folder_metadata(run, &(0..2), 50).as_bytes(),
    )
    .await
    .unwrap();
    let got = entry(&server, run);
    assert_eq!(got["attempt"], newer, "{got}");
    assert!(got.get("ended").is_none(), "{got}");
    assert_ne!(got["state"], "finished", "{got}");
    rows.close().await.unwrap();
    // Over streams: the older attempt's stream ends with its stop; the newer attempt's stream opens.
    let run = "fr4-newer-stream";
    let stopped = json!({"state": "capture_stopped", "reason": "sink_error", "step": 2});
    let mut all = messages(run, batch(run, 0..3), &metadata(run, &(0..3), 30, true, None), true);
    all.extend(messages(
        run,
        batch(run, 0..0),
        &metadata(run, &(0..0), 30, true, Some(&stopped)),
        false,
    ));
    let (_, ended) = put(&server.address, all).await;
    assert!(ended.is_none());
    assert_eq!(entry(&server, run)["state"], "capture_stopped");
    let text = json!({"schema_version": 2, "run_id": run, "rank": 0, "min_step": 0, "max_step": 1,
                      "end_byte_offset": 20, "sender_attempt": newer, "end_version": 1})
    .to_string();
    let stream = open_stream(
        &server.address,
        messages(run, batch_of(run, 0, newer, 0..2), &text, true),
        1,
    )
    .await;
    let got = entry(&server, run);
    assert_eq!(got["attempt"], newer, "{got}");
    assert!(
        got.get("ended").is_none() && got.get("capture_stopped").is_none(),
        "{got}"
    );
    assert_eq!(got["state"], "active", "{got}");
    drop(stream);
}

/// Item 4: an end withdrawn long after it came starts the rank's clocks at the withdrawal: no stall,
/// no severity, and no incident for a job that just started again.
#[test]
fn an_end_withdrawn_after_a_long_finish_starts_the_rank_s_clock_at_the_withdrawal() {
    let dog = Watchdog::new(WatchdogConfig::default());
    let key = folder_key();
    let t0 = Instant::now();
    dog.batch(&key, ATTEMPT, Some(9), None, t0);
    dog.folder_beat(&key, &folder_beat(1, 10, 15.0), t0);
    dog.folder_end(&key, Some(RankEnd::closed("closed", None)), Some(ATTEMPT), at(t0, 1.0));
    assert_eq!(folder_entry(&dog, at(t0, 3_599.0))["state"], "finished");
    dog.folder_end(&key, None, None, at(t0, 3_600.0));
    for seconds in [3_600.0, 3_601.0, 3_644.0] {
        let status = dog.statuses(at(t0, seconds), true)[FOLDER_RUN].clone();
        let got = &status["ranks"][0];
        assert!(
            ["active", "starting"].contains(&got["state"].as_str().unwrap()),
            "{seconds}: {got}"
        );
        assert!(got["severity"].is_null(), "{seconds}: {got}");
        assert!(
            status["incidents"].as_array().unwrap().is_empty(),
            "{seconds}: {status}"
        );
        assert_eq!(status["summary"], "active", "{seconds}");
    }
    // No beat since: stale from the withdrawal, reconnecting with no severity, then lost.
    let got = folder_entry(&dog, at(t0, 3_600.0 + 45.0 + 1.0));
    assert_eq!(got["state"], "reconnecting", "{got}");
    assert!(got["severity"].is_null(), "{got}");
    assert_eq!(folder_entry(&dog, at(t0, 3_600.0 + 45.0 + 300.1))["state"], "lost");
}
