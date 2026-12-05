//! Lane S2, round 4 (Dec 5, 2026, after the review of the joined tip): counts are kept per stream. Each batch's
//! counts, and those of the replays it holds against the buffer, belong to the stream that sent it; an
//! acknowledgement to a stream carries exactly the counts of that stream's batches its offset covers, whenever they
//! settle; a stream that ends forgets only its own counts not yet told. Until then a batch of another stream of the
//! rank forgot every count so far (and the offset owed to the first stream), while the offset later acknowledged
//! still covered the earlier batches: an honest complete send read as not whole.

use std::time::Duration;

use serde_json::Value;
use tensorquill_server::ingest::IngestConfig;

use super::support::*;
use crate::lane_aa3_support::{self, Put};

/// A server that holds rows until `flush_steps` are buffered or `flush_ms` have passed.
async fn holding(root: &std::path::Path, flush_steps: usize, flush_ms: u64) -> lane_aa3_support::TestServer {
    lane_aa3_support::start_with(
        root,
        IngestConfig {
            flush_steps,
            flush_interval: Duration::from_millis(flush_ms),
            ..IngestConfig::default()
        },
    )
    .await
}

fn records(n: i64) -> Source {
    Source::plain((0..n).map(|n| step(n, 0.5)).collect())
}

/// All seven counts of the acknowledgements among `replies`, summed, and the highest offset they acknowledge.
fn told(replies: &[Value]) -> (u64, i64) {
    let mut rows = 0;
    let mut offset = -1;
    for reply in replies {
        let Some(verdicts) = reply["verdicts"].as_object() else {
            continue;
        };
        rows += verdicts.values().map(|count| count.as_u64().unwrap()).sum::<u64>();
        offset = offset.max(reply["end_byte_offset"].as_i64().unwrap());
    }
    (rows, offset)
}

/// Waits until the server has taken the batches sent so far (the batch numbers and rows it holds no longer
/// change for a moment); a sender writes on, so this only orders the test's batches as the review's did.
async fn settle() {
    tokio::time::sleep(Duration::from_millis(150)).await;
}

/// The review's sequence (sdk/tests/test_review_two_streams_of_a_rank.py), in batches of 5: the first stream sends
/// lines 0 to 9, the second (its sender's next stream, from offset 0) sends 0 to 9 too, the first sends 10 to 14
/// and is stored, then the second sends 10 to 14. Each stream is told every row its offset covers, once.
#[tokio::test]
async fn the_review_s_sequence_tells_each_stream_every_row_its_offset_covers() {
    let dir = tempfile::tempdir().unwrap();
    let server = holding(dir.path(), 1000, 400).await;
    let source = records(15);
    let mut first = open(&server, true).await;
    source.send(&mut first, 0, 5).await;
    source.send(&mut first, 5, 10).await;
    settle().await;
    let mut second = open(&server, true).await;
    source.send(&mut second, 0, 5).await;
    source.send(&mut second, 5, 10).await;
    settle().await;
    source.send(&mut first, 10, 15).await;
    let reply = first.reply().await.unwrap();
    assert_eq!(reply["end_byte_offset"].as_i64(), Some(source.starts[15]), "{reply}");
    source.send(&mut second, 10, 15).await;
    let mut second_replies = Vec::new();
    while told(&second_replies).1 < source.starts[15] {
        second_replies.push(second.reply().await.unwrap());
    }
    let first_replies = [vec![reply], first.finish().await].concat();
    second_replies.extend(second.finish().await);
    assert_eq!(told(&second_replies), (15, source.starts[15]), "{second_replies:?}");
    assert_eq!(told(&first_replies), (15, source.starts[15]), "{first_replies:?}");
}

/// Three streams of one rank interleaved, batch by batch, with the rows held until the end: each is told its own
/// offset and its own rows' counts, every row once.
#[tokio::test]
async fn three_streams_interleaved_are_each_told_their_own_rows() {
    let dir = tempfile::tempdir().unwrap();
    let server = holding(dir.path(), 1000, 3_600_000).await;
    let source = records(12);
    let mut puts: Vec<Put> = Vec::new();
    for _ in 0..3 {
        puts.push(open(&server, true).await);
    }
    // Stream 0 sends 0..4 then 4..8 then 8..12; stream 1 sends 0..6 then 6..12; stream 2 sends 0..3.
    let plan: [(usize, usize, usize); 6] = [(0, 0, 4), (1, 0, 6), (2, 0, 3), (0, 4, 8), (1, 6, 12), (0, 8, 12)];
    for (stream, from, to) in plan {
        source.send(&mut puts[stream], from, to).await;
        settle().await;
    }
    let ends = [source.starts[12], source.starts[12], source.starts[3]];
    let rows = [12, 12, 3];
    for (index, put) in puts.into_iter().enumerate() {
        let replies = put.finish().await;
        assert_eq!(
            told(&replies),
            (rows[index], ends[index]),
            "stream {index}: {replies:?}"
        );
    }
}

/// A stream that ends (its call dropped) while replays it sent are held against the buffer: the conflict among them
/// is recorded all the same, and the stream still open is told exactly its own rows.
#[tokio::test]
async fn a_stream_that_ends_with_replays_held_has_its_findings_recorded_and_tells_nobody_its_counts() {
    let dir = tempfile::tempdir().unwrap();
    let server = holding(dir.path(), 1000, 3_600_000).await;
    let source = records(10);
    let mut first = open(&server, true).await;
    source.send(&mut first, 0, 5).await;
    settle().await;
    // The same lines, one of them another record (step 2 with another loss): four replays and a conflict, held.
    let other = Source::plain((0..10).map(|n| step(n, if n == 2 { 0.75 } else { 0.5 })).collect());
    let mut second = open(&server, true).await;
    other.send(&mut second, 0, 5).await;
    settle().await;
    drop(second);
    settle().await;
    source.send(&mut first, 5, 10).await;
    let replies = first.finish().await;
    assert_eq!(told(&replies), (10, source.starts[10]), "{replies:?}");
    let found = findings(dir.path(), ATTEMPT);
    assert!(
        found
            .iter()
            .any(|finding| finding["kind"] == "conflict" && finding["step"] == 2),
        "{found:?}"
    );
}

/// A sender reconnects while its old stream's rows wait to be stored: the new stream sends from offset 0 and
/// further; the old stream's batches are stored after the new one started. The new stream's counts cover only what
/// it sent, and the old stream, its call still open, is told its own offset with its own rows.
#[tokio::test]
async fn a_reconnect_s_counts_cover_what_it_sent_and_the_old_stream_is_told_its_own() {
    let dir = tempfile::tempdir().unwrap();
    let server = holding(dir.path(), 1000, 3_600_000).await;
    let source = records(15);
    let mut old = open(&server, true).await;
    source.send(&mut old, 0, 5).await;
    source.send(&mut old, 5, 10).await;
    settle().await;
    let mut new = open(&server, true).await;
    source.send(&mut new, 0, 5).await;
    source.send(&mut new, 5, 10).await;
    source.send(&mut new, 10, 15).await;
    settle().await;
    let old_replies = old.finish().await;
    let new_replies = new.finish().await;
    assert_eq!(told(&old_replies), (10, source.starts[10]), "{old_replies:?}");
    assert_eq!(told(&new_replies), (15, source.starts[15]), "{new_replies:?}");
    let stored: u64 = [&old_replies, &new_replies]
        .iter()
        .flat_map(|replies| replies.iter())
        .map(|reply| reply["verdicts"]["stored"].as_u64().unwrap_or(0))
        .sum();
    assert_eq!(stored, 15, "every line stored once: {old_replies:?} {new_replies:?}");
}

/// The other way round, as the review met it: the old stream, whose rows wait in the buffer, is cancelled (its call
/// dropped) while the new stream's replays of those rows are held against them. The new stream is told every row it
/// sent, once; every line is stored once; the old stream's counts go with it.
#[tokio::test]
async fn a_reconnect_whose_old_stream_is_cancelled_while_its_replays_are_held_is_told_every_row() {
    let dir = tempfile::tempdir().unwrap();
    let server = holding(dir.path(), 1000, 3_600_000).await;
    let source = records(15);
    let mut old = open(&server, true).await;
    source.send(&mut old, 0, 5).await;
    source.send(&mut old, 5, 10).await;
    settle().await;
    let mut new = open(&server, true).await;
    source.send(&mut new, 0, 5).await;
    source.send(&mut new, 5, 10).await;
    settle().await;
    drop(old);
    settle().await;
    source.send(&mut new, 10, 15).await;
    let replies = new.finish().await;
    assert_eq!(told(&replies), (15, source.starts[15]), "{replies:?}");
    assert_eq!(
        lane_aa3_support::stored_steps(dir.path(), RUN, 0),
        (0..15).collect::<Vec<i64>>(),
        "every line stored once"
    );
}

/// Nothing is acknowledged before the ledger's entry is written, whichever stream is owed (round 5 of lane S2, Dec 5,
/// 2026: a test the review named as missing). Two streams of the rank have rows waiting; the attempt's ledger folder
/// cannot be written into (mode 555), so the flush stores the part and fails at the entry: neither stream is told
/// anything. With the folder writable again, the next flush writes the entry and only then tells the stream still
/// open its own offset and rows. A server that told the offsets before the entry fails here.
#[cfg(unix)]
#[tokio::test]
async fn no_stream_is_told_an_offset_before_the_ledger_s_entry_is_written() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let server = holding(dir.path(), 1000, 3_600_000).await;
    let source = records(15);
    // The attempt's ledger exists: a first stream's rows stored and acknowledged.
    let mut first = open(&server, true).await;
    source.send(&mut first, 0, 5).await;
    let replies = first.finish().await;
    assert_eq!(told(&replies), (5, source.starts[5]), "{replies:?}");
    let ledger = attempt_dir(dir.path(), ATTEMPT).join("ledger");
    let entries = || std::fs::read_dir(&ledger).unwrap().count();
    let before = entries();
    let mode = |bits: u32| std::fs::set_permissions(&ledger, std::fs::Permissions::from_mode(bits)).unwrap();
    let mut a = super::review5::client(&server.address).await;
    let mut b = super::review5::client(&server.address).await;
    a.send(&source, 5, 10).await;
    b.send(&source, 5, 12).await;
    settle().await;
    mode(0o555);
    // The flush at a's end stores the part and cannot write the entry.
    let (a_replies, a_error, _) = a.finish().await;
    let b_early = b.next(Duration::from_millis(500)).await;
    mode(0o755);
    assert!(
        a_replies.iter().all(|reply| reply.get("verdicts").is_none()),
        "a was told an offset with no entry written: {a_replies:?} ({a_error:?})"
    );
    assert!(
        b_early.is_none(),
        "b was told before the entry was written: {b_early:?}"
    );
    assert_eq!(entries(), before, "no entry was written while the folder was 555");
    // Writable again: b's end flushes, the entry is written, and b is told its own offset and rows.
    let (b_replies, b_error, b_batches) = b.finish().await;
    assert!(b_error.is_none(), "{b_error:?}");
    assert!(entries() > before);
    let (rows, offset) = super::review5::check_each_ack("b", &b_replies, &b_batches).unwrap();
    assert_eq!((rows, offset), (7, source.starts[12]), "{b_replies:?}");
}

/// One stream's plan in the interleavings test: its file, its batches as line ranges, and how it ends (0 at its last
/// batch, 1 cleanly early, 2 dropped early).
type Plan = (usize, Vec<(usize, usize)>, usize);

/// A small generator of its own (xorshift64*), so a seed names one interleaving.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// The records of the file the streams send: steps of the attempt with a scalar-only row after every fourth, and
/// then a second attempt's steps; with `differs`, the same lines but every third step's loss another (the same
/// bytes long), so a stream of it and one of the first meet as conflicts.
fn mixed(differs: bool) -> Source {
    let mut recs = Vec::new();
    for n in 0..16 {
        let loss = if differs && n % 3 == 0 { 0.75 } else { 0.5 };
        recs.push(step(n, loss));
        if n % 4 == 3 {
            recs.push(scalar(n, n, 0.25));
        }
    }
    for n in 0..4 {
        recs.push(Rec {
            attempt: ATTEMPT + 1,
            step: n,
            seq: None,
            loss: 0.5,
        });
    }
    Source::plain(recs)
}

/// How many seeds the interleavings test runs: `STREAMS_SEEDS` in the environment, else 200.
fn seeds() -> u64 {
    std::env::var("STREAMS_SEEDS")
        .ok()
        .and_then(|seeds| seeds.parse().ok())
        .unwrap_or(200)
}

/// The invariant at every acknowledgement (round 5 of lane S2, Dec 5, 2026), over `seeds()` seeds: 2 to 4 streams of
/// one rank each send a file from offset 0 in batches cut at random, interleaved at random, with the flush by size
/// and by time at random. The file has scalar-only rows and a second attempt's steps, and a stream sends, at random,
/// another file whose lines differ (conflicts). A stream may end early, cleanly or by its call being dropped. At
/// every acknowledgement a stream reads, the seven counts it has been told sum to the rows of its batches at or below
/// the offset acknowledged (`review5::check_each_ack`); a stream that ends cleanly is told its last batch's end; no
/// step or scalar row is stored twice. Each seed's server is stopped (its flusher with it) before the next starts.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_acknowledgement_of_every_stream_counts_the_rows_its_offset_covers() {
    use super::review5::{check_each_ack, client, part_steps, Client};
    let files = [mixed(false), mixed(true)];
    let started = std::time::Instant::now();
    for seed in 0..seeds() {
        if seed % 100 == 0 {
            eprintln!("seed {seed} at {:.1} s", started.elapsed().as_secs_f64());
        }
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let dir = tempfile::tempdir().unwrap();
        let flush_steps = 1 + rng.below(40) as usize;
        let flush_ms = 5 + rng.below(60);
        let server = holding(dir.path(), flush_steps, flush_ms).await;
        let streams = 2 + rng.below(3) as usize;
        let n = files[0].recs.len();
        // Per stream: its file, its batches cut at random, and where it stops (its batch count, and how: 0 runs to
        // the end, 1 ends cleanly early, 2 is dropped early).
        let mut plans: Vec<Plan> = Vec::new();
        for _ in 0..streams {
            let file = usize::from(rng.below(4) == 0);
            let mut cuts = Vec::new();
            let mut at = 0;
            while at < n {
                let to = (at + 1 + rng.below(8) as usize).min(n);
                cuts.push((at, to));
                at = to;
            }
            let how = match rng.below(6) {
                0 => 1,
                1 => 2,
                _ => 0,
            };
            if how != 0 {
                cuts.truncate(1 + rng.below(cuts.len() as u64) as usize);
            }
            plans.push((file, cuts, how));
        }
        let mut clients: Vec<Option<Client>> = Vec::new();
        for _ in 0..streams {
            clients.push(Some(client(&server.address).await));
        }
        let mut replies: Vec<Vec<Value>> = vec![Vec::new(); streams];
        let mut batches: Vec<Vec<(i64, i64, u64)>> = vec![Vec::new(); streams];
        let mut next = vec![0usize; streams];
        let label =
            |stream: usize| format!("seed {seed}, stream {stream} of {streams} ({flush_steps} steps, {flush_ms} ms)");
        loop {
            let live: Vec<usize> = (0..streams)
                .filter(|stream| clients[*stream].is_some() && next[*stream] < plans[*stream].1.len())
                .collect();
            if live.is_empty() {
                break;
            }
            let stream = live[rng.below(live.len() as u64) as usize];
            let (file, cuts, how) = &plans[stream];
            let (from, to) = cuts[next[stream]];
            let this = clients[stream].as_mut().unwrap();
            this.send(&files[*file], from, to).await;
            next[stream] += 1;
            if rng.below(3) == 0 {
                tokio::time::sleep(Duration::from_millis(rng.below(15))).await;
            }
            // What every stream has been told so far, read as it comes.
            for (other, held) in clients.iter_mut().enumerate() {
                let Some(held) = held.as_mut() else { continue };
                while let Some(reply) = held.next(Duration::from_millis(1)).await {
                    replies[other].push(reply.unwrap_or_else(|status| panic!("{}: {status:?}", label(other))));
                }
            }
            if next[stream] == cuts.len() && *how != 0 {
                let ended = clients[stream].take().unwrap();
                if *how == 1 {
                    let (rest, error, sent) = ended.finish().await;
                    assert!(error.is_none(), "{}: {error:?}", label(stream));
                    replies[stream].extend(rest);
                    batches[stream] = sent;
                } else {
                    batches[stream] = ended.batches.clone();
                    drop(ended);
                }
            }
        }
        let mut order: Vec<usize> = (0..streams).collect();
        for at in (1..order.len()).rev() {
            order.swap(at, rng.below(at as u64 + 1) as usize);
        }
        for stream in order {
            if let Some(ended) = clients[stream].take() {
                let (rest, error, sent) = ended.finish().await;
                assert!(error.is_none(), "{}: {error:?}", label(stream));
                replies[stream].extend(rest);
                batches[stream] = sent;
            }
        }
        for stream in 0..streams {
            let (_, last) =
                check_each_ack(&label(stream), &replies[stream], &batches[stream]).unwrap_or_else(|e| panic!("{e}"));
            if plans[stream].2 != 2 {
                let end = batches[stream].last().map_or(-1, |(_, end, _)| *end);
                assert_eq!(last, end, "{}: {:?}", label(stream), replies[stream]);
            }
        }
        server.ingest.shutdown().await.unwrap();
        drop(server);
        let twice: Vec<_> = part_steps(dir.path()).into_iter().filter(|(_, n)| *n > 1).collect();
        assert!(twice.is_empty(), "seed {seed}: steps stored twice {twice:?}");
    }
}
