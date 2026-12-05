//! Lane S2, round 5 (Dec 5, 2026, after the review of round 4): where a refused batch is named from. A stream told
//! nothing is named from its own claim, whatever other streams of the rank were told; a batch of a file the server
//! holds past the batch's end (told to another stream of the same file) is named as an empty range at its end, which
//! confirms nothing; the refusal's own `end_byte_offset` is what the refused stream was told, here nothing: 0.

use std::time::Duration;

use super::review5::client;
use super::support::*;

fn other_file() -> Source {
    let mut recs = vec![scalar(0, 0, 0.125)];
    recs.extend((0..12).map(|n| step(n, 0.5)));
    Source::plain(recs)
}

#[tokio::test]
async fn a_refused_first_batch_of_another_file_is_named_from_its_own_claim() {
    let dir = tempfile::tempdir().unwrap();
    let server = crate::lane_aa3_support::start(dir.path()).await;
    let src = Source::plain((0..12).map(|n| step(n, 0.5)).collect());
    let other = other_file();
    let mut a = client(&server.address).await;
    a.send(&src, 0, 10).await;
    let told = a.next(Duration::from_secs(10)).await.unwrap().unwrap();
    assert_eq!(told["end_byte_offset"].as_i64(), Some(src.starts[10]));
    // Another file's stream, from its saved offset (line 4), its first batch refused for its tiling.
    let mut x = client(&server.address).await;
    x.send_untiled(&other, 4, 8).await;
    let reply = x.next(Duration::from_secs(10)).await.unwrap().unwrap();
    assert_eq!(reply["end_byte_offset"].as_i64(), Some(0), "{reply}");
    assert_eq!(
        reply["refused"]["start_byte_offset"].as_i64(),
        Some(other.starts[4]),
        "{reply}"
    );
    assert_eq!(
        reply["refused"]["end_byte_offset"].as_i64(),
        Some(other.starts[9]),
        "{reply}"
    );
}

#[tokio::test]
async fn a_refused_batch_below_what_the_server_holds_of_its_file_is_an_empty_range() {
    let dir = tempfile::tempdir().unwrap();
    let server = crate::lane_aa3_support::start(dir.path()).await;
    let src = Source::plain((0..12).map(|n| step(n, 0.5)).collect());
    let mut a = client(&server.address).await;
    a.send(&src, 0, 10).await;
    a.next(Duration::from_secs(10)).await.unwrap().unwrap();
    // The same file from byte 0 (a sender with no offset file), its first batch refused: the server holds the file
    // past the batch's end, so nothing of it is named as refused here.
    let mut x = client(&server.address).await;
    x.send_untiled(&src, 0, 4).await;
    let reply = x.next(Duration::from_secs(10)).await.unwrap().unwrap();
    assert_eq!(reply["end_byte_offset"].as_i64(), Some(0), "{reply}");
    assert_eq!(
        reply["refused"]["start_byte_offset"].as_i64(),
        Some(src.starts[5]),
        "{reply}"
    );
    assert_eq!(
        reply["refused"]["end_byte_offset"].as_i64(),
        Some(src.starts[5]),
        "{reply}"
    );
}
