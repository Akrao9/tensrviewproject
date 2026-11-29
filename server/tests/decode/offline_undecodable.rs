//! Lane AR-7 of wave AR (item 5 of the author's list): the library functions that read an Arrow IPC
//! stream offline end with an error on a record batch Arrow's reader cannot decode, and do not panic,
//! when they are called directly and not inside `decode_guard::offline` as `main` calls them.
//!
//! The input is lane AR-4's AQ5-R1 stream (a record batch whose body is cut to half of what its header
//! names), built here as in `undecodable_batches.rs`. On `266c4ee` each of these calls panicked
//! inside `arrow-buffer`; the command did not, because `main` wraps it in `offline`.

use std::io::Cursor;
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::support::{ipc, ipc_cut_short, steps, thresholds};
use serde_json::Value;
use tensorquill_server::decode_guard::MALFORMED_INPUT;
use tensorquill_server::detect;

fn frame(bytes: Vec<u8>) -> Vec<u8> {
    let mut out = (bytes.len() as u64).to_le_bytes().to_vec();
    out.extend(bytes);
    out
}

/// `call`'s error, which must name a malformed record batch as `detect` does, with no panic.
fn refused_as_malformed<T>(what: &str, call: impl FnOnce() -> Result<T, String>) -> String {
    match catch_unwind(AssertUnwindSafe(call)) {
        Ok(Ok(_)) => panic!("{what}: a cut-short stream was read"),
        Ok(Err(error)) => {
            assert!(error.starts_with(MALFORMED_INPUT), "{what}: {error}");
            assert!(
                error.contains("the offset of the new Buffer cannot exceed the existing length"),
                "{what}: {error}"
            );
            error
        }
        Err(_) => panic!("{what}: panicked on a cut-short stream"),
    }
}

#[test]
fn detect_stream_called_directly_returns_the_malformed_batch_error() {
    let rows = steps("ar7_detect", 0..4);
    assert!(detect::detect_stream(Cursor::new(ipc(&rows)), &thresholds()).is_ok());
    refused_as_malformed("detect_stream", || {
        detect::detect_stream(Cursor::new(ipc_cut_short(&rows)), &thresholds())
    });
}

#[test]
fn detect_stream_samples_called_directly_returns_the_malformed_batch_error_and_writes_nothing() {
    let rows = steps("ar7_detect", 0..4);
    let mut out = Vec::new();
    refused_as_malformed("detect_stream_samples", || {
        detect::detect_stream_samples(Cursor::new(ipc_cut_short(&rows)), &thresholds(), &mut out)
    });
    assert!(out.is_empty());
}

#[test]
fn read_batches_called_directly_returns_the_malformed_batch_error() {
    let rows = steps("ar7_detect", 0..4);
    assert_eq!(detect::read_batches(Cursor::new(ipc(&rows))).unwrap().len(), 1);
    refused_as_malformed("read_batches", || {
        detect::read_batches(Cursor::new(ipc_cut_short(&rows)))
    });
}

#[test]
fn detect_follow_called_directly_on_a_cut_first_frame_returns_the_malformed_batch_error() {
    let mut out = Vec::new();
    refused_as_malformed("detect_follow, first frame", || {
        detect::detect_follow(
            Cursor::new(frame(ipc_cut_short(&steps("ar7_detect", 0..4)))),
            &thresholds(),
            false,
            &mut out,
        )
    });
    assert!(out.is_empty());
}

#[test]
fn detect_follow_called_directly_answers_the_good_frame_then_returns_the_error_at_the_cut_one() {
    // As the command does: the good frame's answer, then the error (exit 1), not a "refused" answer.
    let mut input = frame(ipc(&steps("ar7_detect", 0..4)));
    input.extend(frame(ipc_cut_short(&steps("ar7_detect", 4..8))));
    let mut out = Vec::new();
    refused_as_malformed("detect_follow, a later frame", || {
        detect::detect_follow(Cursor::new(input), &thresholds(), true, &mut out)
    });
    let text = String::from_utf8(out).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1, "{text}");
    let answer: Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(answer["follow"]["mode"], "full", "{answer}");
}

#[test]
fn a_later_frame_that_is_not_an_arrow_stream_is_still_refused_not_an_error() {
    // The reader's own errors keep their words and their place: a later frame that is not an Arrow IPC
    // stream is refused (`{"follow": {"refused": ...}}`, exit 0), as before.
    let mut input = frame(ipc(&steps("ar7_detect", 0..4)));
    input.extend(frame(b"not arrow".to_vec()));
    let mut out = Vec::new();
    detect::detect_follow(Cursor::new(input), &thresholds(), false, &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    let last: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    assert!(
        last["follow"]["refused"]
            .as_str()
            .unwrap()
            .starts_with("the frame is not an Arrow IPC stream: "),
        "{last}"
    );
}
