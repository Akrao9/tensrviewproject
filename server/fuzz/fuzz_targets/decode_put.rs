//! A `DoPut` stream's messages, decoded as the server decodes them (`ingest::decode_put`). It must return rows
//! or an error, never panic. (Until Nov 30, 2026 the step rows that came out were judged as well, by the server's
//! own detectors, `detect::judge`; they were taken out.) A batch Arrow's reader panics on is an error (`INVALID_ARGUMENT`, a malformed record batch) since the decode
//! is guarded (wave AR, lane AR-4); an `INTERNAL` status saying the decode panicked is a panic the guard
//! caught outside Arrow, and fails the run.
//!
//! The input is cut into parts, each a 4-byte little-endian length and that many bytes (a length past
//! the end takes the rest), and every three parts make one message: its data header, its data body and
//! its `app_metadata`. The first message carries the descriptor `["runs", "fuzz", "rank=0"]`, so the
//! fuzzer spends its time on the batches and not on the descriptor's one check.
#![no_main]

use arrow_flight::{FlightData, FlightDescriptor};
use libfuzzer_sys::fuzz_target;
use tensorquill_server::ingest::decode_put;

fn parts(mut data: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    while data.len() >= 4 {
        let length = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
        data = &data[4..];
        let length = length.min(data.len());
        out.push(data[..length].to_vec());
        data = &data[length..];
    }
    out
}

fuzz_target!(|data: &[u8]| {
    let parts = parts(data);
    let mut messages = Vec::new();
    for (at, three) in parts.chunks(3).enumerate() {
        let mut message = FlightData::new()
            .with_data_header(three[0].clone())
            .with_data_body(three.get(1).cloned().unwrap_or_default())
            .with_app_metadata(three.get(2).cloned().unwrap_or_default());
        if at == 0 {
            message = message.with_descriptor(FlightDescriptor::new_path(vec![
                "runs".into(),
                "fuzz".into(),
                "rank=0".into(),
            ]));
        }
        messages.push(message);
    }
    match decode_put(messages) {
        // `ingest.rs`'s status for a panic the guard caught outside Arrow (`INTERNAL`).
        Err(status) if status.message() == "the decode of a message of the stream panicked" => {
            panic!("the decode panicked outside Arrow: {status:?}");
        }
        Ok(_) | Err(_) => {}
    }
});
