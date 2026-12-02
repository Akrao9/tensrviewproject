//! A start window too long for the clock (a `WatchdogConfig` made in code; the flags are bounded at ten years since
//! Dec 2, 2026) is one that has not passed: a rank set to wait under it reads `reconnecting`, never `lost` at once.
//! Each of the three places that set such a window fell back to `now` before, and read `lost` here.

use super::test_support::{at, config, key, RUN};
use super::*;

fn far() -> WatchdogConfig {
    WatchdogConfig {
        start_limit: Duration::MAX,
        ..config()
    }
}

fn state(dog: &Watchdog, now: Instant) -> Value {
    dog.statuses(now, true)[RUN]["ranks"][0]["state"].clone()
}

/// Rank 0 opened its stream, attempt 1 owning it, and stored step 5 at 1 s.
fn stepped(t0: Instant) -> Watchdog {
    let dog = Watchdog::new(far());
    dog.stream_opened(&key(0), t0);
    assert!(dog.attempt_seen(&key(0), 1, t0));
    dog.batch(&key(0), 1, Some(5), Some(1), at(t0, 1));
    dog
}

/// `leave_earlier_attempt`: a finished rank that a newer attempt takes.
#[test]
fn a_finished_rank_taken_by_a_newer_attempt_waits() {
    let t0 = Instant::now();
    let dog = stepped(t0);
    dog.stream_ended(&key(0), true, at(t0, 2));
    assert!(dog.attempt_seen(&key(0), 2, at(t0, 3)));
    assert_eq!(state(&dog, at(t0, 3 + 61)), "reconnecting");
}

/// `take_attempt`: a rank whose stream dropped, taken by a newer attempt.
#[test]
fn a_dropped_rank_taken_by_a_newer_attempt_waits() {
    let t0 = Instant::now();
    let dog = stepped(t0);
    dog.stream_ended(&key(0), false, at(t0, 2));
    assert!(dog.attempt_seen(&key(0), 2, at(t0, 3)));
    assert_eq!(state(&dog, at(t0, 3 + 61)), "reconnecting");
}

/// `stream_superseded`: the rank's only open stream turned out not to be the owner attempt's.
#[test]
fn a_rank_whose_stream_was_superseded_waits() {
    let t0 = Instant::now();
    let dog = stepped(t0);
    assert!(dog.attempt_seen(&key(0), 2, at(t0, 2)));
    dog.stream_superseded(&key(0), at(t0, 3));
    assert_eq!(state(&dog, at(t0, 3 + 61)), "reconnecting");
}
