//! Helpers shared by the watchdog's unit tests (the `#[cfg(test)]` modules beside this one): one
//! run's keys and a clock counted in seconds from a test's start.

use std::time::{Duration, Instant};

use super::{Key, WatchdogConfig};

/// The run the tests' ranks belong to.
pub(super) const RUN: &str = "run";

/// Rank `rank` of [`RUN`].
pub(super) fn key(rank: i32) -> Key {
    (RUN.to_string(), rank)
}

/// `seconds` after `base`.
pub(super) fn at(base: Instant, seconds: u64) -> Instant {
    base + Duration::from_secs(seconds)
}

/// The settings the tests' clocks are written for: a silence floor of 60 s and critical at 180 s.
pub(super) fn config() -> WatchdogConfig {
    WatchdogConfig {
        silent_floor: Duration::from_secs(60),
        silent_factor: 5.0,
        critical: Duration::from_secs(180),
        pause_limit: Duration::from_secs(600),
        start_limit: Duration::from_secs(600),
        abandon: Duration::from_secs(6000),
    }
}
