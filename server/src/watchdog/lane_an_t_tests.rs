//! The lane AN-T tests of `watchdog.rs` (their notes are on the module's declaration there), moved out of its
//! inline `mod lane_an_t_tests`; they use everything of the parent (`use super::*`).

use super::*;
use crate::storage::AttemptOrder;

fn poison<T: Send>(mutex: &Mutex<T>) {
    std::thread::scope(|scope| {
        let holder = scope.spawn(|| {
            let _held = mutex.lock();
            panic!("a panic while the lock was held, from a lane AN-T test");
        });
        assert!(holder.join().is_err(), "the holding thread did not panic");
    });
    assert!(mutex.is_poisoned(), "the mutex was not poisoned");
}

/// The calls that take `ranks` and `pending_orders`, for a rank held and a rank not held.
fn serves(watchdog: &Watchdog) {
    let now = Instant::now();
    let held: Key = ("an_t".to_string(), 0);
    let waiting: Key = ("an_t".to_string(), 1);
    watchdog.load_order(&waiting, AttemptOrder::default(), now);
    assert!(watchdog.order_loaded(&waiting));
    assert_eq!(watchdog.order(&waiting), AttemptOrder::default());
    watchdog.set_order(&waiting, AttemptOrder::default(), now);
    watchdog.stream_opened(&held, now);
    assert!(watchdog.attempt_seen(&held, 1, now));
    watchdog.batch(&held, 1, Some(4), Some(1), now);
    watchdog.stream_ended(&held, true, now);
    assert_eq!(watchdog.shown_attempt(&held), Some(1));
    assert_eq!(watchdog.owner(&held), Some(1));
    assert_eq!(watchdog.rank_keys("an_t"), std::slice::from_ref(&held));
    assert!(watchdog.run_ids().contains("an_t"));
    assert!(watchdog.statuses(now, true).contains_key("an_t"));
    let _ = watchdog.evict("an_t", now);
}

#[test]
fn served_after_a_panic_under_ranks() {
    let watchdog = Watchdog::new(WatchdogConfig::default());
    poison(&watchdog.ranks);
    serves(&watchdog);
}

#[test]
fn served_after_a_panic_under_pending_orders() {
    let watchdog = Watchdog::new(WatchdogConfig::default());
    poison(&watchdog.pending_orders);
    serves(&watchdog);
}

#[test]
fn served_with_nothing_poisoned() {
    serves(&Watchdog::new(WatchdogConfig::default()));
}
