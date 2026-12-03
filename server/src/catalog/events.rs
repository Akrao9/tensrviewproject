//! The catalog's events (`WAVE_AN_CONTRACT.md` section 1.4, Q30's answer): `storage.rs` offers one after
//! each put has returned, so nothing is in the catalog that is not in the store first.
//!
//! The offer is `try_send` on a channel of fixed length: it goes in at once or not at all, and a put
//! never waits on the catalog and never fails because of it. A message that cannot be offered (the
//! channel full, or the catalog's thread gone) is counted, and the run it names is put on a list that
//! the catalog's thread resyncs from the store (section 1.5); the count is what the read API reports
//! as `catalog: {"stale": N}`. Only that path takes a lock, for the moment of one insert.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use tokio::sync::mpsc;

use crate::lock::locked;

/// One object the server has put, as the catalog indexes it. Documents travel as the bytes that were
/// put (a reference count, not a copy).
#[derive(Clone, Debug)]
pub enum CatalogEvent {
    /// `attempt=<a>/part-<first>-<last>.parquet` stored.
    Part {
        run_id: String,
        rank: i32,
        attempt: i64,
        key: String,
        first_step: i64,
        last_step: i64,
        rows: u64,
        bytes: u64,
        /// 5 for protocol 5's typed columns, 4 for protocol 4's JSON-text ones, none when the
        /// batch has neither ([`layout_of`]).
        layout: Option<u8>,
    },
    /// `attempt=<a>/scalars-<first_seq>-<last_seq>.parquet` stored. `rows` and `bytes` are none when
    /// the object was already there (a create that met it with the same range).
    Scalars {
        run_id: String,
        rank: i32,
        attempt: i64,
        key: String,
        first_seq: i64,
        last_seq: i64,
        rows: Option<u64>,
        bytes: Option<u64>,
    },
    /// The rank's `attempts.json` written.
    Attempts { run_id: String, rank: i32, document: Bytes },
    /// The run's `run.json` written.
    Manifest { run_id: String, document: Bytes },
    /// The run's `watchdog.json` written.
    Status { run_id: String, document: Bytes },
    /// The rank's `incidents.json` written.
    Report { run_id: String, rank: i32, document: Bytes },
    /// `store.json` read or written.
    StoreId { store_id: String },
}

impl CatalogEvent {
    /// The run the event names; none for `store.json`.
    pub fn run_id(&self) -> Option<&str> {
        match self {
            CatalogEvent::Part { run_id, .. }
            | CatalogEvent::Scalars { run_id, .. }
            | CatalogEvent::Attempts { run_id, .. }
            | CatalogEvent::Manifest { run_id, .. }
            | CatalogEvent::Status { run_id, .. }
            | CatalogEvent::Report { run_id, .. } => Some(run_id),
            CatalogEvent::StoreId { .. } => None,
        }
    }
}

/// A part's layout by its columns, never by a version (`WAVE_AL_CONTRACT.md` section 3): 5 when it has
/// protocol 5's typed `layers`, `moe_stats` or `record_version`, 4 when it has protocol 4's
/// `layers_json` or `moe_stats_json`, none when it has neither.
pub fn layout_of(schema: &arrow::datatypes::Schema) -> Option<u8> {
    let has = |name: &str| schema.column_with_name(name).is_some();
    if has("layers") || has("moe_stats") || has("record_version") {
        Some(5)
    } else if has("layers_json") || has("moe_stats_json") {
        Some(4)
    } else {
        None
    }
}

/// What the catalog's thread is sent: events from the puts, and what its own tasks read from the store.
pub(crate) enum Message {
    /// An event, with its place in the order of everything the catalog applies (`seq`, taken when it
    /// was offered, after its put returned) and the wall time then, kept only as data.
    Event { event: CatalogEvent, seq: u64, at_ms: i64 },
    /// The runs a build or resync will read, so readers say `building` for them until each is applied.
    Listed(Vec<String>),
    /// One run as read from the store, with the drop count it covers.
    Run(Box<super::build::RunSnapshot>),
    /// A build or resync has read every run it listed. `full` for a sweep of every run under `runs/`;
    /// `drops_through` is the drop count when it began.
    Done { full: bool, drops_through: u64 },
    /// A build or resync could not list or read the store: the runs to try again at the next tick.
    Failed { runs: Option<Vec<String>>, error: String },
    /// Time to look at the list of runs to resync.
    Tick,
    /// Write `clean_stop = 1` and end.
    Stop,
    /// End without marking a clean stop, as a crash leaves the file.
    Halt,
}

/// The catalog's state as the read API reports it (`/v1/status`, section 2.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CatalogState {
    Ready,
    Building,
    Off,
}

impl CatalogState {
    pub fn as_str(self) -> &'static str {
        match self {
            CatalogState::Ready => "ready",
            CatalogState::Building => "building",
            CatalogState::Off => "off",
        }
    }
}

/// What the offer side, the thread and the readers share.
#[derive(Debug, Default)]
pub(crate) struct Shared {
    /// No catalog: offers are dropped at once and not counted.
    pub disabled: AtomicBool,
    /// 0 ready, 1 building, 2 off.
    pub state: AtomicU8,
    /// Messages not applied since their run was last resynced.
    pub stale: AtomicU64,
    /// The order of what the catalog applies: each event takes the next number when it is offered, and a
    /// build or resync takes one before each read, so a row is replaced only by a message whose number
    /// is higher. Monotonic within one process, whatever the wall clock does.
    pub seq: AtomicU64,
    /// The catalog was dropped without `Catalog::stop`: the thread ends after the handful it holds.
    pub halt: AtomicBool,
    /// Numbers each drop, so a resync clears only the drops it read after.
    pub drops: AtomicU64,
    /// When the last build or resync of every run ended, in Unix milliseconds; 0 for never.
    pub built_at_ms: AtomicI64,
    /// Run ID to (drops not applied, the number of the last). The empty ID is the store's listing.
    pub stale_runs: Mutex<BTreeMap<String, (u64, u64)>>,
    /// Runs listed by a build or resync and not applied yet.
    pub pending: Mutex<std::collections::BTreeSet<String>>,
}

impl Shared {
    pub fn state(&self) -> CatalogState {
        match self.state.load(Ordering::Acquire) {
            0 => CatalogState::Ready,
            1 => CatalogState::Building,
            _ => CatalogState::Off,
        }
    }

    /// The next number in the order of what the catalog applies.
    pub fn next_seq(&self) -> u64 {
        self.seq.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn set_state(&self, state: CatalogState) {
        let value = match state {
            CatalogState::Ready => 0,
            CatalogState::Building => 1,
            CatalogState::Off => 2,
        };
        self.state.store(value, Ordering::Release);
    }

    /// Counts a message about `run_id` that was not applied, and lists the run for a resync.
    pub fn dropped(&self, run_id: &str) {
        self.stale.fetch_add(1, Ordering::AcqRel);
        let number = self.drops.fetch_add(1, Ordering::AcqRel) + 1;
        let mut runs = locked(&self.stale_runs);
        let entry = runs.entry(run_id.to_string()).or_insert((0, 0));
        entry.0 += 1;
        // The number is taken before the lock, so a drop numbered later may have taken it first: the entry keeps
        // the highest, and a resync that read before any of them clears none.
        entry.1 = entry.1.max(number);
    }

    /// Clears the drops of `run_id` numbered at or below `through`, which a resync read after.
    pub fn resynced(&self, run_id: &str, through: u64) {
        let mut runs = locked(&self.stale_runs);
        if let Some((count, last)) = runs.get(run_id).copied() {
            if last <= through {
                runs.remove(run_id);
                self.stale.fetch_sub(count, Ordering::AcqRel);
            }
        }
    }
}

/// The offering side, held by `Storage` (`Storage::with_events`). Cloned with it.
#[derive(Clone, Debug)]
pub struct CatalogEvents {
    sender: mpsc::Sender<Message>,
    shared: Arc<Shared>,
}

/// The receiving side, handed to [`super::Catalog::start`]. Dropped unstarted, it turns offers off.
pub struct CatalogInbox {
    pub(crate) sender: mpsc::Sender<Message>,
    /// Taken by `Catalog::start`; still here when the inbox is dropped unstarted.
    pub(crate) receiver: Option<mpsc::Receiver<Message>>,
    pub(crate) shared: Arc<Shared>,
}

impl Drop for CatalogInbox {
    fn drop(&mut self) {
        if self.receiver.is_some() {
            self.shared.disabled.store(true, Ordering::Release);
        }
    }
}

/// A channel of `capacity` messages: the offering side for `Storage::with_events`, and the inbox the
/// catalog is started with. Making it before the catalog lets the hook be in place from the server's
/// first put, before the store's ID (which names the file) is read; events offered before the catalog
/// starts wait in the channel, and the build that follows reads the same objects anyway.
pub fn channel(capacity: usize) -> (CatalogEvents, CatalogInbox) {
    let (sender, receiver) = mpsc::channel(capacity.max(1));
    let shared = Arc::new(Shared::default());
    shared.set_state(CatalogState::Building);
    (
        CatalogEvents {
            sender: sender.clone(),
            shared: Arc::clone(&shared),
        },
        CatalogInbox {
            sender,
            receiver: Some(receiver),
            shared,
        },
    )
}

/// Now, in Unix milliseconds.
pub(crate) fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_millis() as i64)
}

impl CatalogEvents {
    /// Offers `event`, stamped with the time it is offered. Never waits: a full or closed channel
    /// counts the event and lists its run for a resync. With the catalog off, does nothing.
    pub fn offer(&self, event: CatalogEvent) {
        if self.shared.disabled.load(Ordering::Acquire) {
            return;
        }
        let message = Message::Event {
            event,
            seq: self.shared.next_seq(),
            at_ms: now_ms(),
        };
        if let Err(error) = self.sender.try_send(message) {
            let (mpsc::error::TrySendError::Full(Message::Event { event, .. })
            | mpsc::error::TrySendError::Closed(Message::Event { event, .. })) = error
            else {
                return;
            };
            // `store.json` holds only the ID the catalog was opened for: nothing to resync.
            if let Some(run_id) = event.run_id() {
                self.shared.dropped(run_id);
            }
        }
    }

    /// Messages not applied since their run was last resynced (`catalog: {"stale": N}`).
    pub fn stale(&self) -> u64 {
        self.shared.stale.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(run: &str) -> CatalogEvent {
        CatalogEvent::Status {
            run_id: run.to_string(),
            document: Bytes::from_static(b"{}"),
        }
    }

    /// A full channel takes nothing more and does not wait; each refused offer is counted against
    /// its run, and a resync that read after the last drop clears the run's count.
    #[test]
    fn a_full_channel_counts_and_lists_without_waiting() {
        let (events, inbox) = channel(2);
        for _ in 0..5 {
            events.offer(status("r-1"));
        }
        events.offer(status("r-2"));
        events.offer(CatalogEvent::StoreId {
            store_id: "s".to_string(),
        });
        assert_eq!(
            events.stale(),
            4,
            "2 went in; 3 of r-1 and 1 of r-2 did not; store.json is not counted"
        );
        let runs = locked(&inbox.shared.stale_runs).clone();
        assert_eq!(runs["r-1"], (3, 3));
        assert_eq!(runs["r-2"], (1, 4));
        inbox.shared.resynced("r-1", 2);
        assert_eq!(
            events.stale(),
            4,
            "a resync that read before the last drop clears nothing"
        );
        inbox.shared.resynced("r-1", 3);
        assert_eq!(events.stale(), 1);
        drop(inbox);
        events.offer(status("r-3"));
        assert_eq!(events.stale(), 1, "an inbox never started turns the offers off");
    }

    /// A run's entry holds the number of its last drop, whatever order threads that drop at once take the lock in: a
    /// resync that read before that drop cannot clear it. Each thread takes its number before the lock, so the entry
    /// keeps the highest it was given; until Dec 3, 2026 it kept the number of the thread that took the lock last.
    #[test]
    fn the_entry_keeps_the_number_of_the_last_drop_under_concurrent_drops() {
        const THREADS: usize = 8;
        for trial in 0..300 {
            let shared = Arc::new(Shared::default());
            let barrier = Arc::new(std::sync::Barrier::new(THREADS));
            let threads: Vec<_> = (0..THREADS)
                .map(|_| {
                    let (shared, barrier) = (Arc::clone(&shared), Arc::clone(&barrier));
                    std::thread::spawn(move || {
                        barrier.wait();
                        shared.dropped("r");
                    })
                })
                .collect();
            for thread in threads {
                thread.join().unwrap();
            }
            let last = shared.drops.load(Ordering::Acquire);
            assert_eq!(locked(&shared.stale_runs)["r"], (THREADS as u64, last), "trial {trial}");
            shared.resynced("r", last - 1);
            assert_eq!(shared.stale.load(Ordering::Acquire), THREADS as u64, "trial {trial}");
        }
    }

    #[test]
    fn the_layout_is_told_by_the_columns() {
        use arrow::datatypes::{DataType, Field, Schema};
        let schema = |names: &[&str]| {
            Schema::new(
                names
                    .iter()
                    .map(|name| Field::new(*name, DataType::Utf8, true))
                    .collect::<Vec<_>>(),
            )
        };
        assert_eq!(layout_of(&schema(&["step", "layers", "moe_stats"])), Some(5));
        assert_eq!(layout_of(&schema(&["step", "record_version"])), Some(5));
        assert_eq!(layout_of(&schema(&["step", "layers_json", "moe_stats_json"])), Some(4));
        assert_eq!(layout_of(&schema(&["step", "grad_norm"])), None);
    }
}
