//! The ledger: for each run, rank and attempt, the numbered record in the store of the files committed, the
//! source ranges received and the findings (conflicts, gaps, late rows). Each entry is an object created
//! once and never rewritten. Stub: the store lane fills it.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::storage::{Error, Storage};

/// The ledger's folder under an attempt's folder.
pub const LEDGER_FOLDER: &str = "ledger";

/// The most entries from a checkpoint to the newest entry, the checkpoint included.
pub const CHECKPOINT_EVERY: u64 = 256;

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Writer {
    pub server: String,
    pub store_id: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FileKind {
    Part,
    Scalars,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FileEntry {
    pub key: String,
    pub kind: FileKind,
    pub first: i64,
    pub last: i64,
    pub rows: u64,
    pub bytes: u64,
    pub hashed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FindingKind {
    Conflict,
    Gap,
    Late,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Finding {
    pub kind: FindingKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place: Option<[i64; 3]>,
    pub attempt: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sent_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stored_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Additions {
    pub files: Vec<FileEntry>,
    pub receipts: BTreeMap<String, Vec<[i64; 2]>>,
    pub unplaced: Vec<[i64; 2]>,
    pub findings: Vec<Finding>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryKind {
    Delta,
    Checkpoint,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Appended {
    Written { n: u64, kind: EntryKind },
    LostRace { n: u64, winner: Writer },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LedgerState {
    pub files: BTreeMap<String, FileEntry>,
    pub receipts: BTreeMap<String, Vec<[i64; 2]>>,
    pub unplaced: Vec<[i64; 2]>,
    pub findings: Vec<Finding>,
    pub last: u64,
    pub last_writer: Option<Writer>,
    pub checkpoint: u64,
    pub adopt: Vec<FileEntry>,
}

pub struct Ledger {
    pub state: LedgerState,
}

impl Writer {
    pub fn new(server: impl Into<String>, store_id: impl Into<String>) -> Self {
        Writer {
            server: server.into(),
            store_id: store_id.into(),
        }
    }

    pub fn of_this_process(store_id: &str) -> Result<Self, Error> {
        Err(format!("not built yet: {store_id}").into())
    }
}

impl Ledger {
    pub async fn open(
        storage: &Storage,
        run_id: &str,
        rank: i32,
        attempt: i64,
        writer: Writer,
        known_checkpoint: Option<u64>,
    ) -> Result<Ledger, Error> {
        let _ = (storage, run_id, rank, attempt, writer, known_checkpoint);
        Err("the ledger is not built yet".into())
    }

    pub fn state(&self) -> &LedgerState {
        &self.state
    }

    pub async fn append(&mut self, additions: Additions) -> Result<Appended, Error> {
        let _ = additions;
        Err("the ledger is not built yet".into())
    }

    pub async fn orphans(&self) -> Result<Vec<FileEntry>, Error> {
        Err("the ledger is not built yet".into())
    }
}
