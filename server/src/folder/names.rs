//! The names of the files the folder reader reads (section 1.1), parsed as the SDK writes and reads them.
//!
//! - `<run_id>.rank<N>.jsonl`: a rank's records; `<run_id>.rank<N>.<pid>.jsonl`: a second writer's (section 7).
//!   Read from the right as `sink.records_file_parts` reads them: its pattern
//!   `^(?P<run_id>.+)\.rank(?P<rank>[0-9]+)(?:\.(?P<pid>[0-9]+))?\.jsonl$` takes the longest run ID that leaves a
//!   rank (and a pid) after it, which [`records_name`] finds by trying each `.rank` from the right.
//! - `<stem>.end.json`, `<stem>.stop.json`, `<stem>.beat.json` beside each, `<stem>` being the records file's
//!   name without `.jsonl`; `<run_id>.run.json`, the run's manifest.
//! - The gzip form (lane GZ, `folder::gz`): the same names with `.gz` after `.jsonl`, and the same stem, so the
//!   files beside it keep their names (`sink.records_stem`).

/// A records file's suffix (`sink.RECORDS_SUFFIX`).
pub const RECORDS_SUFFIX: &str = ".jsonl";
/// The gzip form's suffix (`sink.GZIP_SUFFIX`).
pub const GZIP_SUFFIX: &str = super::gz::GZIP_SUFFIX;

/// The name without its records suffix, the gzip form's first (`sink.records_stem`).
fn without_suffix(name: &str) -> Option<&str> {
    name.strip_suffix(GZIP_SUFFIX)
        .or_else(|| name.strip_suffix(RECORDS_SUFFIX))
}
/// The end marker beside a records file (`sink.END_SUFFIX`).
pub const END_SUFFIX: &str = ".end.json";
/// The stop notice beside a records file (section 5.1).
pub const STOP_SUFFIX: &str = ".stop.json";
/// The beat file beside a records file (section 5.2).
pub const BEAT_SUFFIX: &str = ".beat.json";
/// A run's manifest in the folder (`manifest.MANIFEST_SUFFIX`).
pub const MANIFEST_SUFFIX: &str = ".run.json";

/// What a records file's name says, with the name itself: every path is made from `file`, never written again
/// from the numbers (`r.rank007.jsonl` is rank 7, as Python's `int` reads `007`, and is still read as
/// `r.rank007.jsonl`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordsName {
    /// The file's own name.
    pub file: String,
    pub run_id: String,
    /// The rank as written, which may be past any limit (a rank of 100,000 or more is listed and not read).
    pub rank: u128,
    /// The process ID of a second writer's file; none for the first writer's.
    pub pid: Option<u128>,
}

impl RecordsName {
    /// The name without `.jsonl` (or `.jsonl.gz`), which the files beside it start with (`sink._stem`).
    pub fn stem(&self) -> String {
        without_suffix(&self.file).unwrap_or(&self.file).to_string()
    }

    /// Whether the file is in the gzip form (`folder::gz`).
    pub fn is_gzip(&self) -> bool {
        super::gz::is_gzip(&self.file)
    }
}

/// ASCII digits, at least one, read as a number; a number no `u128` holds is taken as `u128::MAX`, which is
/// past every limit, so the file is listed as over it and nothing of it is read.
fn digits(text: &str) -> Option<u128> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    Some(text.parse().unwrap_or(u128::MAX))
}

/// `(run_id, rank, pid)` of a records file's name, as `sink.records_file_parts` reads it; none for any other
/// name (`names_records_and_second_writer`). Python's `.+` takes any character but a newline.
pub fn records_name(name: &str) -> Option<RecordsName> {
    let stem = without_suffix(name)?;
    if stem.contains('\n') {
        return None;
    }
    // The longest run ID first: each ".rank" from the right, with at least one character before it.
    let mut end = stem.len();
    while let Some(at) = stem[..end].rfind(".rank") {
        if at == 0 {
            break;
        }
        let after = &stem[at + ".rank".len()..];
        let (rank, pid) = match after.split_once('.') {
            None => (digits(after), None),
            Some((rank, pid)) => match digits(pid) {
                Some(pid) => (digits(rank), Some(pid)),
                None => (None, None),
            },
        };
        if let Some(rank) = rank {
            return Some(RecordsName {
                file: name.to_string(),
                run_id: stem[..at].to_string(),
                rank,
                pid,
            });
        }
        end = at;
    }
    None
}

/// `<stem><suffix>`, the name of a file beside a records file.
pub fn beside(records: &RecordsName, suffix: &str) -> String {
    format!("{}{suffix}", records.stem())
}

/// A run ID the server takes as a store folder's name (`ingest.rs`'s `plain_run_id`): letters, digits,
/// `-`, `_` and `.`, not empty and not `.` or `..`. A records file of any other run ID is listed with
/// the reason and not read, since ingest refuses its stream.
pub fn plain_run_id(run_id: &str) -> bool {
    !run_id.is_empty()
        && run_id != "."
        && run_id != ".."
        && run_id.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
}
