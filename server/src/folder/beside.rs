//! The files beside a rank's records file that say how its session ended and whether its process is alive
//! (sections 5.1 to 5.3 and 9): the end marker, the stop notice and the beat file. Read, never written.
//!
//! - **The end marker** (`sink.write_end_marker`) reads as `sink.read_end_marker` reads it: a marker of ours
//!   whose `records_bytes` is the file's size now is the end `{"state": "closed", "outcome", "exception"?}`;
//!   one the file has grown past is no end (`folder_marker_written_after_close_is_no_end`).
//! - **The stop notice** (`<stem>.stop.json`, `{"marker": "tensorquill_capture_stopped", ..., "reason", "step",
//!   "records_bytes"}`) whose `records_bytes` is the file's size is the end `{"state": "capture_stopped",
//!   "reason", "step"}`; another size is no notice (`folder_stop_notice_of_another_size_is_no_end`). Found with a
//!   marker, the notice is the end: less than the run may be, never more
//!   (`folder_stop_notice_and_marker_reads_capture_stopped`).
//! - Either end is the object the stream's end batch carries as `rank_end` (section 9: "the folder and the
//!   stream say the same thing").
//! - **The beat file** (`<stem>.beat.json`): a beat is a change of its `(attempt, beat)` seen at a look, timed
//!   by this process's own clock; the first look with a beat file counts as one
//!   (`beat_the_first_look_counts_as_a_beat`). No time in the file and not its modification time is read
//!   (`beat_a_wall_time_in_the_file_is_never_read`). `beat` starts again at 1 with each session, so it is
//!   compared together with `attempt`. Whether a beat is fresh or stale is the watchdog's to judge (lane FR-4):
//!   each beat is handed on as a heartbeat, which the watchdog already judges stale after the larger of three
//!   intervals and 30 s.

use std::path::Path;

use serde_json::{json, Value};

use super::names::{beside, RecordsName, BEAT_SUFFIX, END_SUFFIX, STOP_SUFFIX};

/// The end marker's `marker` (`sink.END_MARKER`).
pub const END_MARKER: &str = "tensorquill_run_end";
/// The stop notice's `marker` (section 5.1).
pub const STOP_MARKER: &str = "tensorquill_capture_stopped";
/// The beat file's `marker` (section 5.2).
pub const BEAT_MARKER: &str = "tensorquill_beat";
/// The longest reason or phase word kept, as ingest keeps a heartbeat's.
const WORD_CHARS: usize = 40;
/// The largest file beside a records file that is read; any larger is no marker, notice or beat.
pub const MAX_BESIDE_BYTES: u64 = 64 * 1024;

/// What a small file beside the records file holds, read without ever waiting on it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Small {
    /// No file of that name.
    Absent,
    /// Something is there that is not a regular file (a FIFO, a socket, a device, a folder, a link to one): never
    /// opened, so a FIFO cannot hold the read; with what it is.
    NotRegular(String),
    /// A regular file larger than [`MAX_BESIDE_BYTES`]: never read whole.
    TooLarge(u64),
    /// It could not be read.
    Unreadable(String),
    Bytes(Vec<u8>),
}

/// Reads a small file beside the records file: `lstat` first (a link followed by one `stat`), and only a
/// regular file is opened, with `O_NONBLOCK` (a FIFO put in its place after the `stat` returns at once), and its
/// handle is `fstat`ed again before it is read; at most [`MAX_BESIDE_BYTES`] are read.
pub fn read_small(path: &Path) -> Small {
    use std::io::Read;
    let found = match std::fs::symlink_metadata(path) {
        Ok(found) if found.file_type().is_symlink() => match std::fs::metadata(path) {
            Ok(target) => target,
            Err(error) => return Small::NotRegular(format!("a link that cannot be followed ({error})")),
        },
        Ok(found) => found,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Small::Absent,
        Err(error) => return Small::Unreadable(error.to_string()),
    };
    if !found.is_file() {
        return Small::NotRegular(kind_of(&found));
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let file = match options.open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Small::Absent,
        Err(error) => return Small::Unreadable(error.to_string()),
    };
    match file.metadata() {
        Ok(opened) if !opened.is_file() => return Small::NotRegular(kind_of(&opened)),
        Ok(opened) if opened.len() > MAX_BESIDE_BYTES => return Small::TooLarge(opened.len()),
        Ok(_) => {}
        Err(error) => return Small::Unreadable(error.to_string()),
    }
    let mut bytes = Vec::new();
    match file.take(MAX_BESIDE_BYTES + 1).read_to_end(&mut bytes) {
        Ok(_) if bytes.len() as u64 > MAX_BESIDE_BYTES => Small::TooLarge(bytes.len() as u64),
        Ok(_) => Small::Bytes(bytes),
        Err(error) => Small::Unreadable(error.to_string()),
    }
}

fn kind_of(found: &std::fs::Metadata) -> String {
    let kind = found.file_type();
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileTypeExt;
        if kind.is_fifo() {
            return "a FIFO".to_string();
        }
        if kind.is_socket() {
            return "a socket".to_string();
        }
        if kind.is_block_device() || kind.is_char_device() {
            return "a device".to_string();
        }
    }
    if kind.is_dir() {
        "a folder".to_string()
    } else {
        "not a regular file".to_string()
    }
}

/// A JSON object from a small file beside the records file; none when it is missing, too large, not a regular
/// file, or not an object.
fn read_object(path: &Path) -> Option<serde_json::Map<String, Value>> {
    let Small::Bytes(bytes) = read_small(path) else {
        return None;
    };
    match serde_json::from_slice(&bytes).ok()? {
        Value::Object(object) => Some(object),
        _ => None,
    }
}

/// A whole number the document holds at `key` (a bool is none).
fn whole(object: &serde_json::Map<String, Value>, key: &str) -> Option<i64> {
    object.get(key).and_then(Value::as_i64)
}

/// The size a marker or notice was written at, when it is of ours: `records_bytes` a whole number of 0 or more.
fn records_bytes(object: &serde_json::Map<String, Value>) -> Option<u64> {
    object.get("records_bytes").and_then(Value::as_u64)
}

fn word(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(text) if !text.is_empty() => Some(text.chars().take(WORD_CHARS).collect()),
        _ => None,
    }
}

/// An end the folder says: the object the stream's end batch carries as `rank_end`, and the attempt the marker
/// or the notice names.
#[derive(Clone, Debug, PartialEq)]
pub struct FolderEnd {
    pub end: Value,
    pub attempt: Option<i64>,
}

/// The end the folder says for the records file `name` in `folder`, whose size is `size` now; none when it
/// says none (see the module).
pub fn read_end(folder: &Path, name: &RecordsName, size: u64) -> Option<FolderEnd> {
    if let Some(notice) = read_object(&folder.join(beside(name, STOP_SUFFIX))) {
        if notice.get("marker").and_then(Value::as_str) == Some(STOP_MARKER) && records_bytes(&notice) == Some(size) {
            let step = whole(&notice, "step").filter(|step| *step >= 0);
            let end = json!({
                "state": "capture_stopped",
                "reason": word(notice.get("reason")).unwrap_or_else(|| "unknown".to_string()),
                "step": step,
            });
            return Some(FolderEnd {
                end,
                attempt: whole(&notice, "attempt"),
            });
        }
    }
    let marker = read_object(&folder.join(beside(name, END_SUFFIX)))?;
    if marker.get("marker").and_then(Value::as_str) != Some(END_MARKER) || records_bytes(&marker) != Some(size) {
        return None;
    }
    let outcome = word(marker.get("outcome")).unwrap_or_else(|| "closed".to_string());
    let mut end = json!({"state": "closed", "outcome": outcome});
    if let Some(exception) = word(marker.get("exception")) {
        end["exception"] = Value::String(exception);
    }
    Some(FolderEnd {
        end,
        attempt: whole(&marker, "attempt"),
    })
}

/// One reading of a beat file, of ours (its `marker` and a whole `beat`).
#[derive(Clone, Debug, PartialEq)]
pub struct BeatFile {
    pub attempt: Option<i64>,
    pub beat: i64,
    pub document: serde_json::Map<String, Value>,
}

/// What a look at the beat file found.
#[derive(Clone, Debug, PartialEq)]
pub enum BeatRead {
    /// No beat file beside the records file.
    None,
    /// A file is there that is not a beat of ours (or cannot be read): it says nothing, as a beat not seen.
    NotOurs,
    Found(BeatFile),
}

impl BeatRead {
    pub fn found(&self) -> Option<&BeatFile> {
        match self {
            BeatRead::Found(beat) => Some(beat),
            _ => None,
        }
    }
}

/// The beat file beside `name`, as [`read_small`] reads it.
pub fn read_beat_small(folder: &Path, name: &RecordsName) -> Small {
    read_small(&folder.join(beside(name, BEAT_SUFFIX)))
}

/// The beat file beside `name` (see [`BeatRead`]).
pub fn read_beat(folder: &Path, name: &RecordsName) -> BeatRead {
    match read_beat_small(folder, name) {
        Small::Absent => BeatRead::None,
        Small::Bytes(bytes) => parse_beat(&bytes),
        _ => BeatRead::NotOurs,
    }
}

/// One look at everything beside a records file, made on a blocking thread apart from the rank's rows, so a file
/// that hangs holds the look and never the rows: the records file's size at the look (`lstat`), the end the
/// marker and notice say at that size, and the beat file.
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    pub size: Option<u64>,
    pub end: Option<FolderEnd>,
    pub beat: Small,
}

pub fn look(folder: &Path, name: &RecordsName) -> Look {
    let size = std::fs::metadata(folder.join(&name.file))
        .ok()
        .filter(|found| found.is_file())
        .map(|found| found.len());
    Look {
        size,
        end: size.and_then(|size| read_end(folder, name, size)),
        beat: read_beat_small(folder, name),
    }
}

/// A beat file's bytes, read (see [`BeatRead`]: never [`BeatRead::None`]).
pub fn parse_beat(bytes: &[u8]) -> BeatRead {
    let Ok(Value::Object(document)) = serde_json::from_slice::<Value>(bytes) else {
        return BeatRead::NotOurs;
    };
    let beat = whole(&document, "beat");
    match (document.get("marker").and_then(Value::as_str), beat) {
        (Some(BEAT_MARKER), Some(beat)) => BeatRead::Found(BeatFile {
            attempt: whole(&document, "attempt"),
            beat,
            document,
        }),
        _ => BeatRead::NotOurs,
    }
}

impl BeatFile {
    /// The heartbeat this beat is handed on as, in the `heartbeat` action's fields (`ingest.rs`'s
    /// `Heartbeat`), for the rank the records file's name gives.
    pub fn heartbeat(&self, run_id: &str, rank: i32) -> Value {
        let d = &self.document;
        let mut body = json!({
            "run_id": run_id,
            "rank": rank,
            "phase": word(d.get("phase")).unwrap_or_else(|| "train".to_string()),
        });
        if let Some(interval) = d
            .get("interval_seconds")
            .and_then(Value::as_f64)
            .filter(|s| s.is_finite() && *s >= 0.0)
        {
            body["interval_seconds"] = json!(interval);
        }
        if let Some(work) = whole(d, "work") {
            body["work"] = json!(work);
        }
        if let Some(attempt) = self.attempt {
            body["attempt"] = json!(attempt);
        }
        if let Some(stopped) = d.get("capture_stopped").filter(|value| !value.is_null()) {
            body["capture_stopped"] = stopped.clone();
            body["capture_stopped_step"] = d.get("capture_stopped_step").cloned().unwrap_or(Value::Null);
        }
        body
    }
}

/// The beat counter's looks: says at each look whether a beat was seen.
#[derive(Clone, Debug, Default)]
pub struct BeatLooks {
    last: Option<(Option<i64>, i64)>,
}

impl BeatLooks {
    /// Whether this look is a beat: the first look that finds a beat file, or a change of `(attempt, beat)`
    /// since the last look that found one. A look that finds none changes nothing.
    pub fn look(&mut self, found: Option<&BeatFile>) -> bool {
        let Some(found) = found else {
            return false;
        };
        let now = (found.attempt, found.beat);
        let changed = self.last != Some(now);
        self.last = Some(now);
        changed
    }
}
