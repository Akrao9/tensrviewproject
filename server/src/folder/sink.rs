//! What the folder reader hands on, and to whom (`WAVE_AS_CONTRACT.md` section 11, FR-2's row: "it hands rows and
//! beats to ingest through the same calls a stream uses").
//!
//! The reader is written against [`FolderSink`], shaped to the entries lane FR-4 built in `ingest.rs` for it
//! (`Ingest::folder_rows` and `FolderRows`, `folder_beat`, `folder_end`, `folder_liveness`, `folder_lines`);
//! [`crate::folder::to_ingest_fr4::Fr4Sink`] is the implementation over them, and tests use stand-ins.
//!
//! What the reader calls, and when:
//! - [`FolderSink::rows`] opens a rank's rows; [`RankRows::put`] each batch; [`RankRows::acknowledged`] at
//!   every pass: a file's offset moves only to a position acknowledged (F4); after an error, new rows, read
//!   again from the offset last stored; [`RankRows::close`] once the folder says the rank ended.
//! - [`FolderSink::beat`] at every look once the rank's backlog has been read, with the beat file's bytes; the
//!   sink tells a beat (a change of `(attempt, beat)`) from a look that saw none.
//! - [`FolderSink::end`] at every look once every complete line is sent: the end the marker or the notice
//!   says, or none once neither matches the file (idempotent).
//! - [`FolderSink::liveness`] at the first look and whenever it changes; [`FolderSink::lines_counted`] when the
//!   counts stored change, and at a start that restores them; [`FolderSink::writers`] when a rank's second
//!   writers change.

use std::future::Future;

use arrow::record_batch::RecordBatch;

/// A rank of a run, as its records file's name gives it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RankKey {
    pub run_id: String,
    pub rank: i32,
}

impl std::fmt::Display for RankKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} rank {}", self.run_id, self.rank)
    }
}

/// Why a sink's call failed, by what the reader does next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SinkError {
    /// A typed refusal: the sink marks these rows as at fault, refused again if sent again unchanged (ingest's
    /// `tensorquill-refused: rows`). The reader halves the batch to the line(s), leaves them out and counts them.
    Refused(String),
    /// Busy for now (`RESOURCE_EXHAUSTED`, `UNAVAILABLE`): the rank waits, nothing left out.
    Busy(String),
    /// Anything else, an unmarked refusal and a panic among them: the rank waits, as for `Busy`.
    Failed(String),
}

impl std::fmt::Display for SinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SinkError::Refused(why) => write!(f, "refused: {why}"),
            SinkError::Busy(why) => write!(f, "busy: {why}"),
            SinkError::Failed(why) => write!(f, "failed: {why}"),
        }
    }
}

/// One rank's rows on their way to the store, taken as one `DoPut` stream of the rank takes them.
pub trait RankRows: Send + 'static {
    /// One batch with its metadata (the keys today's sender puts on a batch, `end_byte_offset` the position
    /// after it). Returns once the batch is taken, which is not stored. An error ends these rows: the reader
    /// makes new ones and sends again from the offset last stored.
    fn put(
        &mut self,
        batch: RecordBatch,
        metadata: serde_json::Value,
    ) -> impl Future<Output = Result<(), SinkError>> + Send;

    /// The highest position acknowledged so far (every row before it stored), none before the first; an error
    /// when the rows have failed. Does not wait.
    fn acknowledged(&mut self) -> Result<Option<u64>, SinkError>;

    /// Asks for what is held to be stored now; the position acknowledged after it.
    fn flush(&mut self) -> impl Future<Output = Result<Option<u64>, SinkError>> + Send;

    /// Stores what is held and lets the rank's rows go; the position acknowledged at the end.
    fn close(self) -> impl Future<Output = Result<Option<u64>, SinkError>> + Send;
}

/// Where the folder reader's rows, beats, ends and counts go.
pub trait FolderSink: Send + Sync + 'static {
    type Rows: RankRows;

    /// The rank's rows, as a sender's `DoPut` opens a stream.
    fn rows(&self, key: &RankKey) -> impl Future<Output = Result<Self::Rows, SinkError>> + Send;

    /// One look at the rank's beat file, its bytes as read (section 5.3 a: a beat is a change seen at a look,
    /// timed by this process's clock; no time in the file is read). Whether the look was a beat.
    fn beat(&self, key: &RankKey, bytes: &[u8]) -> impl Future<Output = Result<bool, String>> + Send;

    /// One look at the rank's end (sections 5.1 and 9): the end the folder says (`{"state": "closed",
    /// "outcome", "exception"?}` or `{"state": "capture_stopped", "reason", "step"}`) with the attempt its file
    /// names, or none once neither the marker nor the notice matches the records file. Whether it was taken.
    fn end(
        &self,
        key: &RankKey,
        end: Option<&serde_json::Value>,
        attempt: Option<i64>,
    ) -> impl Future<Output = Result<bool, String>> + Send;

    /// Whether the rank's liveness is judged from its beat file (section 5.4, Q10 a): `Some(reason)` when it is
    /// not (no beat file, or the records folder on a network filesystem or one whose type could not be read).
    fn liveness(&self, key: &RankKey, not_checked: Option<&str>) -> impl Future<Output = ()> + Send;

    /// The rank's lines skipped and left out before the stored offset (section 2.2, Q13 a): the totals.
    fn lines_counted(&self, key: &RankKey, skipped: u64, left_out: u64) -> impl Future<Output = ()> + Send;

    /// A second writer's records files of the rank (section 7, Q12 a): listed, never stored; an empty list once
    /// there are none.
    fn writers(&self, key: &RankKey, files: &[String]);
}
