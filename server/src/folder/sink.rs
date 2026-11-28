//! What the folder reader hands on, and to whom (`WAVE_AS_CONTRACT.md` section 11, FR-2's row: "it hands rows and
//! beats to ingest through the same calls a stream uses").
//!
//! The reader is written against [`FolderSink`], so it can be tested with a stand-in and connected to the
//! server's ingest at the seam. [`crate::folder::to_ingest::IngestSink`] is the implementation over what
//! `ingest.rs` offers today: a `DoPut` stream and the `heartbeat` action of the server's own Flight service,
//! called in this process with no listener and no socket. What today's ingest has no call for (the lines
//! counted, a rank whose liveness the folder cannot say, a second writer's files) is a method here that the
//! ingest implementation does not pass on yet; the lane's report names each under "For the seam".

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

/// Why a rank's liveness is or is not judged from the folder (section 5.4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Liveness {
    /// The rank has a beat file the reader looks at, on a filesystem whose type was read as local: each change
    /// of its counter is handed on as a heartbeat ([`FolderSink::beat`]).
    Beats,
    /// Not judged, with the reason: no beat file beside the records file, or the records folder on a network
    /// filesystem or one whose type could not be read (D6, Q10 a). The rank is never to be called silent,
    /// reconnecting or lost for want of beats; its end is still read from the folder.
    NotChecked(String),
}

/// One acknowledgement of a rank's stream: everything the stream sent up to `position` is stored.
#[derive(Clone, Debug, PartialEq)]
pub struct Ack {
    pub position: u64,
    /// The acknowledgement as it came (`{"end_byte_offset", "store_id"}` from today's ingest).
    pub body: serde_json::Value,
}

/// One rank's rows on their way to the store, as one `DoPut` stream carries them.
pub trait RankStream: Send + 'static {
    /// Hands one batch on with its metadata (the keys today's sender puts on a batch, `end_byte_offset` the
    /// stream position after it). Returns once the batch is taken, which is not stored: an [`Ack`] says that.
    fn send(
        &mut self,
        batch: RecordBatch,
        metadata: serde_json::Value,
    ) -> impl Future<Output = Result<(), String>> + Send;

    /// The next acknowledgement, waiting for it; `None` once the stream has ended cleanly and every
    /// acknowledgement has been read, and an error when the stream ended with one.
    fn next_ack(&mut self) -> impl Future<Output = Option<Result<Ack, String>>> + Send;

    /// Ends the stream cleanly, as a sender's `done_writing` does, and returns every acknowledgement still to
    /// come. Called only once the folder says the rank ended (its end batch sent), so a clean close is never
    /// read as an end the folder does not say.
    fn finish(self) -> impl Future<Output = Result<Vec<Ack>, String>> + Send;
}

/// Where the folder reader's rows, beats and counts go.
pub trait FolderSink: Send + Sync + 'static {
    type Stream: RankStream;

    /// Opens a stream for the rank, as a sender's `DoPut` opens one.
    fn open(&self, key: &RankKey) -> impl Future<Output = Result<Self::Stream, String>> + Send;

    /// A change of the rank's beat counter seen at a look, by this process's clock (section 5.3 a): handed on
    /// as a heartbeat. `body` is the heartbeat as today's sender sends it (`run_id`, `rank`, `phase`,
    /// `interval_seconds`, `work`, `attempt`, and `capture_stopped` with `capture_stopped_step` when the
    /// beat file has them).
    fn beat(&self, key: &RankKey, body: &serde_json::Value) -> impl Future<Output = Result<(), String>> + Send;

    /// Whether the rank's liveness is judged from its beat file, said when it is first known and whenever it
    /// changes (section 5.4).
    fn liveness(&self, key: &RankKey, liveness: &Liveness);

    /// The rank's lines skipped and left out before the stored offset (section 2.2, Q13 a), said whenever they
    /// change: the totals, kept in the offset object across a restart.
    fn lines_counted(&self, key: &RankKey, skipped: u64, left_out: u64);

    /// A second writer's records files of the rank (section 7, Q12 a): listed, never stored. Said whenever the
    /// list changes; an empty list when there are none.
    fn writers(&self, key: &RankKey, files: &[String]);
}
