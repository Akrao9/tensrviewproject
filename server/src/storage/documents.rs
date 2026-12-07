//! The JSON documents of a run and of its ranks: the run's status (`watchdog.json`, [`STATUS_FILE`]) and manifest
//! (`run.json`, [`MANIFEST_FILE`]), and each rank's report (`incidents.json`, [`INCIDENTS_FILE`]), each replaced
//! whole by one put and read back whole.
//!
//! It uses `Storage` (its store and root), `object_store`'s get and put, and serde_json.

use bytes::Bytes;
use object_store::path::Path;
use object_store::{ObjectStoreExt, PutPayload};

use crate::catalog::events::CatalogEvent;

use super::{Error, Storage};

/// The rank's report: `runs/<run_id>/rank=<rank>/incidents.json`, what the judge found (through the judge's
/// intake), or, in a store written before Nov 30, 2026, what the server's own detectors found.
pub const INCIDENTS_FILE: &str = "incidents.json";

/// The run's status, `runs/<run_id>/watchdog.json`, and its manifest, `runs/<run_id>/run.json`.
pub const STATUS_FILE: &str = "watchdog.json";
pub const MANIFEST_FILE: &str = "run.json";

impl Storage {
    /// Replaces `runs/<run_id>/watchdog.json`, the run's progress status. One `PUT`: a reader
    /// sees the old document or the new one, never a mixture, on local disk (`object_store`
    /// writes a temporary file and renames it), S3 and GCS alike.
    pub async fn write_status(&self, run_id: &str, document: &serde_json::Value) -> Result<(), Error> {
        let path = self.status_path(run_id);
        let bytes = Bytes::from(serde_json::to_vec_pretty(document)?);
        self.store.put(&path, PutPayload::from(bytes.clone())).await?;
        self.offer(|| CatalogEvent::Status {
            run_id: run_id.to_string(),
            document: bytes,
        });
        Ok(())
    }

    fn status_path(&self, run_id: &str) -> Path {
        self.root.clone().join("runs").join(run_id).join(STATUS_FILE)
    }

    /// `runs/<run_id>/watchdog.json` as it was last written, or none if it was never written or
    /// is not JSON.
    pub async fn read_status(&self, run_id: &str) -> Result<Option<serde_json::Value>, Error> {
        match self.store.get(&self.status_path(run_id)).await {
            Ok(response) => Ok(serde_json::from_slice(&response.bytes().await?).ok()),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// The rank's `incidents.json` as it was last written, or none if it was never written or is not
    /// JSON. Only tests read it.
    #[cfg(test)]
    pub async fn read_incidents(&self, run_id: &str, rank: i32) -> Result<Option<serde_json::Value>, Error> {
        match self.store.get(&self.rank_dir(run_id, rank).join(INCIDENTS_FILE)).await {
            Ok(response) => Ok(serde_json::from_slice(&response.bytes().await?).ok()),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// Replaces `runs/<run_id>/run.json`, the run's manifest: its project, name and setup, as
    /// rank 0's sender gave it.
    pub async fn write_manifest(&self, run_id: &str, document: &serde_json::Value) -> Result<(), Error> {
        let path = self.manifest_path(run_id);
        let bytes = Bytes::from(serde_json::to_vec_pretty(document)?);
        self.store.put(&path, PutPayload::from(bytes.clone())).await?;
        self.offer(|| CatalogEvent::Manifest {
            run_id: run_id.to_string(),
            document: bytes,
        });
        Ok(())
    }

    fn manifest_path(&self, run_id: &str) -> Path {
        self.root.clone().join("runs").join(run_id).join(MANIFEST_FILE)
    }

    /// The rank's `incidents.json` as the text stored, or none if it was never written. For the judge's intake,
    /// which reads a report without building a tree of it (`judge::read_report`).
    pub async fn read_incidents_text(&self, run_id: &str, rank: i32) -> Result<Option<Bytes>, Error> {
        match self.store.get(&self.rank_dir(run_id, rank).join(INCIDENTS_FILE)).await {
            Ok(response) => Ok(Some(response.bytes().await?)),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// Replaces `runs/<run_id>/rank=<rank>/incidents.json` with `text` as it is (a judge's report, one JSON object
    /// checked by the intake), one `PUT` as [`Storage::write_incidents`], and offers it to the catalog.
    pub async fn write_incidents_text(&self, run_id: &str, rank: i32, text: Bytes) -> Result<(), Error> {
        let path = self.rank_dir(run_id, rank).join(INCIDENTS_FILE);
        self.store.put(&path, PutPayload::from(text.clone())).await?;
        self.offer(|| CatalogEvent::Report {
            run_id: run_id.to_string(),
            rank,
            document: text,
        });
        Ok(())
    }

    /// Replaces `runs/<run_id>/rank=<rank>/incidents.json` with `document`, written as pretty JSON. The judge's
    /// reports are written as their text (`write_incidents_text`); this one is for tests and tools.
    pub async fn write_incidents(&self, run_id: &str, rank: i32, document: &serde_json::Value) -> Result<(), Error> {
        let path = self.rank_dir(run_id, rank).join(INCIDENTS_FILE);
        let bytes = Bytes::from(serde_json::to_vec_pretty(document)?);
        self.store.put(&path, PutPayload::from(bytes.clone())).await?;
        self.offer(|| CatalogEvent::Report {
            run_id: run_id.to_string(),
            rank,
            document: bytes,
        });
        Ok(())
    }
}
