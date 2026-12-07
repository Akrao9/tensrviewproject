//! The catalog's side of the read API's seam: [`CatalogIndex`], the catalog (lane AN-1) behind `Index`, each of its
//! reads on the blocking pool, and the store path's answers to the same reads with the same bodies
//! (`StoreReader::run_json`, `ranks_json`, `incidents_json`), so the two paths write one shape.
//!
//! It uses the catalog's reader and read types, the bodies of its sibling `bodies` and the parent's `StoreReader`.

use futures::future::BoxFuture;
use futures::FutureExt;

use crate::catalog::{CatalogReader, CatalogState};

use super::bodies::{detail_json, incidents_json, ranks_after, ranks_json, run_json};
use super::error::{from_catalog, ReadError};
use super::json::Json;
use super::seams::{Index, Page, RunsQuery};
use super::{blocking, StoreReader};

// --- the catalog's side of the seam --------------------------------------------------------------

/// The catalog (lane AN-1) behind [`Index`]. Every catalog read blocks, so each runs on the blocking pool
/// of the read API's runtime. `GET /v1/runs` is the catalog's only while it is level (`ready`); a run
/// is the catalog's unless it is being built or resynced (`CatalogReader::is_building`), or the catalog
/// holds no such run (a run stored before its `run.json` or `watchdog.json`), and is then answered from
/// the store. A busy catalog is `503 busy`, not a fall back to the store (section 2.5).
pub struct CatalogIndex {
    reader: CatalogReader,
}

impl CatalogIndex {
    pub fn new(reader: CatalogReader) -> Self {
        Self { reader }
    }

    async fn read<T: Send + 'static>(
        &self,
        work: impl FnOnce(&CatalogReader) -> Result<T, crate::catalog::ReadError> + Send + 'static,
    ) -> Result<T, ReadError> {
        let reader = self.reader.clone();
        blocking(move || work(&reader)).await?.map_err(from_catalog)
    }

    fn off(&self) -> bool {
        self.reader.status().state == CatalogState::Off
    }

    /// A read of one run, none while the run is being built or the catalog is off.
    async fn of_run<T: Send + 'static>(
        &self,
        run_id: &str,
        work: impl FnOnce(&CatalogReader, &str) -> Result<Option<T>, crate::catalog::ReadError> + Send + 'static,
    ) -> Result<Option<T>, ReadError> {
        if self.off() {
            return Ok(None);
        }
        let run_id = run_id.to_string();
        self.read(move |reader| {
            if reader.is_building(&run_id)? {
                Ok(None)
            } else {
                work(reader, &run_id)
            }
        })
        .await
    }
}

impl Index for CatalogIndex {
    fn runs_page<'a>(&'a self, query: &'a RunsQuery) -> BoxFuture<'a, Result<Option<Page>, ReadError>> {
        async move {
            if self.reader.status().state != CatalogState::Ready {
                return Ok(None);
            }
            let asked = crate::catalog::read::RunsQuery {
                project: query.project.clone(),
                state: query.state.clone(),
                limit: query.limit,
                after: query.cursor()?,
            };
            // The page's runs are rendered in the catalog read's own blocking task, not on a worker.
            let (items, next) = self
                .read(move |reader| {
                    let page = reader.runs_page(&asked)?;
                    Ok((page.runs.iter().map(run_json).collect::<Vec<Json>>(), page.next))
                })
                .await?;
            Ok(Some(Page {
                items,
                next_page_token: next.as_ref().map(|cursor| query.token(cursor)),
            }))
        }
        .boxed()
    }

    // Each body is written in the catalog read's own blocking task, never on a worker.
    fn run<'a>(&'a self, run_id: &'a str) -> BoxFuture<'a, Result<Option<String>, ReadError>> {
        async move {
            self.of_run(run_id, |reader, run_id| {
                Ok(reader.run(run_id)?.as_ref().map(|detail| detail_json(detail).text()))
            })
            .await
        }
        .boxed()
    }

    fn ranks_page<'a>(
        &'a self,
        run_id: &'a str,
        limit: usize,
        after: Option<i32>,
    ) -> BoxFuture<'a, Result<Option<String>, ReadError>> {
        async move {
            self.of_run(run_id, move |reader, run_id| {
                Ok(reader
                    .ranks_page(run_id, limit, after)?
                    .as_ref()
                    .map(|page| ranks_json(run_id, page).text()))
            })
            .await
        }
        .boxed()
    }

    fn incidents<'a>(&'a self, run_id: &'a str) -> BoxFuture<'a, Result<Option<String>, ReadError>> {
        async move {
            self.of_run(run_id, |reader, run_id| {
                Ok(reader
                    .incidents(run_id)?
                    .as_deref()
                    .map(|incidents| incidents_json(run_id, incidents).text()))
            })
            .await
        }
        .boxed()
    }

    fn catalog(&self) -> Json {
        let status = self.reader.status();
        Json::obj()
            .with("state", status.state.as_str())
            .with("stale", status.stale)
            .with("built_at_ms", status.built_at_ms)
    }
}

/// The store path's answers to the reads an index can serve, with the bodies the catalog's give, each
/// written on the blocking pool.
impl StoreReader {
    pub async fn run_json(&self, run_id: &str) -> Result<Option<String>, ReadError> {
        let detail = self.run_detail(run_id).await?;
        blocking(move || detail.as_ref().map(|detail| detail_json(detail).text())).await
    }

    pub async fn ranks_json(
        &self,
        run_id: &str,
        limit: usize,
        after: Option<i32>,
    ) -> Result<Option<String>, ReadError> {
        let page = self.ranks_page(run_id, limit, after).await?;
        let run_id = run_id.to_string();
        blocking(move || page.as_ref().map(|page| ranks_json(&run_id, page).text())).await
    }

    pub async fn incidents_json(&self, run_id: &str) -> Result<Option<String>, ReadError> {
        let incidents = self.rank_incidents(run_id).await?;
        let run_id = run_id.to_string();
        blocking(move || {
            incidents
                .as_deref()
                .map(|incidents| incidents_json(&run_id, incidents).text())
        })
        .await
    }
}

/// `/v1/runs/{run_id}/ranks`'s token, read into the rank it ends after.
pub fn ranks_token(run_id: &str, token: Option<&str>) -> Result<Option<i32>, ReadError> {
    ranks_after(run_id, token)
}
