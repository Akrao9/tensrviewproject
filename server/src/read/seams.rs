//! The read API's two seams: [`Index`], the reads an index of the store can serve (the catalog's, `CatalogIndex`, or
//! none, [`NoIndex`]), and [`HeldRows`], what a rank's stream holds above `stored_through` and has not written
//! ([`Held`], lane FR-4's counters in `ingest.rs`); and what `GET /v1/runs` asks for ([`RunsQuery`]) and one page of a
//! listing ([`Page`]).
//!
//! It uses `Json`, `ReadError` and the page tokens of its siblings, the catalog's runs cursor, and
//! `crate::ingest::Ingest`'s counters, named in full.

use futures::future::BoxFuture;
use futures::FutureExt;

use crate::catalog::read::RunsCursor;

use super::error::ReadError;
use super::json::Json;
use super::query::{token_from, token_of, token_query};
#[cfg(doc)]
use super::CatalogIndex;

// --- the two seams ------------------------------------------------------------------------------

/// What `GET /v1/runs` asks for (section 2.2).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunsQuery {
    pub project: Option<String>,
    pub state: Option<String>,
    /// 1 to 1,000; 100 by default.
    pub limit: usize,
    pub page_token: Option<String>,
}

impl RunsQuery {
    /// What a runs token is bound to: the filters, not the page's size.
    fn filters(&self) -> String {
        format!("{:?}|{:?}", self.project, self.state)
    }

    /// Where the page starts: the token's cursor, the same for the catalog and the store path.
    pub fn cursor(&self) -> Result<Option<RunsCursor>, ReadError> {
        let Some(token) = &self.page_token else {
            return Ok(None);
        };
        let document = token_from(token)?;
        token_query(&document, &self.filters())?;
        let run_id = document
            .get("r")
            .and_then(Json::as_str)
            .ok_or_else(|| ReadError::bad_parameter("page_token", "not a token this server gave"))?;
        Ok(Some(RunsCursor {
            status_written_ms: document.get("w").and_then(Json::as_i64),
            run_id: run_id.to_string(),
        }))
    }

    pub(super) fn token(&self, cursor: &RunsCursor) -> String {
        token_of(
            &Json::obj()
                .with("v", 1i64)
                .with("q", self.filters())
                .with("w", cursor.status_written_ms)
                .with("r", cursor.run_id.as_str()),
        )
    }
}

/// One page of a listing: its items and the token for the next, none on the last page.
#[derive(Clone, Debug, PartialEq)]
pub struct Page {
    pub items: Vec<Json>,
    pub next_page_token: Option<String>,
}

/// The reads an index of the store can serve. Each gives `Ok(None)` when it does not serve this read
/// now, and the read is answered from the store (section 2.6): every method's default, so [`NoIndex`]
/// is the store path alone. [`CatalogIndex`] is the catalog's.
pub trait Index: Send + Sync {
    /// `GET /v1/runs`: newest status first, then by run ID, a run with no status last.
    fn runs_page<'a>(&'a self, _query: &'a RunsQuery) -> BoxFuture<'a, Result<Option<Page>, ReadError>> {
        async { Ok(None) }.boxed()
    }

    /// `GET /v1/runs/{run_id}`: its body.
    fn run<'a>(&'a self, _run_id: &'a str) -> BoxFuture<'a, Result<Option<String>, ReadError>> {
        async { Ok(None) }.boxed()
    }

    /// `GET /v1/runs/{run_id}/ranks`, from just after rank `after`: its body.
    fn ranks_page<'a>(
        &'a self,
        _run_id: &'a str,
        _limit: usize,
        _after: Option<i32>,
    ) -> BoxFuture<'a, Result<Option<String>, ReadError>> {
        async { Ok(None) }.boxed()
    }

    /// `GET /v1/runs/{run_id}/incidents`: its body.
    fn incidents<'a>(&'a self, _run_id: &'a str) -> BoxFuture<'a, Result<Option<String>, ReadError>> {
        async { Ok(None) }.boxed()
    }

    /// `/v1/status`'s `catalog`: `{"state": "ready" | "building" | "off", "stale": N, "built_at_ms"}`.
    fn catalog(&self) -> Json {
        Json::obj()
            .with("state", "off")
            .with("stale", 0i64)
            .with("built_at_ms", Json::Null)
    }
}

/// No index: every read from the store.
pub struct NoIndex;

impl Index for NoIndex {}

/// What a rank's stream holds above `stored_through` and has not written (section 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Held {
    pub rows: u64,
    pub first_step: i64,
    pub last_step: i64,
}

/// The source of [`Held`]: lane FR-4's counters in `ingest.rs` at the seam, read without taking the
/// rank buffer lock. None when nothing is held or this server holds no stream for the rank.
pub trait HeldRows: Send + Sync {
    fn held(&self, run_id: &str, rank: i32) -> Option<Held>;
}

/// The ingest's counters (lane FR-4's `Ingest::held`) as the read API's held rows: read without the rank
/// buffer lock.
impl HeldRows for crate::ingest::Ingest {
    fn held(&self, run_id: &str, rank: i32) -> Option<Held> {
        crate::ingest::Ingest::held(self, run_id, rank).map(|held| Held {
            rows: held.rows,
            first_step: held.first_step,
            last_step: held.last_step,
        })
    }
}

pub(super) fn held_json(held: Option<Held>) -> Json {
    held.map_or(Json::Null, |held| {
        Json::obj()
            .with("rows", held.rows)
            .with("first_step", held.first_step)
            .with("last_step", held.last_step)
    })
}
