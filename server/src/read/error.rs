//! The read API's errors (section 2.5): [`ReadError`], an HTTP status, a code and a sentence for the client, and
//! how a catalog read's error is answered (`from_catalog`).
//!
//! It uses `Json` of its sibling `json` and the catalog's error type, named in full, and nothing of the store.

use std::fmt;

use object_store::path::Path;

use super::json::Json;

// --- errors -------------------------------------------------------------------------------------

/// An error of section 2.5: its HTTP status, its code and a sentence for the client. `cause`, when there
/// is one, is for the server's log only (it can name a local path or the store's own words); `http.rs`
/// writes the error as `{"error": {"code", "message"}}` and logs the cause of every 5xx but `busy`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadError {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
    /// Seconds for `Retry-After`, on `busy`.
    pub retry_after: Option<u64>,
    /// What the log says: never in the body.
    pub cause: Option<String>,
}

impl ReadError {
    pub fn new(status: u16, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
            retry_after: None,
            cause: None,
        }
    }

    fn because(mut self, cause: impl fmt::Display) -> Self {
        self.cause = Some(cause.to_string());
        self
    }

    pub fn bad_parameter(name: &str, why: impl fmt::Display) -> Self {
        Self::new(400, "bad_parameter", format!("{name}: {why}"))
    }

    pub fn unknown_column(name: &str) -> Self {
        Self::new(
            400,
            "unknown_column",
            format!("no part of this rank has a column {name:?}"),
        )
    }

    pub fn run_not_found(run_id: &str) -> Self {
        let shown: String = run_id.chars().take(80).collect();
        Self::new(404, "run_not_found", format!("the store holds no run {shown:?}"))
    }

    pub fn rank_not_found(run_id: &str, rank: i32) -> Self {
        Self::new(404, "rank_not_found", format!("run {run_id:?} has no rank {rank}"))
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(404, "not_found", message)
    }

    pub fn view_changed() -> Self {
        Self::new(
            409,
            "view_changed",
            "an attempt that starts at or below this page's boundary was stored since the token was given; start again without page_token",
        )
    }

    /// The store failed a request: the body says so, the log says what and where.
    pub fn store(cause: impl fmt::Display) -> Self {
        Self::new(
            503,
            "store_unavailable",
            "the store did not answer this read; the server's log has the cause",
        )
        .because(cause)
    }

    /// Anything else: the body says the read failed, the log says why.
    pub fn internal(cause: impl fmt::Display) -> Self {
        Self::new(500, "internal", "the read failed; the server's log has the cause").because(cause)
    }

    /// What the store holds cannot be read as what the route needs (a part that is not Parquet or does
    /// not decode, a document that is not JSON, an object the store refuses to give): `503
    /// store_unavailable`, the store's failure to give the route what it needs, never `500`, which is
    /// the server's own. The log names the object and the cause; the body names neither (section 2.5).
    pub fn unreadable(location: &Path, cause: impl fmt::Display) -> Self {
        Self::new(
            503,
            "store_unavailable",
            "what the store holds for this read cannot be read as it should be; the server's log names it",
        )
        .because(format!("{location} cannot be read: {cause}"))
    }

    /// A document whose whole read would cost more than the whole budget is not read: `503
    /// store_unavailable` saying its size and the most the read API reads whole.
    pub fn out_of_order(points: usize, cap: usize) -> Self {
        Self::new(
            503,
            "store_unavailable",
            format!(
                "the store holds this rank's rows out of step order; ordering them would hold {points} points, \
                 more than the {cap} bytes the read API holds for a read"
            ),
        )
    }

    pub fn too_large(name: &str, size: u64, most: usize) -> Self {
        Self::new(
            503,
            "store_unavailable",
            format!(
                "the store's {name} is {size} bytes; the read API reads a document of at most {most} bytes whole \
                 (its bodies' budget)"
            ),
        )
    }

    pub fn busy(waited: std::time::Duration) -> Self {
        let mut error = Self::new(
            503,
            "busy",
            format!("every read was in use for {:.1} s; try again", waited.as_secs_f64()),
        );
        error.retry_after = Some(1);
        error
    }

    /// `Retry-After` in `seconds`: what the wait it stands for needs (`http::Budget::take`).
    pub fn retry_in(mut self, seconds: u64) -> Self {
        self.retry_after = Some(seconds.max(1));
        self
    }

    /// The error's JSON body.
    pub fn body(&self) -> String {
        Json::obj()
            .with(
                "error",
                Json::obj()
                    .with("code", self.code)
                    .with("message", self.message.as_str()),
            )
            .text()
    }
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{} {}: {}", self.status, self.code, self.message)?;
        if let Some(cause) = &self.cause {
            write!(f, " ({cause})")?;
        }
        Ok(())
    }
}

/// A catalog read's error as the read API answers it (section 2.5).
pub(super) fn from_catalog(error: crate::catalog::ReadError) -> ReadError {
    match error {
        crate::catalog::ReadError::Busy => ReadError::busy(crate::catalog::read::BUSY_AFTER),
        crate::catalog::ReadError::BadParameter { name, message } => ReadError::bad_parameter(name, message),
        crate::catalog::ReadError::Catalog(cause) => ReadError::internal(format!("the catalog: {cause}")),
    }
}
