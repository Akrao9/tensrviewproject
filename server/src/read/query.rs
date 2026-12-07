//! The query string and page tokens: [`Query`], a query string's parameters decoded with `url::form_urlencoded`, the
//! rank and run ID a path gives (`parse_rank`, `possible_run_id`), and a page token, JSON text as lowercase hex
//! (`token_of`, `token_from`, `token_query`).
//!
//! It uses `ReadError` of its sibling `error` and `watchdog::MAX_RANKS`, and nothing of the store.

use std::collections::BTreeSet;

use crate::watchdog::MAX_RANKS;

use super::error::ReadError;
use super::json::Json;
use super::MAX_RUN_ID_BYTES;

// --- the query string ---------------------------------------------------------------------------

/// A query string's parameters, decoded with `url::form_urlencoded` (the `query` feature of axum is
/// not built; D9).
#[derive(Clone, Debug, Default)]
pub struct Query {
    pairs: Vec<(String, String)>,
}

impl Query {
    pub fn parse(query: Option<&str>) -> Self {
        Self {
            pairs: url::form_urlencoded::parse(query.unwrap_or("").as_bytes())
                .map(|(key, value)| (key.into_owned(), value.into_owned()))
                .collect(),
        }
    }

    /// Refuses a parameter the path does not take, and one given twice, naming it.
    pub fn only(&self, allowed: &[&str]) -> Result<(), ReadError> {
        let mut seen = BTreeSet::new();
        for (key, _) in &self.pairs {
            if !allowed.contains(&key.as_str()) {
                return Err(ReadError::bad_parameter(
                    key,
                    format!("not a parameter of this path (it takes {})", allowed.join(", ")),
                ));
            }
            if !seen.insert(key.as_str()) {
                return Err(ReadError::bad_parameter(key, "given more than once"));
            }
        }
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        self.pairs
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    /// A whole number from `low` to `high`, `default` when the parameter is not given. A value out of
    /// range is refused, never cut (section 2.4).
    pub fn int(&self, name: &str, default: Option<i64>, low: i64, high: i64) -> Result<Option<i64>, ReadError> {
        let Some(text) = self.get(name) else {
            return Ok(default);
        };
        let value: i64 = text
            .trim()
            .parse()
            .map_err(|_| ReadError::bad_parameter(name, format!("{text:?} is not a whole number")))?;
        if value < low || value > high {
            return Err(ReadError::bad_parameter(
                name,
                format!("{value} is out of range: give {low} to {high}"),
            ));
        }
        Ok(Some(value))
    }

    pub(super) fn attempts(&self) -> Result<bool, ReadError> {
        match self.get("attempts") {
            None | Some("resolved") => Ok(false),
            Some("all") => Ok(true),
            Some(other) => Err(ReadError::bad_parameter(
                "attempts",
                format!("{other:?} is neither resolved nor all"),
            )),
        }
    }

    pub(super) fn steps(&self) -> Result<(Option<i64>, Option<i64>), ReadError> {
        let from = self.int("from_step", None, i64::MIN, i64::MAX)?;
        let to = self.int("to_step", None, i64::MIN, i64::MAX)?;
        if let (Some(from), Some(to)) = (from, to) {
            if from > to {
                return Err(ReadError::bad_parameter(
                    "to_step",
                    format!("{to} is below from_step {from}"),
                ));
            }
        }
        Ok((from, to))
    }
}

/// A rank given in a path: a whole number from 0 to 99,999 (`watchdog::MAX_RANKS`; Q35), in its one
/// spelling: decimal digits with no sign and no leading zero.
pub fn parse_rank(text: &str) -> Result<i32, ReadError> {
    let canonical =
        text == "0" || (!text.starts_with('0') && !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit()));
    if !canonical {
        return Err(ReadError::bad_parameter(
            "rank",
            format!(
                "{text:?} is not a rank: give 0 to {} in decimal digits, with no sign or leading zero",
                MAX_RANKS - 1
            ),
        ));
    }
    let rank: i64 = text
        .parse()
        .map_err(|_| ReadError::bad_parameter("rank", format!("{text:?} is out of range")))?;
    if rank >= i64::from(MAX_RANKS) {
        return Err(ReadError::bad_parameter(
            "rank",
            format!("{rank} is out of range: a rank is 0 to {}", MAX_RANKS - 1),
        ));
    }
    Ok(rank as i32)
}

/// Whether `run_id` is one a run can have, the one rule of the server: ASCII letters, digits, `-`, `_` and
/// `.`, not empty, not `.` or `..`, and no longer than a folder's name (`MAX_RUN_ID_BYTES`), since a run ID
/// becomes a folder's name in the store. Ingest refuses a stream or a beat of any other run ID with
/// INVALID_ARGUMENT, the folder reader lists its records file as not read, and the read API answers
/// `run_not_found` before the store is asked.
pub fn possible_run_id(run_id: &str) -> bool {
    !run_id.is_empty()
        && run_id.len() <= MAX_RUN_ID_BYTES
        && run_id != "."
        && run_id != ".."
        && run_id.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
}

// --- page tokens --------------------------------------------------------------------------------

/// A page token: JSON text as lowercase hex, so it travels in a query string as it is. Opaque to a
/// client, which sends back the one it was given (section 2.4).
pub(super) fn token_of(document: &Json) -> String {
    hex::encode(document.text())
}

pub(super) fn token_from(text: &str) -> Result<Json, ReadError> {
    let bad = || ReadError::bad_parameter("page_token", "not a token this server gave");
    if text.len() > 64 * 1024 {
        return Err(bad());
    }
    let document = hex::decode(text)
        .ok()
        .and_then(|bytes| Json::parse(&bytes))
        .ok_or_else(bad)?;
    if document.get("v").and_then(Json::as_i64) != Some(1) {
        return Err(bad());
    }
    Ok(document)
}

pub(super) fn token_query(document: &Json, query: &str) -> Result<(), ReadError> {
    if document.get("q").and_then(Json::as_str) == Some(query) {
        Ok(())
    } else {
        Err(ReadError::bad_parameter(
            "page_token",
            "was given for another query: send it with the path and parameters it came with",
        ))
    }
}
