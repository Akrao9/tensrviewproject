//! The judge's report intake (one-engine contract, section 3, rules I1 to I7): what a Python judge hands
//! the server over the read API's listener, and the checks it passes before the server stores it.
//!
//! **What it is for.** From 0.1.0's one-engine work the detectors run in Python (`RankJudge`), outside the
//! server, and the store keeps one writer, the server (D3). The judge reads the store's parts, judges them,
//! and gives the server two things: a rank's report (`PUT /v1/judge/runs/{run_id}/ranks/{rank}/report`),
//! which the server stores as the rank's `incidents.json` and judges the run state by, as it does its own
//! detectors' report; and a run's cross-rank object (`PUT /v1/judge/runs/{run_id}/cross-rank`), which it
//! writes into every status of the run.
//!
//! **Off unless asked.** The intake is on only when `TENSORQUILL_JUDGE_TOKEN` holds a token at the start
//! (at least [`TOKEN_MIN`] characters, each printable ASCII other than a space), and then only on a server
//! started with `--no-detect` and `--http-listen` that holds the store's ingest role; otherwise the start
//! stops with a line saying what is missing. Without the token both paths answer `404` and nothing else
//! changes. `/v1/status` says which (`judge_intake`).
//!
//! **Who may call.** The read API's `Host` and `Origin` rules as they are, then
//! `Authorization: Bearer <token>`, compared in constant time ([`JudgeToken::matches`]); a wrong or missing
//! token is `401`. The token is never logged or written into an answer.

use std::fmt;
use std::sync::Arc;

use futures::future::BoxFuture;
use serde_json::Value;

/// The environment variable the token is read from at the start.
pub const TOKEN_ENV: &str = "TENSORQUILL_JUDGE_TOKEN";

/// The fewest characters a token may have (I1).
pub const TOKEN_MIN: usize = 32;

/// The largest body the intake reads (I3): past it the answer is `413`.
pub const BODY_CAP: usize = 64 * 1024 * 1024;

/// The judge's token, held as bytes. Its `Debug` shows nothing of it.
#[derive(Clone)]
pub struct JudgeToken(Arc<[u8]>);

impl fmt::Debug for JudgeToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("JudgeToken(..)")
    }
}

impl JudgeToken {
    /// The token in `text`, or why it is refused: fewer than [`TOKEN_MIN`] characters, or a character that
    /// is not printable ASCII (a space and control characters among them), which a `Bearer` header cannot
    /// carry as it is. The reason never holds the token.
    pub fn new(text: &str) -> Result<Self, String> {
        if !text.bytes().all(|byte| byte.is_ascii_graphic()) {
            return Err(format!(
                "{TOKEN_ENV} holds a character that is not printable ASCII (a space or a control character among them)"
            ));
        }
        if text.len() < TOKEN_MIN {
            return Err(format!(
                "{TOKEN_ENV} has {} characters: the judge's token needs at least {TOKEN_MIN}",
                text.len()
            ));
        }
        Ok(Self(Arc::from(text.as_bytes())))
    }

    /// The token the environment holds: none when the variable is not set, an error when it is set and
    /// refused ([`JudgeToken::new`]; set and empty is refused too, so a script that meant to give one is told).
    pub fn from_env(value: Option<std::ffi::OsString>) -> Result<Option<Self>, String> {
        match value {
            None => Ok(None),
            Some(value) => match value.into_string() {
                Ok(text) => Self::new(&text).map(Some),
                Err(_) => Err(format!("{TOKEN_ENV} is not UTF-8 text")),
            },
        }
    }

    /// Whether `given` is the token, in time that depends on the token's length only, never on where the
    /// two first differ: every byte of the token is compared, with the given bytes or zeros past their end,
    /// and the lengths are compared the same way.
    pub fn matches(&self, given: &[u8]) -> bool {
        let token: &[u8] = &self.0;
        let mut differ = u8::from(given.len() != token.len());
        for (at, byte) in token.iter().enumerate() {
            differ |= byte ^ given.get(at).copied().unwrap_or(0);
        }
        std::hint::black_box(differ) == 0
    }
}

/// Why the intake did not take what it was given: the answer's status, its code and its message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
}

impl Refusal {
    pub fn new(status: u16, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }

    /// `404 not_found`.
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(404, "not_found", message)
    }

    /// `400 bad_request`: what was given is not what the path takes; the message names the key.
    pub fn bad(message: impl Into<String>) -> Self {
        Self::new(400, "bad_request", message)
    }
}

/// What stores and holds what the judge gives: the ingest at the seam (`ingest/judge_intake.rs`).
pub trait JudgeIntake: Send + Sync {
    /// A rank's report, checked with [`check_report`] against the path: stored as the rank's
    /// `incidents.json` and held for the run state (I3 to I5, I7).
    fn put_report<'a>(&'a self, run_id: &'a str, rank: i32, report: Value) -> BoxFuture<'a, Result<(), Refusal>>;

    /// A run's cross-rank object, checked with [`check_cross_rank`]: held for the run and written into every
    /// status of it (I6, I7).
    fn put_cross_rank<'a>(&'a self, run_id: &'a str, object: Value) -> BoxFuture<'a, Result<(), Refusal>>;
}

fn integer(value: &Value) -> Option<i64> {
    value.as_i64()
}

/// The keys a report must have, and their types (I3), the first one wrong named in the reason: a JSON
/// object; `schema_version` 1; `source` `"tensorquill-server"`; `run_id` and `rank` the path's; `attempt` an
/// integer; `last_step` an integer or null; `incidents` a list whose entries each have a string `kind`;
/// `not_checked` a list; `kind_checks` an object. Other keys are kept as they are (`"engine": "python"`
/// among them, D2). An integer is a JSON number without a fraction or an exponent that fits in 64 bits.
pub fn check_report(report: &Value, run_id: &str, rank: i32) -> Result<(), Refusal> {
    let Some(object) = report.as_object() else {
        return Err(Refusal::bad("the report is not a JSON object"));
    };
    let key = |name: &str| object.get(name).unwrap_or(&Value::Null);
    if integer(key("schema_version")) != Some(1) {
        return Err(Refusal::bad("`schema_version` must be 1"));
    }
    if key("source").as_str() != Some("tensorquill-server") {
        return Err(Refusal::bad("`source` must be \"tensorquill-server\""));
    }
    if key("run_id").as_str() != Some(run_id) {
        return Err(Refusal::bad("`run_id` must be the run ID the path names"));
    }
    if integer(key("rank")) != Some(i64::from(rank)) {
        return Err(Refusal::bad("`rank` must be the rank the path names"));
    }
    if integer(key("attempt")).is_none() {
        return Err(Refusal::bad("`attempt` must be an integer"));
    }
    match object.get("last_step") {
        Some(Value::Null) => {}
        Some(step) if integer(step).is_some() => {}
        _ => return Err(Refusal::bad("`last_step` must be an integer or null")),
    }
    let Some(incidents) = key("incidents").as_array() else {
        return Err(Refusal::bad("`incidents` must be a list"));
    };
    if let Some(at) = incidents.iter().position(|incident| !incident["kind"].is_string()) {
        return Err(Refusal::bad(format!("`incidents` entry {at} has no string `kind`")));
    }
    if !key("not_checked").is_array() {
        return Err(Refusal::bad("`not_checked` must be a list"));
    }
    if !key("kind_checks").is_object() {
        return Err(Refusal::bad("`kind_checks` must be an object"));
    }
    Ok(())
}

/// The keys of a cross-rank object (I6).
pub const CROSS_RANK_KEYS: [&str; 3] = ["duplicate_batches", "ranks_compared", "replica"];

/// The shape a cross-rank object must have (I6), in the shapes a status carries them and its readers read
/// them (`_ranks_compared`, `detect_watchdog_incidents` and `_replica_from_status` in `evidence.py`): a JSON
/// object with exactly [`CROSS_RANK_KEYS`]; `duplicate_batches` an object or null; `ranks_compared` a list of
/// ranks (integers from 0); `replica` null or an object with `steps` and `replica_drift` lists and a finite
/// number `tolerance` (a `replica` without them is one Python's reader calls unreadable). The first key wrong
/// is named.
pub fn check_cross_rank(object: &Value) -> Result<(), Refusal> {
    let Some(members) = object.as_object() else {
        return Err(Refusal::bad("the cross-rank object is not a JSON object"));
    };
    for key in CROSS_RANK_KEYS {
        if !members.contains_key(key) {
            return Err(Refusal::bad(format!("`{key}` is missing (null when there is none)")));
        }
    }
    if let Some(other) = members.keys().find(|key| !CROSS_RANK_KEYS.contains(&key.as_str())) {
        return Err(Refusal::bad(format!(
            "`{other}` is not a key of the cross-rank object (duplicate_batches, ranks_compared, replica)"
        )));
    }
    if !(object["duplicate_batches"].is_null() || object["duplicate_batches"].is_object()) {
        return Err(Refusal::bad("`duplicate_batches` must be an object or null"));
    }
    let ranks_ok = object["ranks_compared"].as_array().is_some_and(|ranks| {
        ranks.iter().all(|rank| {
            rank.as_i64()
                .is_some_and(|rank| (0..=i64::from(i32::MAX)).contains(&rank))
        })
    });
    if !ranks_ok {
        return Err(Refusal::bad("`ranks_compared` must be a list of ranks"));
    }
    let replica = &object["replica"];
    if !replica.is_null() {
        let readable = replica.is_object()
            && replica["steps"].is_array()
            && replica["replica_drift"].is_array()
            && replica["tolerance"].as_f64().is_some_and(f64::is_finite);
        if !readable {
            return Err(Refusal::bad(
                "`replica` must be null or an object with `steps` and `replica_drift` lists and a finite `tolerance`",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_is_compared_whole_and_shows_nothing() {
        let token = JudgeToken::new(&"a".repeat(32)).unwrap();
        assert!(token.matches("a".repeat(32).as_bytes()));
        assert!(!token.matches("a".repeat(31).as_bytes()));
        assert!(!token.matches("a".repeat(33).as_bytes()));
        assert!(!token.matches(format!("{}b", "a".repeat(31)).as_bytes()));
        assert!(!token.matches(b""));
        assert_eq!(format!("{token:?}"), "JudgeToken(..)");
        assert!(JudgeToken::new(&"a".repeat(31)).unwrap_err().contains("31 characters"));
        assert!(JudgeToken::new(&format!("{} ", "a".repeat(32))).is_err());
        assert!(JudgeToken::from_env(None).unwrap().is_none());
        assert!(JudgeToken::from_env(Some("".into())).is_err());
        let refused = JudgeToken::new(&"\u{e9}".repeat(40)).unwrap_err();
        assert!(!refused.contains('\u{e9}'), "{refused}");
    }
}
