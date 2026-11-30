//! The judge's report intake (one-engine contract, section 3, rules I1 to I7): what a Python judge hands
//! the server over the read API's listener, and the checks it passes before the server stores it.
//!
//! **What it is for.** From 0.1.0's one-engine work the detectors run in Python (`RankJudge`), outside the
//! server, and the store keeps one writer, the server (D3). The judge reads the store's parts, judges them,
//! and gives the server two things: a rank's report (`PUT /v1/judge/runs/{run_id}/ranks/{rank}/report`),
//! which the server stores as the rank's `incidents.json` and judges the run state by (as it did its own
//! detectors' report until they were taken out, Nov 30, 2026); and a run's cross-rank object (`PUT /v1/judge/runs/{run_id}/cross-rank`), which it
//! writes into every status of the run.
//!
//! **Off unless asked.** The intake is on only when `TENSORQUILL_JUDGE_TOKEN` holds a token at the start
//! (at least [`TOKEN_MIN`] characters, each printable ASCII other than a space), and then only on a server
//! started with `--http-listen` that holds the store's ingest role; otherwise the start stops with a line saying
//! what is missing. (Until Nov 30, 2026 it also needed `--no-detect`, which changes nothing since.) Without the token a `PUT` on either path answers `404` and nothing
//! else changes (every other request is answered as by a server without the intake). `/v1/status` says which
//! (`judge_intake`).
//!
//! **Who may call.** The read API's `Host` and `Origin` rules as they are, then
//! `Authorization: Bearer <token>`, compared in constant time ([`JudgeToken::matches`]); a wrong or missing
//! token is `401`. The token is never logged or written into an answer.

use std::fmt;
use std::sync::Arc;

use futures::future::BoxFuture;
use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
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
    /// A rank's report as the text the judge sent, read and checked with [`read_report`] against the path: stored
    /// as the rank's `incidents.json` and held for the run state (I3 to I5, I7).
    fn put_report<'a>(&'a self, run_id: &'a str, rank: i32, report: Vec<u8>) -> BoxFuture<'a, Result<(), Refusal>>;

    /// A run's cross-rank object, checked with [`check_cross_rank`]: held for the run and written into every
    /// status of it (I6, I7).
    fn put_cross_rank<'a>(&'a self, run_id: &'a str, object: Value) -> BoxFuture<'a, Result<(), Refusal>>;
}

/// What the intake keeps of a report's text once it passes [`read_report`]: where it stops, and what the run
/// state reads of it (its incidents' kinds, and its `not_checked` entries' `check`, as
/// [`crate::watchdog::RankReport::of_names`] takes them).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReportFacts {
    pub attempt: i64,
    pub last_step: Option<i64>,
    pub kinds: Vec<String>,
    pub checks: Vec<String>,
}

/// A list's entries' string values at one key, read without keeping the entries: the strings, and the first
/// entry with none (not an object, or its value there not a string); or not a list at all.
enum Listed {
    NotList,
    List {
        names: Vec<String>,
        first_without: Option<usize>,
    },
}

/// The top of a report as [`read_report`] reads it: the small keys as values, the lists by their entries' names,
/// `kind_checks` by whether it is an object; every other value passed over without being kept. A key named twice
/// is read at each naming and the last kept, as `serde_json::Value` and Python's `json` keep it.
#[derive(Default)]
struct Top {
    object: bool,
    schema_version: Option<Value>,
    source: Option<Value>,
    run_id: Option<Value>,
    rank: Option<Value>,
    attempt: Option<Value>,
    last_step: Option<Value>,
    incidents: Option<Listed>,
    not_checked: Option<Listed>,
    kind_checks_object: Option<bool>,
}

/// Visitor methods for every JSON type but the one a visitor reads: each gives `$other` (an array's or an object's
/// contents passed over).
macro_rules! any_other {
    ($other:expr) => {
        fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
            Ok($other)
        }
        fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
            Ok($other)
        }
        fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
            Ok($other)
        }
        fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
            Ok($other)
        }
        fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
            Ok($other)
        }
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok($other)
        }
    };
}

/// Any JSON value read and kept nothing of, as strictly as `serde_json::Value` reads it: every value goes through
/// the same `deserialize_any` a `Value` does, so a string is checked as UTF-8 with its escapes (a lone surrogate
/// refused), a number must be one an `f64` holds (`1e400` refused), and arrays and objects count against the same
/// depth limit of 128. (`serde::de::IgnoredAny` skips values without those checks: lane 2S's third round found
/// reports taken that the server's own readers then could not read.)
struct Strict;

impl<'de> DeserializeSeed<'de> for Strict {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Strict {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any JSON value")
    }
    any_other!(());
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<(), A::Error> {
        pass_seq(seq)
    }
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<(), A::Error> {
        pass_map(map)
    }
}

fn pass_seq<'de, A: SeqAccess<'de>>(mut seq: A) -> Result<(), A::Error> {
    while seq.next_element_seed(Strict)?.is_some() {}
    Ok(())
}

fn pass_map<'de, A: MapAccess<'de>>(mut map: A) -> Result<(), A::Error> {
    while map.next_key_seed(Strict)?.is_some() {
        map.next_value_seed(Strict)?;
    }
    Ok(())
}

struct TopSeed;

impl<'de> DeserializeSeed<'de> for TopSeed {
    type Value = Top;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Top, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for TopSeed {
    type Value = Top;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any JSON value")
    }
    any_other!(Top::default());
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Top, A::Error> {
        pass_seq(seq)?;
        Ok(Top::default())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Top, A::Error> {
        let mut top = Top {
            object: true,
            ..Top::default()
        };
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            match key.as_ref() {
                "schema_version" => top.schema_version = Some(map.next_value()?),
                "source" => top.source = Some(map.next_value()?),
                "run_id" => top.run_id = Some(map.next_value()?),
                "rank" => top.rank = Some(map.next_value()?),
                "attempt" => top.attempt = Some(map.next_value()?),
                "last_step" => top.last_step = Some(map.next_value()?),
                "incidents" => top.incidents = Some(map.next_value_seed(ListSeed("kind"))?),
                "not_checked" => top.not_checked = Some(map.next_value_seed(ListSeed("check"))?),
                "kind_checks" => top.kind_checks_object = Some(map.next_value_seed(IsObject)?),
                _ => {
                    map.next_value_seed(Strict)?;
                }
            }
        }
        Ok(top)
    }
}

/// A list read for its entries' string values at one key.
struct ListSeed(&'static str);

impl<'de> DeserializeSeed<'de> for ListSeed {
    type Value = Listed;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Listed, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for ListSeed {
    type Value = Listed;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any JSON value")
    }
    any_other!(Listed::NotList);
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Listed, A::Error> {
        pass_map(map)?;
        Ok(Listed::NotList)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Listed, A::Error> {
        let (mut names, mut first_without, mut at) = (Vec::new(), None, 0usize);
        while let Some(name) = seq.next_element_seed(EntryName(self.0))? {
            match name {
                Some(name) => names.push(name),
                None => {
                    first_without.get_or_insert(at);
                }
            }
            at += 1;
        }
        Ok(Listed::List { names, first_without })
    }
}

/// One entry's string value at a key: none when the entry is not an object or that value is not a string.
struct EntryName(&'static str);

impl<'de> DeserializeSeed<'de> for EntryName {
    type Value = Option<String>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Option<String>, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for EntryName {
    type Value = Option<String>;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any JSON value")
    }
    any_other!(None);
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Option<String>, A::Error> {
        pass_seq(seq)?;
        Ok(None)
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Option<String>, A::Error> {
        let mut found = None;
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            if key == self.0 {
                found = map.next_value_seed(StringOrNone)?;
            } else {
                map.next_value_seed(Strict)?;
            }
        }
        Ok(found)
    }
}

/// A string value, or none for any other.
struct StringOrNone;

impl<'de> DeserializeSeed<'de> for StringOrNone {
    type Value = Option<String>;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Option<String>, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for StringOrNone {
    type Value = Option<String>;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any JSON value")
    }
    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_str<E: de::Error>(self, text: &str) -> Result<Self::Value, E> {
        Ok(Some(text.to_string()))
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Option<String>, A::Error> {
        pass_seq(seq)?;
        Ok(None)
    }
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Option<String>, A::Error> {
        pass_map(map)?;
        Ok(None)
    }
}

/// Whether a value is an object, its contents passed over.
struct IsObject;

impl<'de> DeserializeSeed<'de> for IsObject {
    type Value = bool;
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<bool, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for IsObject {
    type Value = bool;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any JSON value")
    }
    any_other!(false);
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<bool, A::Error> {
        pass_seq(seq)?;
        Ok(false)
    }
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<bool, A::Error> {
        pass_map(map)?;
        Ok(true)
    }
}

fn integer(value: Option<&Value>) -> Option<i64> {
    value.and_then(Value::as_i64)
}

/// A report's text read and checked (I3), the first key wrong named in the reason: one JSON value (text that is
/// not JSON, `NaN` among it, is refused saying so) that is an object; `schema_version` 1; `source`
/// `"tensorquill-server"`; `run_id` and `rank` the path's; `attempt` an integer; `last_step` an integer or null;
/// `incidents` a list whose entries each have a string `kind`; `not_checked` a list; `kind_checks` an object.
/// Other keys are passed over and kept in the text as they are (`"engine": "python"` among them, D2). An integer
/// is a JSON number without a fraction or an exponent that fits in 64 bits.
///
/// The text is read once, as a stream: no tree of it is built, only the small keys' values, the incidents'
/// kinds and the `not_checked` entries' checks are kept (lane 2S's second round: a tree of a 64 MiB report of
/// small entries is many times its size). Every other value is read as strictly as a `serde_json::Value` reads it
/// (`Strict`), so a report taken is one each reader of the server reads back; one it is not is `400`.
pub fn read_report(text: &[u8], run_id: &str, rank: i32) -> Result<ReportFacts, Refusal> {
    let mut deserializer = serde_json::Deserializer::from_slice(text);
    let top = TopSeed
        .deserialize(&mut deserializer)
        .and_then(|top| deserializer.end().map(|()| top))
        .map_err(|error| Refusal::bad(format!("the body is not JSON: {error}")))?;
    if !top.object {
        return Err(Refusal::bad("the report is not a JSON object"));
    }
    if integer(top.schema_version.as_ref()) != Some(1) {
        return Err(Refusal::bad("`schema_version` must be 1"));
    }
    if top.source.as_ref().and_then(Value::as_str) != Some("tensorquill-server") {
        return Err(Refusal::bad("`source` must be \"tensorquill-server\""));
    }
    if top.run_id.as_ref().and_then(Value::as_str) != Some(run_id) {
        return Err(Refusal::bad("`run_id` must be the run ID the path names"));
    }
    if integer(top.rank.as_ref()) != Some(i64::from(rank)) {
        return Err(Refusal::bad("`rank` must be the rank the path names"));
    }
    let Some(attempt) = integer(top.attempt.as_ref()) else {
        return Err(Refusal::bad("`attempt` must be an integer"));
    };
    let last_step = match &top.last_step {
        Some(Value::Null) => None,
        Some(step) if step.as_i64().is_some() => step.as_i64(),
        _ => return Err(Refusal::bad("`last_step` must be an integer or null")),
    };
    let kinds = match top.incidents {
        Some(Listed::List {
            first_without: Some(at),
            ..
        }) => return Err(Refusal::bad(format!("`incidents` entry {at} has no string `kind`"))),
        Some(Listed::List { names, .. }) => names,
        _ => return Err(Refusal::bad("`incidents` must be a list")),
    };
    let checks = match top.not_checked {
        Some(Listed::List { names, .. }) => names,
        _ => return Err(Refusal::bad("`not_checked` must be a list")),
    };
    if top.kind_checks_object != Some(true) {
        return Err(Refusal::bad("`kind_checks` must be an object"));
    }
    Ok(ReportFacts {
        attempt,
        last_step,
        kinds,
        checks,
    })
}

/// The report's text with `"attempt_order": <kind>` added as its last key, so that it is the one read whatever the
/// text held under that key (a key named twice is read as its last naming). `text` is one JSON object with at least
/// one key ([`read_report`] took it), with nothing but white space after its closing brace.
pub fn with_attempt_order(mut text: Vec<u8>, kind: &str) -> Vec<u8> {
    while text.last().is_some_and(u8::is_ascii_whitespace) {
        text.pop();
    }
    debug_assert_eq!(text.last(), Some(&b'}'));
    text.pop();
    text.extend_from_slice(format!(",\"attempt_order\":{}}}", Value::from(kind)).as_bytes());
    text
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

    const GOOD: &str = r#"{"schema_version":1,"source":"tensorquill-server","run_id":"r","rank":0,"attempt":2,"last_step":9,
        "incidents":[{"kind":"grad_spike","x":{"kind":1}},{"kind":"non_finite"}],"not_checked":[{"check":"a"},{"no":1},3],
        "kind_checks":{"a":[1,{"b":null}]},"engine":"python"}"#;

    #[test]
    fn a_report_is_read_for_what_the_run_state_needs_and_nothing_more() {
        let facts = read_report(GOOD.as_bytes(), "r", 0).unwrap();
        assert_eq!(facts.attempt, 2);
        assert_eq!(facts.last_step, Some(9));
        assert_eq!(facts.kinds, ["grad_spike", "non_finite"]);
        assert_eq!(facts.checks, ["a"]);
        // As `Value` reads it: the last naming of a key is the one kept, also inside an entry.
        let twice = GOOD
            .replace("\"attempt\":2", "\"attempt\":\"x\",\"attempt\":3")
            .replace("{\"kind\":\"non_finite\"}", "{\"kind\":\"non_finite\",\"kind\":7}");
        assert_eq!(
            read_report(twice.as_bytes(), "r", 0).unwrap_err().message,
            "`incidents` entry 1 has no string `kind`"
        );
        let null_step = GOOD.replace("\"last_step\":9", "\"last_step\":null");
        assert_eq!(read_report(null_step.as_bytes(), "r", 0).unwrap().last_step, None);
        for (text, names) in [
            ("[1]", "JSON object"),
            ("{", "not JSON"),
            ("{} {}", "not JSON"),
            (r#"{"schema_version": NaN}"#, "not JSON"),
        ] {
            let refused = read_report(text.as_bytes(), "r", 0).unwrap_err();
            assert!(refused.message.contains(names), "{text}: {}", refused.message);
        }
        assert!(read_report(GOOD.as_bytes(), "other", 0)
            .unwrap_err()
            .message
            .contains("run_id"));
        assert!(read_report(GOOD.as_bytes(), "r", 1)
            .unwrap_err()
            .message
            .contains("rank"));
    }

    /// The rule of lane 2S's third round: a report the reader takes is one `serde_json::Value` reads, and one it
    /// cannot read is refused, wherever in the report the fault is (a key the reader passes over, or a field of an
    /// incident beside its kind); the valid neighbours of each fault are taken.
    #[test]
    fn a_report_is_taken_only_if_a_value_reads_it() {
        let deep = |depth: usize| format!("{}{}", "[".repeat(depth), "]".repeat(depth));
        let rest =
            r#""schema_version":1,"source":"tensorquill-server","run_id":"r","rank":0,"attempt":1,"last_step":9"#;
        // Where the fault goes: a key passed over, and a field of an incident.
        type Place<'a> = Box<dyn Fn(&[u8]) -> Vec<u8> + 'a>;
        let places: [Place; 2] = [
            Box::new(|value: &[u8]| {
                [
                    &b"{\"x\":"[..],
                    value,
                    format!(",{rest},\"incidents\":[],\"not_checked\":[],\"kind_checks\":{{}}}}").as_bytes(),
                ]
                .concat()
            }),
            Box::new(|value: &[u8]| {
                [
                    format!("{{{rest},\"incidents\":[{{\"kind\":\"grad_spike\",\"x\":").as_bytes(),
                    value,
                    &b"}],\"not_checked\":[],\"kind_checks\":{}}"[..],
                ]
                .concat()
            }),
        ];
        let bad: Vec<Vec<u8>> = vec![
            b"\"\xff\xfe\"".to_vec(),
            b"\"\\udc80\"".to_vec(),
            b"1e400".to_vec(),
            deep(130).into_bytes(),
        ];
        let good: Vec<Vec<u8>> = vec![
            b"\"\\ud83d\\ude00\"".to_vec(),
            b"1e308".to_vec(),
            deep(120).into_bytes(),
        ];
        for place in &places {
            for value in &bad {
                let text = place(value);
                assert!(serde_json::from_slice::<Value>(&text).is_err());
                let refused = read_report(&text, "r", 0).unwrap_err();
                assert!(
                    refused.message.starts_with("the body is not JSON"),
                    "{}",
                    refused.message
                );
            }
            for value in &good {
                let text = place(value);
                assert!(serde_json::from_slice::<Value>(&text).is_ok());
                assert!(read_report(&text, "r", 0).is_ok(), "{}", String::from_utf8_lossy(&text));
            }
            // The depth limit is the same one: the deepest each takes at this place is the same.
            let deepest = |reads: &dyn Fn(&[u8]) -> bool| {
                (1..200)
                    .take_while(|depth| reads(&place(deep(*depth).as_bytes())))
                    .last()
            };
            let value = deepest(&|text| serde_json::from_slice::<Value>(text).is_ok());
            assert_eq!(value, deepest(&|text| read_report(text, "r", 0).is_ok()));
            assert!(value.is_some_and(|depth| depth > 120 && depth < 130), "{value:?}");
        }
    }

    #[test]
    fn attempt_order_is_the_last_key() {
        let text = with_attempt_order(b"{\"attempt_order\":\"x\",\"a\":1} \n".to_vec(), "first_seen");
        let read: Value = serde_json::from_slice(&text).unwrap();
        assert_eq!(read["attempt_order"], "first_seen");
        assert_eq!(read["a"], 1);
    }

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
