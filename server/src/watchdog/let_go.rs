//! What the watchdog keeps of a run it settled and let go of (its status finished or abandoned): each rank's
//! [`LetGo`], read back from the run's last status ([`let_go_ranks`]), against which a folder's later look at the rank
//! is compared, so that a look showing nothing new changes nothing; and the places of the batches a rank refused, read
//! from its carry ([`refusals`]). It reads statuses as JSON values and may use the parent's limits and the words of
//! [`progress`](super::progress); nothing here holds or changes the table of ranks.

use std::collections::{BTreeMap, HashMap};

use serde_json::Value;

use super::{liveness_reason, FolderBeat, RankEnd, REFUSALS_KEPT};

/// What a folder's look at a rank of a run this server settled and let go of (its status finished or
/// abandoned) is compared against, so that a look showing nothing new about it changes nothing and writes
/// nothing (`Ingest`'s folder entries): from the rank's entry and its `restart` carry in that status, the
/// one it was let go of with or, after a restart, the store's `watchdog.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct LetGo {
    attempt: i64,
    /// By column and source, where the rank's furthest batch refused for that column begins (`Progress::refused_at`).
    refused: BTreeMap<String, BTreeMap<String, [i64; 2]>>,
    ended: Option<RankEnd>,
    beat: Option<(i64, i64)>,
    liveness_not_checked: Option<String>,
    lines: (u64, u64),
}

impl LetGo {
    /// The attempt the rank's entry named.
    pub fn attempt(&self) -> i64 {
        self.attempt
    }

    /// Whether a beat looked at after the run settled is nothing new about this rank, which never moves a settled
    /// rank's state backwards (round 7 of lane FR-4, the coordinator's decision): a beat that names no attempt
    /// is never news (it cannot say which session it is, and taking it as one brought a finished rank back as a
    /// resume, `starting` with no last step and no end); one that names an attempt is nothing new when its
    /// `(attempt, beat)` is the last one seen, or, for a rank that ended (closed by its end marker, ended by a
    /// stop notice, or a stream dropped after declaring its end) whose status holds no beat (the run settled
    /// before its first beat was looked at, or it finished over a stream), when it names the attempt that
    /// ended: the SDK's beat thread stops at `close()`, before the end marker or the stop notice is written,
    /// so a beat of that session first seen now is nothing new. A beat naming an attempt older than the
    /// rank's is nothing new too, by the store's order (`Ingest::folder_beat`).
    pub fn beat_unchanged(&self, beat: &FolderBeat) -> bool {
        let Some(attempt) = beat.attempt else {
            return true;
        };
        match self.beat {
            Some(seen) => seen == (attempt, beat.beat),
            None => self.ended.is_some() && attempt == self.attempt,
        }
    }

    /// A batch of `source` refused for `column` that begins at `at`, at or before the furthest one the rank had
    /// refused for it: sent again, nothing new. When the settled rank already filled all [`REFUSALS_KEPT`] places,
    /// an unremembered `(column, source)` is also treated as nothing new so a re-sent refusal past the cap does not
    /// repeatedly wake a settled run let go of.
    pub fn refused_before(&self, column: &str, source: &str, at: [i64; 2]) -> bool {
        if let Some(furthest) = self.refused.get(column).and_then(|sources| sources.get(source)) {
            return at <= *furthest;
        }
        let kept: usize = self.refused.values().map(BTreeMap::len).sum();
        kept >= REFUSALS_KEPT
    }

    /// The same end of the same attempt (`Some`), or no end where it had none (`None`).
    pub fn end_unchanged(&self, end: Option<&RankEnd>, attempt: Option<i64>) -> bool {
        match end {
            Some(end) => self.ended.as_ref() == Some(end) && attempt.is_none_or(|attempt| attempt == self.attempt),
            None => self.ended.is_none(),
        }
    }

    pub fn liveness_unchanged(&self, not_checked: Option<&str>) -> bool {
        self.liveness_not_checked == not_checked.map(liveness_reason)
    }

    pub fn lines_unchanged(&self, lines_skipped: u64, lines_left_out: u64) -> bool {
        self.lines == (lines_skipped, lines_left_out)
    }
}

/// By column and source, where the rank's furthest batch refused for that column begins, from its `restart` carry
/// (`Progress::refused_at`). At most [`REFUSALS_KEPT`] places, the first in the carry's order: a carry written before
/// the bound may hold more, and the rest are counted again if refused again. A place that cannot be read (a column
/// that is not an object of sources, a place that is not two integers) is passed over and the rest kept, with one line
/// on standard error for the rank naming what was passed over (since Dec 6, 2026: until then one such value dropped
/// every place, and the rank counted again, silently, the refusals it had remembered). `run_id` names the run in it.
pub(super) fn refusals(carry: &Value, run_id: &str) -> BTreeMap<String, BTreeMap<String, [i64; 2]>> {
    let mut read: BTreeMap<String, BTreeMap<String, [i64; 2]>> = BTreeMap::new();
    let mut unread: Vec<String> = Vec::new();
    let short = |text: &str| text.chars().take(64).collect::<String>();
    let mut kept = 0;
    match &carry["refused_at"] {
        Value::Null => {}
        Value::Object(columns) => {
            for (column, sources) in columns {
                let Some(sources) = sources.as_object() else {
                    unread.push(short(column));
                    continue;
                };
                for (source, at) in sources {
                    match serde_json::from_value::<[i64; 2]>(at.clone()) {
                        Ok(_) if kept >= REFUSALS_KEPT => {}
                        Ok(at) => {
                            kept += 1;
                            read.entry(column.clone()).or_default().insert(source.clone(), at);
                        }
                        Err(_) => unread.push(format!("{} of {:?}", short(column), short(source))),
                    }
                }
            }
        }
        _ => unread.push("the whole of it".to_string()),
    }
    if !unread.is_empty() {
        crate::say_err!(
            "tensorquill-server: the restart carry of {run_id} rank {} holds refused_at places that cannot be read, \
             passed over: {}; a batch refused there again is counted again",
            carry["rank"],
            unread.join(", ")
        );
    }
    read
}

/// Each rank's [`LetGo`] in `status`, by rank; none when the status is not of a settled run (finished or
/// abandoned): such a run is taken up again by a restarted server, and every look at it is news.
pub fn let_go_ranks(status: &Value) -> Option<HashMap<i32, LetGo>> {
    if !(status["summary"] == "finished" || status["abandoned"] == true) {
        return None;
    }
    let mut carries: HashMap<i64, &Value> = HashMap::new();
    for carry in status["restart"].as_array().map_or(&[][..], Vec::as_slice) {
        if let Some(rank) = carry["rank"].as_i64() {
            carries.entry(rank).or_insert(carry);
        }
    }
    let mut ranks = HashMap::new();
    for entry in status["ranks"].as_array().map_or(&[][..], Vec::as_slice) {
        let Some(rank) = entry["rank"].as_i64().and_then(|rank| i32::try_from(rank).ok()) else {
            continue;
        };
        let carry = carries.get(&i64::from(rank)).copied().unwrap_or(&Value::Null);
        let beat = carry["beat"]
            .as_array()
            .and_then(|pair| Some((pair.first()?.as_i64()?, pair.get(1)?.as_i64()?)));
        ranks.entry(rank).or_insert(LetGo {
            attempt: entry["attempt"].as_i64().unwrap_or(0),
            refused: refusals(carry, status["run_id"].as_str().unwrap_or_default()),
            ended: entry.get("ended").and_then(|end| RankEnd::read(end, true)),
            beat,
            liveness_not_checked: carry["liveness_not_checked"].as_str().map(liveness_reason),
            lines: (
                entry["lines_skipped"].as_u64().unwrap_or(0),
                entry["lines_left_out"].as_u64().unwrap_or(0),
            ),
        });
    }
    Some(ranks)
}
