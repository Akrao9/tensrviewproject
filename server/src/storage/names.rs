//! What an object's name and folder say, read without opening it: whether it is a part (`part-<first>-<last>.parquet`)
//! or an object of scalar-only rows (`scalars-<first_seq>-<last_seq>.parquet`, `SCALARS_PREFIX`), the range its name
//! gives, and the attempt of the folder it is in (`attempt=<a>/`). As influxdb3_write's `paths.rs` keeps its
//! object paths and their parsing apart from the persister.
//!
//! It uses `object_store`'s `Path` and the parent's `SCALARS_PREFIX`, and nothing else of the store.

use object_store::path::Path;

use super::SCALARS_PREFIX;

/// Whether `path` is a part: a `part-*.parquet` file, the only files `rank_parts`, `max_step`
/// and Python's `_parquet_parts` read.
/// The attempts `parts` belong to, in numeric order, each once.
/// The attempt an object under the rank's folder `dir` belongs to: the partition directly under it,
/// read relative to it; 0 for an object in no `attempt=` partition.
pub(crate) fn attempt_of(dir: &Path, location: &Path) -> i64 {
    location
        .prefix_match(dir)
        .and_then(|mut below| below.next())
        .and_then(|part| {
            part.as_ref()
                .strip_prefix("attempt=")
                .and_then(|attempt| attempt.parse().ok())
        })
        .unwrap_or(0)
}

pub(crate) fn is_part(path: &Path) -> bool {
    path.extension() == Some("parquet") && path.filename().is_some_and(|name| name.starts_with("part-"))
}

/// A part's step range as its name gives it: `part-00000000-00000049.parquet` -> `(0, 49)`,
/// and `part--0000010--0000001.parquet` -> `(-10, -1)`. The `-` between the two numbers is
/// the first one after the first number's own digits; each number may start with a sign.
pub(crate) fn name_steps(path: &Path) -> Option<(i64, i64)> {
    let name = path.filename()?.strip_prefix("part-")?.strip_suffix(".parquet")?;
    let at = name.get(1..)?.find('-')? + 1;
    Some((name[..at].parse().ok()?, name[at + 1..].parse().ok()?))
}

/// Whether `path` is an object of scalar-only rows: a `scalars-*.parquet` file (section 4.5). Never a
/// part.
pub(crate) fn is_scalars(path: &Path) -> bool {
    path.extension() == Some("parquet") && path.filename().is_some_and(|name| name.starts_with(SCALARS_PREFIX))
}

/// An object of scalar-only rows' `seq` range as its name gives it:
/// `scalars-00000000-00000004.parquet` -> `(0, 4)`. A `seq` is never negative, so the name has no sign.
pub(crate) fn name_seqs(path: &Path) -> Option<(i64, i64)> {
    let name = path
        .filename()?
        .strip_prefix(SCALARS_PREFIX)?
        .strip_suffix(".parquet")?;
    let (first, last) = name.split_once('-')?;
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    if !digits(first) || !digits(last) {
        return None;
    }
    Some((first.parse().ok()?, last.parse().ok()?))
}

/// `part-00000000-00000049.parquet` -> `49`.
pub(super) fn name_max_step(path: &Path) -> Option<i64> {
    name_steps(path).map(|(_, last)| last)
}

/// `part-00000000-00000049.parquet` -> `0`.
pub(super) fn name_min_step(path: &Path) -> Option<i64> {
    name_steps(path).map(|(first, _)| first)
}
