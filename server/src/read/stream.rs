//! Stored documents written as they are read: a run's `watchdog.json` and a rank's `incidents.json` checked by a first
//! read (`StoreReader::check_document`, [`CheckedDocument`]) and then written compact into the answer as they are read
//! again ([`Compactor`], `stream_document`), a piece at a time, never whole in memory.
//!
//! It uses the parent's `StoreReader` and `ReadError`, the digests of its sibling `digest`, `object_store`'s gets, and
//! the blocking pool of the runtime the read is on.

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;
use futures::StreamExt;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};

use super::digest::{Digest, StreamRead, DOCUMENT_BUFFER};
use super::hold::RESERVE_FLOOR_BYTES;
use super::json::Json;
use super::runs::integer_of;
use super::{blocking, possible_run_id, under_a_file, ReadError, StoreReader};

// --- documents written as they are read ------------------------------------------------------------

/// A document's bytes as they are read from the store, compact, a piece at a time.
pub type DocumentStream = tokio::sync::mpsc::Receiver<Result<Bytes, std::io::Error>>;

/// What a document written as it is read holds of the budget: the pieces in the channel, the one being
/// read and the one being written, and the floor.
pub const STREAM_COST: usize = 4 * STREAM_PIECE + RESERVE_FLOOR_BYTES;

/// A stored JSON document written compact as it is read: the white space between its tokens left out,
/// every other byte as stored (a number, a string's escapes, a key named twice), so its text is the
/// document's own. With `behind`, its top-level `behind` is written `true` at its place, or last.
pub(super) struct Compactor {
    behind: bool,
    in_string: bool,
    escape: bool,
    depth: usize,
    /// At the top level: a key is next, or being read (its bytes); the last key read; members so far.
    expect_key: bool,
    key: Option<Vec<u8>>,
    last_key: Vec<u8>,
    members: usize,
    wrote_behind: bool,
    /// The top-level value being passed over (a stored `behind` written `true`), and its nesting.
    skipping: bool,
    skip_depth: usize,
}

impl Compactor {
    pub(super) fn new(behind: bool) -> Self {
        Self {
            behind,
            in_string: false,
            escape: false,
            depth: 0,
            expect_key: false,
            key: None,
            last_key: Vec::new(),
            members: 0,
            wrote_behind: false,
            skipping: false,
            skip_depth: 0,
        }
    }

    pub(super) fn feed(&mut self, bytes: &[u8], out: &mut Vec<u8>) {
        for &byte in bytes {
            if self.skipping && !self.skip(byte) {
                continue;
            }
            if self.in_string {
                out.push(byte);
                if self.escape {
                    self.escape = false;
                } else if byte == b'\\' {
                    self.escape = true;
                } else if byte == b'"' {
                    self.in_string = false;
                    if let Some(key) = self.key.take() {
                        self.last_key = key;
                        self.members += 1;
                    }
                    continue;
                }
                if let Some(key) = self.key.as_mut() {
                    key.push(byte);
                }
                continue;
            }
            match byte {
                b' ' | b'\t' | b'\n' | b'\r' => {}
                b'"' => {
                    self.in_string = true;
                    if self.depth == 1 && self.expect_key {
                        self.key = Some(Vec::new());
                        self.expect_key = false;
                    }
                    out.push(byte);
                }
                b'{' | b'[' => {
                    self.depth += 1;
                    if self.depth == 1 && byte == b'{' {
                        self.expect_key = true;
                    }
                    out.push(byte);
                }
                b'}' | b']' => {
                    if self.depth == 1 && byte == b'}' && self.behind && !self.wrote_behind {
                        out.extend_from_slice(if self.members > 0 {
                            b",\"behind\":true".as_slice()
                        } else {
                            b"\"behind\":true".as_slice()
                        });
                        self.wrote_behind = true;
                    }
                    self.depth = self.depth.saturating_sub(1);
                    out.push(byte);
                }
                b':' => {
                    out.push(byte);
                    if self.depth == 1 && self.behind && self.last_key == b"behind" {
                        out.extend_from_slice(b"true");
                        self.wrote_behind = true;
                        self.skipping = true;
                        self.skip_depth = 0;
                    }
                    self.last_key.clear();
                }
                b',' => {
                    out.push(byte);
                    if self.depth == 1 {
                        self.expect_key = true;
                    }
                }
                _ => out.push(byte),
            }
        }
    }

    /// One byte of the value passed over; true when it ends the value (a `,` or the `}` at the top
    /// level), and the byte is then written as any other.
    fn skip(&mut self, byte: u8) -> bool {
        if self.in_string {
            if self.escape {
                self.escape = false;
            } else if byte == b'\\' {
                self.escape = true;
            } else if byte == b'"' {
                self.in_string = false;
            }
            return false;
        }
        match byte {
            b'"' => self.in_string = true,
            b'{' | b'[' => self.skip_depth += 1,
            b'}' | b']' if self.skip_depth > 0 => self.skip_depth -= 1,
            b'}' | b',' if self.skip_depth == 0 => {
                self.skipping = false;
                return true;
            }
            _ => {}
        }
        false
    }
}

/// Where a document checked by `check_document` is read again to be written: the same open file, or the
/// version the store named. A document replaced by rename (as the server and `object_store` write one) is
/// always written as one whole version: the open file is the one checked. One rewritten in place by an
/// outside writer is refused when its version changed during the check (`file_version`), but a rewrite
/// between the start of the copy and its end is not seen: such a body can join two versions.
enum Checked {
    #[cfg(not(target_arch = "wasm32"))]
    File(std::fs::File, std::ops::Range<u64>),
    Version(Option<String>),
}

/// A document checked before it is written: what its first read found (`keys` of its top level, null for
/// one that is not an object), the length of its compact text without and with `behind`, and where it is
/// read again.
struct CheckedDocument {
    top: Json,
    plain_length: u64,
    behind_length: u64,
    from: Checked,
}

/// A reader that counts, as it reads, the compact text of what it reads, without and with `behind`.
struct Counting<R> {
    inner: R,
    plain: Compactor,
    behind: Compactor,
    plain_length: u64,
    behind_length: u64,
    scratch: Vec<u8>,
}

impl<R: std::io::Read> std::io::Read for Counting<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(out)?;
        self.scratch.clear();
        self.plain.feed(&out[..n], &mut self.scratch);
        self.plain_length += self.scratch.len() as u64;
        self.scratch.clear();
        self.behind.feed(&out[..n], &mut self.scratch);
        self.behind_length += self.scratch.len() as u64;
        Ok(n)
    }
}

/// A file's version as `object_store`'s local store names it (its `e_tag`: the inode, the modification
/// time in microseconds and the size), from the open file's own metadata.
#[cfg(not(target_arch = "wasm32"))]
fn file_version(metadata: &std::fs::Metadata) -> String {
    #[cfg(unix)]
    let inode = std::os::unix::fs::MetadataExt::ino(metadata);
    #[cfg(not(unix))]
    let inode = 0u64;
    let mtime = metadata
        .modified()
        .ok()
        .and_then(|mtime| mtime.duration_since(std::time::SystemTime::UNIX_EPOCH).ok())
        .unwrap_or_default()
        .as_micros();
    let size = metadata.len();
    format!("\"{inode:x}-{mtime:x}-{size:x}\"")
}

/// What a document stream reads and writes at a time.
const STREAM_PIECE: usize = 256 * 1024;

/// Writes the document at `location` as it is read, compact (`Compactor`), into a channel of a few
/// pieces: a file is read a piece at a time on the blocking pool, another store's bytes as they come. A
/// failure of the store midway is sent as an error, which ends the body short.
fn stream_document(store: Arc<dyn ObjectStore>, location: Path, behind: bool, from: Checked) -> DocumentStream {
    let (sender, receiver) = tokio::sync::mpsc::channel(2);
    tokio::spawn(async move {
        let failed = |error: &dyn fmt::Display| std::io::Error::other(format!("{location}: {error}"));
        let mut compactor = Compactor::new(behind);
        let (payload, range) = match from {
            #[cfg(not(target_arch = "wasm32"))]
            Checked::File(file, range) => (
                object_store::GetResultPayload::File(file, std::path::PathBuf::new()),
                range,
            ),
            Checked::Version(e_tag) => {
                // The version that was checked, or a failure: a body never mixes two versions.
                let options = object_store::GetOptions {
                    if_match: e_tag,
                    ..Default::default()
                };
                match store.get_opts(&location, options).await {
                    Ok(got) => {
                        let range = got.range.clone();
                        (got.payload, range)
                    }
                    Err(error) => {
                        let _ = sender.send(Err(failed(&error))).await;
                        return;
                    }
                }
            }
        };
        match payload {
            #[cfg(not(target_arch = "wasm32"))]
            object_store::GetResultPayload::File(file, _) => {
                let mut held = Some((file, compactor));
                let mut at = range.start;
                while at < range.end {
                    let Some((mut file, mut compactor)) = held.take() else {
                        return;
                    };
                    let end = range.end;
                    let read = tokio::task::spawn_blocking(move || {
                        use std::io::{Read, Seek};
                        file.seek(std::io::SeekFrom::Start(at))?;
                        let mut buf = vec![0u8; STREAM_PIECE.min((end - at) as usize)];
                        let n = file.read(&mut buf)?;
                        buf.truncate(n);
                        let mut out = Vec::with_capacity(n);
                        compactor.feed(&buf, &mut out);
                        Ok::<_, std::io::Error>((file, compactor, n, out))
                    })
                    .await;
                    match read {
                        Ok(Ok((file, compactor, n, out))) if n > 0 => {
                            at += n as u64;
                            if !out.is_empty() && sender.send(Ok(Bytes::from(out))).await.is_err() {
                                return;
                            }
                            held = Some((file, compactor));
                        }
                        Ok(Ok(_)) => {
                            let _ = sender.send(Err(failed(&"it ended before its size"))).await;
                            return;
                        }
                        Ok(Err(error)) => {
                            let _ = sender.send(Err(failed(&error))).await;
                            return;
                        }
                        Err(error) => {
                            let _ = sender.send(Err(failed(&error))).await;
                            return;
                        }
                    }
                }
            }
            object_store::GetResultPayload::Stream(mut stream) => {
                while let Some(piece) = stream.next().await {
                    match piece {
                        Ok(piece) => {
                            let mut out = Vec::with_capacity(piece.len());
                            compactor.feed(&piece, &mut out);
                            if !out.is_empty() && sender.send(Ok(Bytes::from(out))).await.is_err() {
                                return;
                            }
                        }
                        Err(error) => {
                            let _ = sender.send(Err(failed(&error))).await;
                            return;
                        }
                    }
                }
            }
        }
    });
    receiver
}

impl StoreReader {
    /// The size of a run's `watchdog.json`, from one listing of the run's folder: `None` for a run the
    /// store does not hold, `Some(0)` for one with no status yet.
    pub async fn status_size(&self, run_id: &str) -> Result<Option<u64>, ReadError> {
        if !possible_run_id(run_id) {
            return Ok(None);
        }
        let listing = self.list_dir(&self.run_dir(run_id)).await?;
        if listing.objects.is_empty() && listing.common_prefixes.is_empty() {
            return Ok(None);
        }
        Ok(Some(
            listing
                .objects
                .iter()
                .find(|object| object.location.filename() == Some("watchdog.json"))
                .map_or(0, |object| object.size),
        ))
    }

    /// `GET /v1/runs/{run_id}/status`: `watchdog.json` as stored, written compact as it is read
    /// (`stream_document`), after a first read checks it is JSON (`Skip`, which reads it as the catalog
    /// does): one that is not is unreadable (`ReadError::unreadable`), one that is not there not found.
    pub async fn status_stream(&self, run_id: &str) -> Result<(DocumentStream, u64), ReadError> {
        let location = self.run_dir(run_id).join("watchdog.json");
        let checked = self
            .check_document(&location, &[])
            .await?
            .ok_or_else(|| ReadError::not_found(format!("run {run_id:?} has no watchdog.json yet")))?;
        let length = checked.plain_length;
        Ok((
            stream_document(Arc::clone(&self.store), location, false, checked.from),
            length,
        ))
    }

    /// A document's first read: checked as JSON as the catalog reads it (`Digest` of `keys`, which
    /// passes over the rest with `Skip`), the length of its compact text counted, and kept to be read
    /// again as the same version. None when there is none; an unreadable one is an error.
    async fn check_document(
        &self,
        location: &Path,
        keys: &'static [&'static str],
    ) -> Result<Option<CheckedDocument>, ReadError> {
        let got = match self.store.get(location).await {
            Err(error) if under_a_file(&error) => return Ok(None),
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(ReadError::store(format!("{location}: {error}"))),
            Ok(got) => got,
        };
        let handle = tokio::runtime::Handle::current();
        let location = location.clone();
        let e_tag = got.meta.e_tag.clone();
        let range = got.range.clone();
        blocking(move || {
            let parse = |reader: &mut dyn std::io::Read| -> Result<(Json, u64, u64), serde_json::Error> {
                let mut counting = Counting {
                    inner: reader,
                    plain: Compactor::new(false),
                    behind: Compactor::new(true),
                    plain_length: 0,
                    behind_length: 0,
                    scratch: Vec::with_capacity(DOCUMENT_BUFFER),
                };
                let top = {
                    let mut buffered = std::io::BufReader::with_capacity(DOCUMENT_BUFFER, &mut counting);
                    let mut deserializer = serde_json::Deserializer::from_reader(&mut buffered);
                    let top = serde::de::DeserializeSeed::deserialize(Digest(keys), &mut deserializer)?;
                    deserializer.end()?;
                    top
                };
                Ok((top, counting.plain_length, counting.behind_length))
            };
            let (parsed, from) = match got.payload {
                #[cfg(not(target_arch = "wasm32"))]
                object_store::GetResultPayload::File(mut file, _) => {
                    use std::io::{Read, Seek};
                    file.seek(std::io::SeekFrom::Start(range.start))
                        .map_err(|error| ReadError::store(format!("{location}: {error}")))?;
                    let parsed = {
                        let mut taken = (&mut file).take(range.end.saturating_sub(range.start));
                        parse(&mut taken)
                    };
                    file.seek(std::io::SeekFrom::Start(range.start))
                        .map_err(|error| ReadError::store(format!("{location}: {error}")))?;
                    // The copy starts from this file: it must still be the version opened.
                    let now = file
                        .metadata()
                        .map_err(|error| ReadError::store(format!("{location}: {error}")))?;
                    if e_tag.is_some() && Some(file_version(&now)) != e_tag {
                        return Err(ReadError::store(format!(
                            "{location}: it was rewritten while it was read"
                        )));
                    }
                    (parsed, Checked::File(file, range))
                }
                object_store::GetResultPayload::Stream(stream) => {
                    let mut reader = StreamRead {
                        handle,
                        stream,
                        buf: Bytes::new(),
                    };
                    (parse(&mut reader), Checked::Version(e_tag))
                }
            };
            match parsed {
                Ok((top, plain_length, behind_length)) => Ok(Some(CheckedDocument {
                    top,
                    plain_length,
                    behind_length,
                    from,
                })),
                Err(error) if error.is_io() => Err(ReadError::store(format!("{location}: {error}"))),
                Err(error) => Err(ReadError::unreadable(&location, error)),
            }
        })
        .await?
    }

    /// `GET .../report`: `incidents.json` as stored, written compact as it is read, with `behind` when
    /// its `last_step` is below its attempt's stored parts (the catalog's `stored_last_step`): a first
    /// read checks it is a JSON object and takes its `attempt` and `last_step` (the last of a key named
    /// twice, as Python reads it). None when the rank has no `incidents.json`.
    pub async fn report_stream(&self, run_id: &str, rank: i32) -> Result<Option<(DocumentStream, u64)>, ReadError> {
        let location = self.rank_dir(run_id, rank).join("incidents.json");
        let Some(checked) = self.check_document(&location, &["attempt", "last_step"]).await? else {
            return Ok(None);
        };
        let top = &checked.top;
        let Json::Obj(_) = top else {
            return Err(ReadError::unreadable(&location, "a report that is not a JSON object"));
        };
        let view = self.rank_view(run_id, rank).await?;
        let attempt = integer_of(Some(top), "attempt");
        let last_step = integer_of(Some(top), "last_step");
        let stored = view.stored_last_step(attempt);
        let behind = stored.is_some_and(|stored| last_step.is_none_or(|last| last < stored));
        let length = if behind {
            checked.behind_length
        } else {
            checked.plain_length
        };
        Ok(Some((
            stream_document(Arc::clone(&self.store), location, behind, checked.from),
            length,
        )))
    }
}
