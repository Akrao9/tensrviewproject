//! The reader's offsets (section 1.4, Q4 a): one object a records file, `folder/<records file name>.json` at
//! the store's root, outside `runs/` so no reader of runs lists it.
//!
//! It holds the byte offset, the file's identity at that offset as the sender binds its own offset file
//! (`flight.file_identity`: the SHA-256 of the file's first `min(offset, 64 KiB)` bytes and of the 4 KiB
//! before the offset, `HEAD_BYTES` and `TAIL_BYTES`), and the lines skipped and left out before it
//! (section 2.2, Q13 a). It is written only after the server has acknowledged every row of those bytes, which
//! ingest does only once they are stored (F4); a restart reads it, and a file whose bytes at the offset no
//! longer match (deleted and written again, rewritten in place, shorter than the offset) is read again from
//! byte 0, the step watermark dropping what is already stored. The file's inode is not part of it, as in the
//! sender: a copy of the same bytes resumes.
//!
//! `storage.rs` has no call that reads or writes an object of another name, so the offsets go through an
//! `object_store` handle of their own ([`OffsetStore`]), on the same store: `main.rs` hands it over at the seam
//! (for a local store, [`OffsetStore::local`] makes one on the folder).

use std::future::Future;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path as FsPath;
use std::sync::Arc;

use bytes::Bytes;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
use serde::{Deserialize, Serialize};

use aws_lc_rs::digest::{Context, SHA256};

use crate::proof::{hex, sha256};

/// The offset object's version.
pub const OFFSET_VERSION: u64 = 1;
/// The folder of the offset objects at the store's root.
pub const OFFSETS_FOLDER: &str = "folder";
/// The bytes at the file's start the identity covers (`flight.HEAD_BYTES`).
pub const HEAD_BYTES: u64 = 64 * 1024;
/// The bytes before the offset the identity covers (`flight.TAIL_BYTES`).
pub const TAIL_BYTES: u64 = 4 * 1024;

/// A file's identity at an offset: the hex SHA-256 of its first bytes and of the bytes before the offset.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Identity {
    pub head: String,
    pub tail: String,
}

/// The offset object of one records file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Saved {
    pub version: u64,
    /// The records file's name (the object's own name holds it too).
    pub records_file: String,
    /// Every row of the bytes before this offset is stored.
    pub offset: u64,
    pub head: String,
    pub tail: String,
    pub lines_skipped: u64,
    pub lines_left_out: u64,
}

impl Saved {
    pub fn identity(&self) -> Identity {
        Identity {
            head: self.head.clone(),
            tail: self.tail.clone(),
        }
    }
}

/// The identity of the bytes fed so far, kept as they are read: the SHA-256 state of the first [`HEAD_BYTES`]
/// (the hash itself, not the bytes: at most 64 KiB are fed to it, and it is about 100 bytes) and the last
/// [`TAIL_BYTES`] bytes, which the next offset's tail is made from. 4 KiB and a hash state a rank.
#[derive(Clone)]
pub struct Fingerprint {
    head: Context,
    head_fed: u64,
    tail: Vec<u8>,
    length: u64,
}

impl Default for Fingerprint {
    fn default() -> Self {
        Self {
            head: Context::new(&SHA256),
            head_fed: 0,
            tail: Vec::new(),
            length: 0,
        }
    }
}

impl std::fmt::Debug for Fingerprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fingerprint")
            .field("head_fed", &self.head_fed)
            .field("tail", &self.tail.len())
            .field("length", &self.length)
            .finish_non_exhaustive()
    }
}

impl Fingerprint {
    pub fn feed(&mut self, data: &[u8]) {
        let room = HEAD_BYTES.saturating_sub(self.head_fed) as usize;
        let head = &data[..room.min(data.len())];
        self.head.update(head);
        self.head_fed += head.len() as u64;
        let keep = TAIL_BYTES as usize;
        if data.len() >= keep {
            self.tail.clear();
            self.tail.extend_from_slice(&data[data.len() - keep..]);
        } else {
            self.tail.extend_from_slice(data);
            let over = self.tail.len().saturating_sub(keep);
            self.tail.drain(..over);
        }
        self.length += data.len() as u64;
    }

    pub fn identity(&self) -> Identity {
        Identity {
            head: hex(self
                .head
                .clone()
                .finish()
                .as_ref()
                .try_into()
                .expect("a SHA-256 is 32 bytes")),
            tail: hex(&sha256(&self.tail)),
        }
    }
}

/// The fingerprint at `offset` of the open `file` (`flight._windows`): its first `min(offset, HEAD_BYTES)` bytes
/// and the `TAIL_BYTES` before `offset`, read through the handle; none when the file is shorter. Reads at most
/// 68 KiB.
pub fn fingerprint_of(file: &mut std::fs::File, offset: u64) -> std::io::Result<Option<Fingerprint>> {
    file.seek(SeekFrom::Start(0))?;
    let mut head = vec![0u8; offset.min(HEAD_BYTES) as usize];
    if read_full(file, &mut head)? < head.len() {
        return Ok(None);
    }
    let start = offset.saturating_sub(TAIL_BYTES);
    file.seek(SeekFrom::Start(start))?;
    let mut tail = vec![0u8; (offset - start) as usize];
    if read_full(file, &mut tail)? < tail.len() {
        return Ok(None);
    }
    let mut hash = Context::new(&SHA256);
    hash.update(&head);
    Ok(Some(Fingerprint {
        head: hash,
        head_fed: head.len() as u64,
        tail,
        length: offset,
    }))
}

/// [`fingerprint_of`] on the file at `path`.
pub fn read_fingerprint(path: &FsPath, offset: u64) -> std::io::Result<Option<Fingerprint>> {
    fingerprint_of(&mut std::fs::File::open(path)?, offset)
}

/// Reads until `buffer` is full or the file ends; how many bytes were read.
pub fn read_full(file: &mut impl Read, buffer: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < buffer.len() {
        match file.read(&mut buffer[filled..]) {
            Ok(0) => break,
            Ok(read) => filled += read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(filled)
}

/// Where a records file is read from at a start, and why.
#[derive(Clone, Debug)]
pub struct Resume {
    pub offset: u64,
    pub fingerprint: Fingerprint,
    pub lines_skipped: u64,
    pub lines_left_out: u64,
    /// Why the saved offset was not taken, when there was one.
    pub not_taken: Option<String>,
}

impl Resume {
    pub fn start() -> Self {
        Self {
            offset: 0,
            fingerprint: Fingerprint::default(),
            lines_skipped: 0,
            lines_left_out: 0,
            not_taken: None,
        }
    }
}

/// Where to read an open file from, read through its handle, given its saved offset object: the saved offset
/// when the file's bytes there still have the saved identity, else byte 0.
pub fn resume_on(file: &mut std::fs::File, saved: Option<&Saved>) -> Resume {
    let Some(saved) = saved else {
        return Resume::start();
    };
    let not_taken = |why: String| Resume {
        not_taken: Some(why),
        ..Resume::start()
    };
    if saved.version != OFFSET_VERSION {
        return not_taken(format!(
            "its saved offset is of version {}, not {OFFSET_VERSION}",
            saved.version
        ));
    }
    match fingerprint_of(file, saved.offset) {
        Ok(Some(fingerprint)) if fingerprint.identity() == saved.identity() => Resume {
            offset: saved.offset,
            fingerprint,
            lines_skipped: saved.lines_skipped,
            lines_left_out: saved.lines_left_out,
            not_taken: None,
        },
        Ok(Some(_)) => not_taken(format!(
            "its bytes before the saved offset {} are not the ones read",
            saved.offset
        )),
        Ok(None) => not_taken(format!("the file is shorter than its saved offset {}", saved.offset)),
        Err(error) => not_taken(format!("the file cannot be read at its saved offset: {error}")),
    }
}

/// Where the reader's offsets are kept: read at a rank's start, written after each acknowledgement.
pub trait Offsets: Send + Sync + 'static {
    fn read(&self, records_file: &str) -> impl Future<Output = Result<Option<Saved>, String>> + Send;
    fn write(&self, saved: &Saved) -> impl Future<Output = Result<(), String>> + Send;
}

/// The offsets as objects of the store: `folder/<records file name>.json` under the store's root.
#[derive(Clone)]
pub struct OffsetStore {
    store: Arc<dyn ObjectStore>,
    root: Path,
}

impl OffsetStore {
    pub fn new(store: Arc<dyn ObjectStore>, root: Path) -> Self {
        Self { store, root }
    }

    /// On a local store's folder (made if missing).
    pub fn local(folder: &FsPath) -> Result<Self, String> {
        std::fs::create_dir_all(folder).map_err(|error| format!("{}: {error}", folder.display()))?;
        let store = object_store::local::LocalFileSystem::new_with_prefix(folder).map_err(|error| error.to_string())?;
        Ok(Self::new(Arc::new(store), Path::default()))
    }

    /// The object of a records file.
    pub fn location(&self, records_file: &str) -> Path {
        self.root
            .clone()
            .join(OFFSETS_FOLDER)
            .join(format!("{records_file}.json").as_str())
    }
}

impl Offsets for OffsetStore {
    async fn read(&self, records_file: &str) -> Result<Option<Saved>, String> {
        let location = self.location(records_file);
        let bytes = match self.store.get(&location).await {
            Ok(found) => found.bytes().await.map_err(|error| error.to_string())?,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(error.to_string()),
        };
        // An object that is not one of ours is no saved offset: the file is read from its start.
        Ok(serde_json::from_slice::<Saved>(&bytes)
            .ok()
            .filter(|saved| saved.records_file == records_file))
    }

    async fn write(&self, saved: &Saved) -> Result<(), String> {
        let location = self.location(&saved.records_file);
        let text = serde_json::to_vec(saved).map_err(|error| error.to_string())?;
        self.store
            .put(&location, PutPayload::from(Bytes::from(text)))
            .await
            .map(|_| ())
            .map_err(|error| error.to_string())
    }
}
