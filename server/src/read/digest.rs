//! Stored documents read as streams: a run's `watchdog.json` and `run.json` and a rank's `incidents.json` read on the
//! blocking pool through [`StreamRead`], never whole in memory, and kept to the top-level keys a summary reads
//! ([`Digest`], [`Skip`], [`FirstOfEachKind`]); the methods of `StoreReader` that read them so.
//!
//! It uses serde's streaming deserializer, `Json` of its sibling `json`, the parent's `StoreReader` and `ReadError`,
//! and `object_store`'s gets.

use std::collections::BTreeSet;
use std::fmt;

use bytes::Bytes;
use futures::StreamExt;
use object_store::path::Path;
use object_store::ObjectStoreExt;
use serde::de::{Deserialize, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};

use super::json::Json;
use super::{blocking, under_a_file, ReadError, StoreReader, PARTS_AT_ONCE};

// --- documents read as streams --------------------------------------------------------------------

/// The buffer a document is read through.
pub(super) const DOCUMENT_BUFFER: usize = 64 * 1024;

/// Documents of one read digested at once.
pub const DIGESTS_AT_ONCE: usize = PARTS_AT_ONCE;

/// What the digests of one read hold at once: each its stream's buffer, and what it keeps (a status's
/// ranks, a report's first incident of each kind), taken as 256 KiB each.
pub const DIGESTS_AT_ONCE_BYTES: usize = DIGESTS_AT_ONCE * (DOCUMENT_BUFFER + 256 * 1024);

/// The keys of `watchdog.json` a summary reads (`run_summary`, `rank_summary`, `status_ranks`).
const STATUS_KEYS: &[&str] = &["written_at_ms", "summary", "ranks", "world_size"];

/// The keys of `run.json` a listing reads.
const MANIFEST_KEYS: &[&str] = &["project", "name"];

/// The keys of `incidents.json` a summary reads (`report_summary`, `incident_rows`, `run_summary`);
/// of `incidents` only the first entry of each kind is kept, which is all `incident_rows` takes.
const REPORT_KEYS: &[&str] = &["attempt", "last_step", "steps", "rebuilds", "kind_checks", "incidents"];

/// Runs `work` on the blocking pool and writes the JSON it gives as text there: a body is never written
/// on a worker of the read API's runtime.
pub async fn text_off_the_workers(work: impl FnOnce() -> Json + Send + 'static) -> Result<String, ReadError> {
    blocking(move || work().text()).await
}

/// An object store's byte stream read as `std::io::Read` on a blocking thread, each piece waited for
/// with `block_on` (this thread is the blocking pool's, never a worker).
pub(super) struct StreamRead {
    pub(super) handle: tokio::runtime::Handle,
    pub(super) stream: futures::stream::BoxStream<'static, object_store::Result<Bytes>>,
    pub(super) buf: Bytes,
}

impl std::io::Read for StreamRead {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.buf.is_empty() {
            match self.handle.block_on(self.stream.next()) {
                None => return Ok(0),
                Some(Ok(piece)) => self.buf = piece,
                Some(Err(error)) => return Err(std::io::Error::other(error)),
            }
        }
        let n = out.len().min(self.buf.len());
        out[..n].copy_from_slice(&self.buf[..n]);
        bytes::Buf::advance(&mut self.buf, n);
        Ok(n)
    }
}

/// A document's digest: an object kept to the top-level keys given (a key named twice: its last value at
/// its first place, as `Json` reads it), the rest passed over unparsed; a document that is not an object
/// digests to null.
pub(super) struct Digest(pub(super) &'static [&'static str]);

impl<'de> DeserializeSeed<'de> for Digest {
    type Value = Json;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Json, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Digest {
    type Value = Json;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a JSON document")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
        let mut members: Vec<(String, Json)> = Vec::new();
        while let Some(key) = map.next_key::<String>()? {
            if !self.0.contains(&key.as_str()) {
                map.next_value_seed(Skip)?;
                continue;
            }
            let value = if key == "incidents" {
                map.next_value_seed(FirstOfEachKind)?
            } else {
                map.next_value::<Json>()?
            };
            match members.iter_mut().find(|(name, _)| *name == key) {
                Some(member) => member.1 = value,
                None => members.push((key, value)),
            }
        }
        Ok(Json::Obj(members))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
        while seq.next_element_seed(Skip)?.is_some() {}
        Ok(Json::Null)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_i64<E>(self, _: i64) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_u64<E>(self, _: u64) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_f64<E>(self, _: f64) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_str<E>(self, _: &str) -> Result<Json, E> {
        Ok(Json::Null)
    }
    fn visit_unit<E>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }
}

/// A value read and dropped, checked as `Json` reads it (a string's UTF-8, a number's range), holding
/// nothing: a digest takes for unreadable exactly what a whole read does, as the catalog reads it.
struct Skip;

impl<'de> DeserializeSeed<'de> for Skip {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Skip {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any JSON value")
    }
    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }
    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }
    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }
    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }
    fn visit_str<E>(self, _: &str) -> Result<(), E> {
        Ok(())
    }
    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }
    fn visit_none<E>(self) -> Result<(), E> {
        Ok(())
    }
    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        while seq.next_element_seed(Skip)?.is_some() {}
        Ok(())
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while map.next_key::<String>()?.is_some() {
            map.next_value_seed(Skip)?;
        }
        Ok(())
    }
}

/// A report's `incidents` kept to the first entry of each kind (an entry whose `kind` is a string), in
/// order; anything that is not an array is kept as it is.
struct FirstOfEachKind;

impl<'de> DeserializeSeed<'de> for FirstOfEachKind {
    type Value = Json;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Json, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for FirstOfEachKind {
    type Value = Json;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
        let mut seen = BTreeSet::new();
        let mut kept = Vec::new();
        while let Some(entry) = seq.next_element::<Json>()? {
            if let Some(kind) = entry.get("kind").and_then(Json::as_str) {
                if seen.insert(kind.to_string()) {
                    kept.push(entry);
                }
            }
        }
        Ok(Json::Arr(kept))
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Json, A::Error> {
        Json::deserialize(serde::de::value::MapAccessDeserializer::new(map))
    }
    fn visit_bool<E>(self, value: bool) -> Result<Json, E> {
        Ok(Json::Bool(value))
    }
    fn visit_i64<E>(self, value: i64) -> Result<Json, E> {
        Ok(Json::Int(value))
    }
    fn visit_u64<E>(self, value: u64) -> Result<Json, E> {
        Ok(i64::try_from(value).map_or(Json::UInt(value), Json::Int))
    }
    fn visit_f64<E>(self, value: f64) -> Result<Json, E> {
        Ok(Json::Float(value))
    }
    fn visit_str<E>(self, value: &str) -> Result<Json, E> {
        Ok(Json::Str(value.to_string()))
    }
    fn visit_unit<E>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }
}

impl StoreReader {
    /// A stored document read as a stream on the blocking pool by `parse`, never whole in memory: none
    /// when there is none; `Some(Err)` when it cannot be read as `parse` reads it (not JSON); a failure
    /// of the store to give its bytes is the store's error.
    async fn read_document<T: Send + 'static>(
        &self,
        location: &Path,
        parse: impl FnOnce(&mut dyn std::io::Read) -> Result<T, serde_json::Error> + Send + 'static,
    ) -> Result<Option<Result<T, ReadError>>, ReadError> {
        let got = match self.store.get(location).await {
            Err(error) if under_a_file(&error) => return Ok(None),
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(ReadError::store(format!("{location}: {error}"))),
            Ok(got) => got,
        };
        let handle = tokio::runtime::Handle::current();
        let location = location.clone();
        blocking(move || {
            let range = got.range.clone();
            let parsed = match got.payload {
                #[cfg(not(target_arch = "wasm32"))]
                object_store::GetResultPayload::File(mut file, _) => {
                    use std::io::{Read, Seek};
                    file.seek(std::io::SeekFrom::Start(range.start))
                        .map_err(|error| ReadError::store(format!("{location}: {error}")))?;
                    let mut reader = std::io::BufReader::with_capacity(
                        DOCUMENT_BUFFER,
                        file.take(range.end.saturating_sub(range.start)),
                    );
                    parse(&mut reader)
                }
                object_store::GetResultPayload::Stream(stream) => {
                    let mut reader = std::io::BufReader::with_capacity(
                        DOCUMENT_BUFFER,
                        StreamRead {
                            handle,
                            stream,
                            buf: Bytes::new(),
                        },
                    );
                    parse(&mut reader)
                }
            };
            match parsed {
                Ok(value) => Ok(Some(Ok(value))),
                Err(error) if error.is_io() => Err(ReadError::store(format!("{location}: {error}"))),
                Err(error) => Ok(Some(Err(ReadError::unreadable(&location, error)))),
            }
        })
        .await?
    }

    /// A document read for a summary, kept to the top-level keys `keys` (`"incidents"` the first entry
    /// of each kind): none when there is none or it is not JSON, which a summary reads as absent, as the
    /// catalog does.
    async fn digest(&self, location: &Path, keys: &'static [&'static str]) -> Result<Option<Json>, ReadError> {
        Ok(self
            .read_document(location, move |reader| {
                let mut deserializer = serde_json::Deserializer::from_reader(reader);
                let value = serde::de::DeserializeSeed::deserialize(Digest(keys), &mut deserializer)?;
                deserializer.end()?;
                Ok(value)
            })
            .await?
            .and_then(Result::ok))
    }

    /// A document read whole into a tree (a run's `run.json`, which a run's detail gives as it is).
    async fn document(&self, location: &Path) -> Result<Option<Json>, ReadError> {
        Ok(self
            .read_document(location, |reader| serde_json::from_reader(reader))
            .await?
            .and_then(Result::ok))
    }

    /// A run's `watchdog.json`, to the keys a summary reads.
    pub async fn status(&self, run_id: &str) -> Result<Option<Json>, ReadError> {
        self.digest(&self.run_dir(run_id).join("watchdog.json"), STATUS_KEYS)
            .await
    }

    /// A run's `run.json`, whole (a run's detail gives it).
    pub async fn manifest(&self, run_id: &str) -> Result<Option<Json>, ReadError> {
        self.document(&self.run_dir(run_id).join("run.json")).await
    }

    /// A run's `run.json`, to the keys a listing reads.
    pub(super) async fn manifest_digest(&self, run_id: &str) -> Result<Option<Json>, ReadError> {
        self.digest(&self.run_dir(run_id).join("run.json"), MANIFEST_KEYS).await
    }

    /// A rank's `incidents.json`, to the keys a summary reads and the first incident of each kind.
    pub async fn rank_report(&self, run_id: &str, rank: i32) -> Result<Option<Json>, ReadError> {
        self.digest(&self.rank_dir(run_id, rank).join("incidents.json"), REPORT_KEYS)
            .await
    }
}
