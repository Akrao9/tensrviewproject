//! JSON written in the order given: [`Json`], a value whose objects keep their members' order, written by serde_json,
//! and [`Pieces`], the body it is written into, a piece of at most `PIECE` bytes at a time.
//!
//! It uses serde and serde_json alone, and nothing of the store or the catalog.

use std::collections::HashMap;
use std::fmt;

use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::ser::{Serialize, Serializer};

// --- JSON, written in the order given ---------------------------------------------------------

/// A JSON value whose objects keep their members' order, written by serde_json (its `Serialize`).
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    /// A 32-bit float, written in its own shortest form (`0.1`, not `0.10000000149011612`).
    Float32(f32),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn obj() -> Self {
        Json::Obj(Vec::new())
    }

    /// Adds a member (to an object; a no-op on anything else) and returns the object.
    pub fn with(mut self, key: &str, value: impl Into<Json>) -> Self {
        self.push(key, value);
        self
    }

    pub fn push(&mut self, key: &str, value: impl Into<Json>) {
        if let Json::Obj(members) = self {
            // An object of the read API's own never names a key twice (a stored document is read as it is).
            debug_assert!(
                !members.iter().any(|(name, _)| name == key),
                "the key {key:?} is written twice"
            );
            members.push((key.to_string(), value.into()));
        }
    }

    /// The member `key` of an object (its first, when a stored document has it twice).
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(members) => members.iter().find(|(name, _)| name == key).map(|(_, value)| value),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Int(value) => Some(*value),
            Json::UInt(value) => i64::try_from(*value).ok(),
            Json::Float(value) if value.fract() == 0.0 && value.abs() < 9.0e15 => Some(*value as i64),
            _ => None,
        }
    }

    /// An integer only (never a float), matching `serde_json::Value::as_i64`.
    pub fn as_exact_i64(&self) -> Option<i64> {
        match self {
            Json::Int(value) => Some(*value),
            Json::UInt(value) => i64::try_from(*value).ok(),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Obj(members) => Some(members),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Int(value) => Some(*value as f64),
            Json::UInt(value) => Some(*value as f64),
            Json::Float(value) => Some(*value),
            Json::Float32(value) => Some(f64::from(*value)),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(text) => Some(text),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(items) => Some(items),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    /// The value as JSON text, written by serde_json.
    pub fn text(&self) -> String {
        serde_json::to_string(self).expect(ALWAYS_WRITTEN)
    }

    /// A stored JSON document, its objects in their stored order. None when it is not JSON.
    pub fn parse(bytes: &[u8]) -> Option<Json> {
        serde_json::from_slice(bytes).ok()
    }
}

impl Serialize for Json {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Json::Null => serializer.serialize_unit(),
            Json::Bool(value) => serializer.serialize_bool(*value),
            Json::Int(value) => serializer.serialize_i64(*value),
            Json::UInt(value) => serializer.serialize_u64(*value),
            Json::Float(value) => serialize_f64(serializer, *value),
            Json::Float32(value) => serialize_f32(serializer, *value),
            Json::Str(text) => serializer.serialize_str(text),
            Json::Arr(items) => serializer.collect_seq(items),
            Json::Obj(members) => serializer.collect_map(members.iter().map(|(key, value)| (key, value))),
        }
    }
}

/// Why writing JSON here cannot fail: serde_json fails only on a key that is not a string or on a failed
/// write, and every key here is a string and every write is to memory.
pub(super) const ALWAYS_WRITTEN: &str = "JSON written to memory with string keys";

/// A double, or a non-finite number as the SDK's string (`"nan"`, `"inf"`, `"-inf"`): serde_json writes a
/// non-finite number as null, which would read as a value never recorded.
pub(super) fn serialize_f64<S: Serializer>(serializer: S, value: f64) -> Result<S::Ok, S::Error> {
    if value.is_nan() {
        serializer.serialize_str("nan")
    } else if value.is_infinite() {
        serializer.serialize_str(if value > 0.0 { "inf" } else { "-inf" })
    } else {
        serializer.serialize_f64(value)
    }
}

/// A 32-bit float as one, which serde_json writes in its own shortest form (`0.1`, not the
/// `0.10000000149011612` of its widening to a double); a non-finite one as `serialize_f64` writes it.
pub(super) fn serialize_f32<S: Serializer>(serializer: S, value: f32) -> Result<S::Ok, S::Error> {
    if value.is_finite() {
        serializer.serialize_f32(value)
    } else {
        serialize_f64(serializer, value.into())
    }
}

/// A body written in pieces of at most `PIECE` bytes, each allocated whole when it is begun: no body,
/// however long, is one large allocation. This Mac's allocator keeps a freed large block in a cache
/// it does not give back (`malloc_zone_pressure_relief` gave back none, Nov 28, 2026), so bodies of
/// one large block left the process a body larger after each read; blocks of 1 MiB are its medium
/// blocks, reused by the next body.
#[derive(Default)]
pub struct Pieces {
    done: Vec<Vec<u8>>,
    current: Vec<u8>,
    len: usize,
}

/// A piece of a body.
pub const PIECE: usize = 1024 * 1024;

impl Pieces {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Adds bytes, cut across pieces where a piece fills.
    pub fn push(&mut self, mut bytes: &[u8]) {
        self.len += bytes.len();
        while !bytes.is_empty() {
            if self.current.capacity() == 0 {
                self.current.reserve_exact(PIECE);
            }
            let room = PIECE.saturating_sub(self.current.len());
            if bytes.len() <= room {
                self.current.extend_from_slice(bytes);
                return;
            }
            self.current.extend_from_slice(&bytes[..room]);
            bytes = &bytes[room..];
            self.done.push(std::mem::take(&mut self.current));
        }
    }

    /// The pieces, in order.
    pub fn into_pieces(mut self) -> Vec<Vec<u8>> {
        if !self.current.is_empty() {
            self.done.push(std::mem::take(&mut self.current));
        }
        self.done
    }
}

impl From<String> for Pieces {
    fn from(text: String) -> Self {
        Self {
            len: text.len(),
            done: Vec::new(),
            current: text.into_bytes(),
        }
    }
}

/// Where serde_json writes a body.
impl std::io::Write for Pieces {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.push(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl From<bool> for Json {
    fn from(value: bool) -> Self {
        Json::Bool(value)
    }
}

impl From<i64> for Json {
    fn from(value: i64) -> Self {
        Json::Int(value)
    }
}

impl From<i32> for Json {
    fn from(value: i32) -> Self {
        Json::Int(value.into())
    }
}

impl From<u32> for Json {
    fn from(value: u32) -> Self {
        Json::Int(value.into())
    }
}

impl From<usize> for Json {
    fn from(value: usize) -> Self {
        Json::UInt(value as u64)
    }
}

impl From<u64> for Json {
    fn from(value: u64) -> Self {
        Json::UInt(value)
    }
}

impl From<f64> for Json {
    fn from(value: f64) -> Self {
        Json::Float(value)
    }
}

impl From<&str> for Json {
    fn from(value: &str) -> Self {
        Json::Str(value.to_string())
    }
}

impl From<String> for Json {
    fn from(value: String) -> Self {
        Json::Str(value)
    }
}

impl From<Vec<Json>> for Json {
    fn from(value: Vec<Json>) -> Self {
        Json::Arr(value)
    }
}

impl<T: Into<Json>> From<Option<T>> for Json {
    fn from(value: Option<T>) -> Self {
        value.map_or(Json::Null, Into::into)
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct JsonVisitor;
        impl<'de> Visitor<'de> for JsonVisitor {
            type Value = Json;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("any JSON value")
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
            fn visit_string<E>(self, value: String) -> Result<Json, E> {
                Ok(Json::Str(value))
            }
            fn visit_unit<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_none<E>(self) -> Result<Json, E> {
                Ok(Json::Null)
            }
            fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Json, D::Error> {
                Json::deserialize(deserializer)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element::<Json>()? {
                    items.push(item);
                }
                Ok(Json::Arr(items))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
                // A key named twice keeps its first place and its last value, as Python's `json` reads
                // it into a `dict` (the SDK's readers are the reference), and as serde_json's own map
                // keeps the last value: one document reads the same on the store path and in the catalog.
                // A small object is searched in place; past 16 keys an index of their places is kept.
                let mut members: Vec<(String, Json)> = Vec::new();
                let mut places: Option<HashMap<String, usize>> = None;
                while let Some((key, value)) = map.next_entry::<String, Json>()? {
                    let at = match &places {
                        Some(places) => places.get(&key).copied(),
                        None => members.iter().position(|(name, _)| *name == key),
                    };
                    match at {
                        Some(at) => members[at].1 = value,
                        None => {
                            if let Some(places) = places.as_mut() {
                                places.insert(key.clone(), members.len());
                            }
                            members.push((key, value));
                            if places.is_none() && members.len() >= 16 {
                                places = Some(
                                    members
                                        .iter()
                                        .enumerate()
                                        .map(|(at, (name, _))| (name.clone(), at))
                                        .collect(),
                                );
                            }
                        }
                    }
                }
                Ok(Json::Obj(members))
            }
        }
        deserializer.deserialize_any(JsonVisitor)
    }
}
