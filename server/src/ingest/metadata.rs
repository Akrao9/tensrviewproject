//! The keys of a batch's metadata read in passes of their own, after the checked pass (`batch_metadata` and
//! `BatchMetadata`, which stay in the parent, where the SDK's tests read the refusal of a metadata version by text), so
//! that nothing in them refuses a batch: the end message's keys ([`end_keys`], read through [`Lenient`] and
//! [`EndObject`] whatever their values are) and the keep-alive ([`keepalive_of`]). It may use the parent's metadata
//! and the watchdog's words for a rank's end; it holds no state.

use arrow::record_batch::RecordBatch;
use serde::Deserialize;

use super::BatchMetadata;
use crate::watchdog::RankEnd;

/// The end message's keys of one batch's metadata (the folder route's page, section 9; senders from lane
/// FR-3 on): whether it declares the end message (`end_version`, on every batch of a stream that sends its
/// rank's end at its close), and the rank's end it carries (`rank_end`, on the empty last batch of the
/// sender's own close, [`RankEnd::from_end_message`]).
///
/// Read in passes of their own, after the metadata was read and checked as the base reads it
/// (`batch_metadata`, which knows neither key), so that no value of either refuses a batch the base takes:
/// a failure here refuses nothing. First both keys at once; when that fails (a lone surrogate escape or
/// bytes that are not UTF-8 in a string, a number past the float range, a key given twice: anything in
/// them serde_json refuses to read, which the base passes over under an unknown key), each key alone:
/// - an `end_version` that cannot be read declares the end message: the key is there and not null, and
///   only a sender of the end message writes it. So that stream's clean close with no end that can be
///   read is a dropped stream (`without_notice`), never `finished`: less than the run may be, never more.
/// - a `rank_end` that cannot be read is no end, as one that can be read and is not an end.
///
/// An `end_version` of any value but null declares it; null and an absent key do not.
pub(super) fn end_keys(app_metadata: &[u8]) -> (bool, Option<RankEnd>) {
    #[derive(Deserialize)]
    struct Both {
        #[serde(default)]
        end_version: Option<Lenient>,
        #[serde(default)]
        rank_end: Option<EndObject>,
    }
    #[derive(Deserialize)]
    struct Version {
        #[serde(default)]
        end_version: Option<Lenient>,
    }
    #[derive(Deserialize)]
    struct End {
        #[serde(default)]
        rank_end: Option<EndObject>,
    }
    let end = |object: Option<EndObject>| match object {
        Some(EndObject(Some(fields))) => RankEnd::from_end_message(&serde_json::Value::Object(fields)),
        _ => None,
    };
    if let Ok(both) = serde_json::from_slice::<Both>(app_metadata) {
        return (both.end_version.is_some(), end(both.rank_end));
    }
    let declared = serde_json::from_slice::<Version>(app_metadata).map_or(true, |keys| keys.end_version.is_some());
    let rank_end = serde_json::from_slice::<End>(app_metadata)
        .ok()
        .and_then(|keys| end(keys.rank_end));
    (declared, rank_end)
}

/// A value of a batch's end keys, read whatever it is: a scalar kept, an array or object consumed
/// without being kept (as an unknown key is, with no nesting limit), so no value refuses a batch that
/// a server older than the key takes. A `Value` would refuse one nested past serde_json's limit of 128.
enum Lenient {
    Scalar(serde_json::Value),
    Other,
}

impl Lenient {
    fn into_json(self) -> serde_json::Value {
        match self {
            Lenient::Scalar(value) => value,
            // Not a word and not a number: read as no reason, no outcome and no step.
            Lenient::Other => serde_json::Value::Array(Vec::new()),
        }
    }
}

struct LenientVisitor;

impl<'de> serde::de::Visitor<'de> for LenientVisitor {
    type Value = Lenient;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("any JSON value")
    }
    fn visit_unit<E>(self) -> Result<Lenient, E> {
        Ok(Lenient::Scalar(serde_json::Value::Null))
    }
    fn visit_none<E>(self) -> Result<Lenient, E> {
        Ok(Lenient::Scalar(serde_json::Value::Null))
    }
    fn visit_bool<E>(self, value: bool) -> Result<Lenient, E> {
        Ok(Lenient::Scalar(value.into()))
    }
    fn visit_i64<E>(self, value: i64) -> Result<Lenient, E> {
        Ok(Lenient::Scalar(value.into()))
    }
    fn visit_u64<E>(self, value: u64) -> Result<Lenient, E> {
        Ok(Lenient::Scalar(value.into()))
    }
    fn visit_f64<E>(self, value: f64) -> Result<Lenient, E> {
        Ok(Lenient::Scalar(value.into()))
    }
    fn visit_str<E>(self, value: &str) -> Result<Lenient, E> {
        Ok(Lenient::Scalar(value.into()))
    }
    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Lenient, A::Error> {
        while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
        Ok(Lenient::Other)
    }
    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Lenient, A::Error> {
        while map
            .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
            .is_some()
        {}
        Ok(Lenient::Other)
    }
}

impl<'de> Deserialize<'de> for Lenient {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(LenientVisitor)
    }
}

/// `rank_end` read whatever it is: an object's keys that an end has (`state`, `outcome`, `exception`,
/// `reason`, `step`), each read as [`Lenient`], and none for any other value. The other keys are consumed
/// and not kept.
struct EndObject(Option<serde_json::Map<String, serde_json::Value>>);

const END_KEYS: [&str; 5] = ["state", "outcome", "exception", "reason", "step"];

impl<'de> Deserialize<'de> for EndObject {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visit;
        impl<'de> serde::de::Visitor<'de> for Visit {
            type Value = EndObject;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("any JSON value")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<EndObject, A::Error> {
                let mut fields = serde_json::Map::new();
                while let Some(key) = map.next_key::<String>()? {
                    if END_KEYS.contains(&key.as_str()) {
                        let value = map.next_value::<Lenient>()?.into_json();
                        fields.insert(key, value);
                    } else {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(EndObject(Some(fields)))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, seq: A) -> Result<EndObject, A::Error> {
                LenientVisitor.visit_seq(seq).map(|_| EndObject(None))
            }
            fn visit_unit<E>(self) -> Result<EndObject, E> {
                Ok(EndObject(None))
            }
            fn visit_none<E>(self) -> Result<EndObject, E> {
                Ok(EndObject(None))
            }
            fn visit_bool<E>(self, _: bool) -> Result<EndObject, E> {
                Ok(EndObject(None))
            }
            fn visit_i64<E>(self, _: i64) -> Result<EndObject, E> {
                Ok(EndObject(None))
            }
            fn visit_u64<E>(self, _: u64) -> Result<EndObject, E> {
                Ok(EndObject(None))
            }
            fn visit_f64<E>(self, _: f64) -> Result<EndObject, E> {
                Ok(EndObject(None))
            }
            fn visit_str<E>(self, _: &str) -> Result<EndObject, E> {
                Ok(EndObject(None))
            }
        }
        deserializer.deserialize_any(Visit)
    }
}

/// A keep-alive metadata field read without allocating a `serde_json::Value` tree: keeps an `i64`
/// (including non-negative `u64` in `i64` range) and discards any other JSON value in place.
pub(super) struct KeepaliveValue(pub(super) Option<i64>);

impl<'de> Deserialize<'de> for KeepaliveValue {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visit;
        impl<'de> serde::de::Visitor<'de> for Visit {
            type Value = KeepaliveValue;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any JSON value")
            }
            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(KeepaliveValue(Some(v)))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(KeepaliveValue(i64::try_from(v).ok()))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(KeepaliveValue(None))
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(KeepaliveValue(None))
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(KeepaliveValue(None))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(KeepaliveValue(None))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(KeepaliveValue(None))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {}
                Ok(KeepaliveValue(None))
            }
        }
        deserializer.deserialize_any(Visit)
    }
}

/// The keep-alive of a batch: its `keepalive` when it has no rows and the value is an integer.
pub(super) fn keepalive_of(batch: &RecordBatch, metadata: &BatchMetadata) -> Option<i64> {
    if batch.num_rows() != 0 {
        return None;
    }
    metadata.keepalive.as_ref().and_then(|value| value.0)
}
