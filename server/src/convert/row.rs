//! A record to a row: `flight._row` and its helpers at the base, rule by rule (contract section 2.3), with
//! Arrow's own refusals (a text holding a surrogate, an integer past its column) decided here, as the
//! sender's strict path (`rows_to_send`, `strict`) finds them by asking Arrow.
//!
//! What reaches here is a record `flight.parse_lines` took: an object whose `run_id` is the file's. First
//! the sender's identity check (`identity.check` with `flight._sender_fields`), then the row. A record
//! either check refuses is left out and counted; the field named is the one the sender names.

use super::json::{write, write_value, Out, Text, Value};

/// Why a value is not held in its column, as `_row` tells them apart: a value of another type (`TypeError`,
/// `ValueError`), or one refused by its size or by Arrow, which the sender's `moved` count names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refusal {
    Type,
    Counted,
}

use Refusal::{Counted, Type};

/// The struct of a `moe_stats` entry (`flight.MOE_FIELDS`): `routed_tokens` and `dead_experts` are Int64.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MoeStat {
    pub routed_tokens: Option<i64>,
    pub entropy: Option<f64>,
    pub diversity: Option<f64>,
    pub dead_experts: Option<i64>,
    pub dead_frac: Option<f64>,
}

/// A histogram of the probe, as `probe_histograms` holds it.
#[derive(Clone, Debug)]
pub(crate) struct Histogram {
    pub lo: f64,
    pub hi: f64,
    pub counts: Vec<i64>,
    pub nonfinite: i64,
}

/// The float columns that hold one number, in this order.
pub(crate) const FLOATS: [&str; 7] = [
    "ts",
    "grad_norm",
    "clip_grad_norm",
    "weight_norm",
    "grad_scale",
    "data_wait",
    "step_time",
];
/// The maps of Float64, in this order: `scalars`, then the three held entry by entry.
pub(crate) const FLOAT_MAPS: [&str; 4] = ["scalars", "grad_norms", "weight_norms", "update_rms"];
/// The JSON text columns written with sorted keys, by the record's key.
pub(crate) const TEXTS: [(&str, &str); 3] = [
    ("data", "data_json"),
    ("checkpoint", "checkpoint_json"),
    ("system", "system_json"),
];
const LAYER_FIELDS: [&str; 4] = ["mean", "std", "abs_max", "zero_frac"];
const MOE_FIELDS: [&str; 5] = ["routed_tokens", "entropy", "diversity", "dead_experts", "dead_frac"];
const HISTOGRAM_KEYS: [&str; 4] = ["lo", "hi", "counts", "nonfinite"];
const KEY_COLUMNS: [&str; 5] = ["schema_version", "run_id", "rank", "attempt", "step"];

/// One row of protocol 5's layout (`flight.flight_schema()`), its text borrowed from the record.
#[derive(Debug, Default)]
pub(crate) struct Row<'v> {
    pub schema_version: i32,
    pub rank: i32,
    pub attempt: i64,
    pub step: i64,
    pub floats: [Option<f64>; 7],
    pub lr: Option<Vec<Option<f64>>>,
    pub weights_unchanged: Option<Vec<&'v str>>,
    pub step_skipped: Option<bool>,
    pub float_maps: [Map<'v, Option<f64>>; 4],
    pub moe_top_k: Map<'v, i32>,
    pub moe_counts: Map<'v, Vec<i64>>,
    pub replica_spread: Map<'v, Vec<Option<f64>>>,
    pub layers: Map<'v, Option<[Option<f64>; 4]>>,
    pub moe_stats: Map<'v, Option<MoeStat>>,
    pub probe_json: Option<String>,
    pub probe_maps: Map<'v, Vec<Vec<f32>>>,
    pub probe_histograms: Map<'v, Histogram>,
    pub texts: [Option<String>; 3],
    pub seq: Option<i64>,
    pub record_version: Option<i32>,
    pub extra_json: Option<String>,
}

/// A map column's value: its entries in the record's order, or null.
pub(crate) type Map<'v, T> = Option<Vec<(&'v str, T)>>;

/// What the sender makes of a record: the field that leaves it out, or its row and the keys its `moved`
/// count names, in the record's order.
pub(crate) enum Made<'v> {
    LeftOut(&'static str),
    Row(Box<Row<'v>>, Vec<&'static str>),
}

/// `record.get(key)` on the record's entries.
fn get<'v, 'a>(entries: &'v [(Text<'a>, Value<'a>)], key: &str) -> Option<&'v Value<'a>> {
    entries.iter().find(|(name, _)| name.is(key)).map(|(_, value)| value)
}

/// An integer of 0 or more that `bound` holds: what `identity.check` takes for `rank`, `attempt`, `step` and
/// `seq`. A Boolean, a float (also a whole one), text and null are not integers.
fn whole(value: &Value<'_>, bound: i64) -> Option<i64> {
    match value {
        Value::Int(number) if (0..=bound).contains(number) => Some(*number),
        _ => None,
    }
}

/// `identity.check(record, None, flight._sender_fields(record))`: `rank`, `attempt` and `step`, and on a
/// record of version 2 `schema_version` (with `"record": "scalars"`) and `seq`. The scalar-only record's
/// `seq` when it is one, or the first field refused, in `identity.FIELDS`' order.
fn check<'a>(entries: &[(Text<'a>, Value<'a>)]) -> Result<Option<i64>, &'static str> {
    let scalar = matches!(get(entries, "schema_version"), Some(Value::Int(2)));
    if scalar && !get(entries, "record").is_some_and(|value| value.is_str("scalars")) {
        return Err("schema_version");
    }
    if let Some(rank) = get(entries, "rank") {
        whole(rank, i64::from(i32::MAX)).ok_or("rank")?;
    }
    if let Some(attempt) = get(entries, "attempt") {
        whole(attempt, i64::MAX).ok_or("attempt")?;
    }
    get(entries, "step")
        .and_then(|step| whole(step, i64::MAX))
        .ok_or("step")?;
    if scalar {
        let seq = get(entries, "seq").and_then(|seq| whole(seq, i64::MAX)).ok_or("seq")?;
        return Ok(Some(seq));
    }
    Ok(None)
}

/// `flight._float`: null is `None`; a Boolean is refused; an integer is the nearest float, and one too
/// large for any float is refused by its size (`OverflowError`); every NaN is one NaN; the sink's `"nan"`,
/// `"inf"` and `"-inf"` are those floats; any other value is refused.
fn float(value: &Value<'_>) -> Result<Option<f64>, Refusal> {
    match value {
        Value::Null => Ok(None),
        Value::Int(number) => Ok(Some(*number as f64)),
        Value::BigInt(digits) => match digits.parse::<f64>() {
            Ok(number) if number.is_finite() => Ok(Some(number)),
            _ => Err(Counted),
        },
        Value::Float(number) => Ok(Some(if number.is_nan() { f64::NAN } else { *number })),
        Value::Str(text) => match text.bytes() {
            b"nan" => Ok(Some(f64::NAN)),
            b"inf" => Ok(Some(f64::INFINITY)),
            b"-inf" => Ok(Some(f64::NEG_INFINITY)),
            _ => Err(Type),
        },
        _ => Err(Type),
    }
}

/// `flight._past_float`: an integer that a float holds only rounded (`float(value) != value`, compared
/// exactly). An integer too large for any float is not.
fn past_float(value: &Value<'_>) -> bool {
    match value {
        Value::Int(number) => (*number as f64) as i128 != i128::from(*number),
        Value::BigInt(digits) => match digits.parse::<f64>() {
            // A float this large is a whole number, and `{:.0}` writes it exactly.
            Ok(number) if number.is_finite() => format!("{number:.0}") != digits.as_ref(),
            _ => false,
        },
        _ => false,
    }
}

/// An integer of any size, as `flight._int` takes it: `Some(value)` for one an `i64` holds, `None` for a
/// larger one, and a refusal for anything that is not an integer.
fn integer(value: &Value<'_>) -> Result<Option<i64>, Refusal> {
    match value {
        Value::Int(number) => Ok(Some(*number)),
        Value::BigInt(_) => Ok(None),
        _ => Err(Type),
    }
}

/// `_list(item)`: every item converted, the first refusal returned.
fn list<'v, 'a, T>(
    value: &'v Value<'a>,
    item: impl Fn(&'v Value<'a>) -> Result<T, Refusal>,
) -> Result<Vec<T>, Refusal> {
    match value {
        Value::Array(items) => items.iter().map(item).collect(),
        _ => Err(Type),
    }
}

/// A list of Int64 (`moe`'s counts): `_list(_int)`, then Arrow's check that each fits.
fn int64s(value: &Value<'_>) -> Result<Vec<i64>, Refusal> {
    let numbers = list(value, integer)?;
    numbers.into_iter().map(|number| number.ok_or(Counted)).collect()
}

/// `flight._float32_exact`: a value exactly a float32, or one of the sink's non-finite texts.
fn float32_exact(value: &Value<'_>) -> bool {
    let number = match value {
        Value::Str(text) => return matches!(text.bytes(), b"nan" | b"inf" | b"-inf"),
        Value::Int(_) | Value::BigInt(_) if past_float(value) => return false,
        Value::Int(_) | Value::BigInt(_) | Value::Float(_) => match float(value) {
            Ok(Some(number)) => number,
            _ => return false,
        },
        _ => return false,
    };
    if !number.is_finite() {
        return true;
    }
    let narrow = number as f32;
    // `struct.pack("f")` refuses a finite value that rounds past float32's range.
    !narrow.is_infinite() && f64::from(narrow) == number
}

/// `_number`: `_float` takes it and it is not null.
fn number(value: &Value<'_>) -> Option<f64> {
    float(value).ok().flatten()
}

/// The record's row, or the field that leaves it out: `rows_to_send`'s identity check, then `_row`, whose
/// `schema_version` must be an integer Int32 holds (else the sender's `strict` path leaves the line out).
pub(crate) fn make<'v, 'a>(entries: &'v [(Text<'a>, Value<'a>)]) -> Made<'v> {
    let seq = match check(entries) {
        Ok(seq) => seq,
        Err(field) => return Made::LeftOut(field),
    };
    let version = match get(entries, "schema_version") {
        None => None,
        Some(Value::Int(number)) => match i32::try_from(*number) {
            Ok(number) => Some(number),
            Err(_) => return Made::LeftOut("schema_version"),
        },
        Some(_) => return Made::LeftOut("schema_version"),
    };
    let scalar = seq.is_some();
    let mut row = Box::new(Row {
        // Row version 2 for a record version this package reads (0, 1 or 2), the record's own otherwise.
        schema_version: match version {
            None | Some(0..=2) => 2,
            Some(other) => other,
        },
        record_version: version,
        rank: get(entries, "rank")
            .and_then(|rank| whole(rank, i64::from(i32::MAX)))
            .unwrap_or(0) as i32,
        attempt: get(entries, "attempt")
            .and_then(|attempt| whole(attempt, i64::MAX))
            .unwrap_or(0),
        step: get(entries, "step").and_then(|step| whole(step, i64::MAX)).unwrap_or(0),
        seq,
        ..Row::default()
    });
    let mut extra: Vec<(&'v Text<'a>, Out<'v, 'a>)> = Vec::new();
    let mut moved: Vec<&'static str> = Vec::new();
    for (key, value) in entries {
        let name = key.bytes();
        if KEY_COLUMNS.iter().any(|column| column.as_bytes() == name)
            || (scalar && (name == b"record" || name == b"seq"))
        {
            continue;
        }
        let Some(column) = Column::of(name) else {
            extra.push((key, Out::Value(value)));
            continue;
        };
        // Capture always writes ts and grad_norm, as null when it has none: a null column. Any other null
        // travels in extra_json, and on a scalar-only record so do those two.
        let always = !scalar && matches!(column, Column::Float(0 | 1));
        if matches!(value, Value::Null) && !always {
            extra.push((key, Out::Value(value)));
            continue;
        }
        let counted = column.fill(&mut row, key, value, &mut extra);
        if counted {
            moved.push(column.key());
        }
    }
    if !extra.is_empty() {
        let mut text = String::new();
        write(&mut text, &Out::Object(extra), true);
        row.extra_json = Some(text);
    }
    Made::Row(row, moved)
}

/// The record's keys that have a column (`flight._FIELDS`), each with how it is held.
#[derive(Clone, Copy)]
enum Column {
    Float(usize),
    Lr,
    WeightsUnchanged,
    StepSkipped,
    FloatMap(usize),
    TopK,
    Moe,
    ReplicaSpread,
    Layers,
    MoeStats,
    Probe,
    Text(usize),
}

impl Column {
    fn of(name: &[u8]) -> Option<Self> {
        if let Some(i) = FLOATS.iter().position(|key| key.as_bytes() == name) {
            return Some(Column::Float(i));
        }
        if let Some(i) = FLOAT_MAPS.iter().position(|key| key.as_bytes() == name) {
            return Some(Column::FloatMap(i));
        }
        if let Some(i) = TEXTS.iter().position(|(key, _)| key.as_bytes() == name) {
            return Some(Column::Text(i));
        }
        Some(match name {
            b"lr" => Column::Lr,
            b"weights_unchanged" => Column::WeightsUnchanged,
            b"step_skipped" => Column::StepSkipped,
            b"moe_top_k" => Column::TopK,
            b"moe" => Column::Moe,
            b"replica_spread" => Column::ReplicaSpread,
            b"layers" => Column::Layers,
            b"moe_stats" => Column::MoeStats,
            b"probe" => Column::Probe,
            _ => return None,
        })
    }

    /// The record's key, as the sender's `moved` count names it.
    fn key(self) -> &'static str {
        match self {
            Column::Float(i) => FLOATS[i],
            Column::FloatMap(i) => FLOAT_MAPS[i],
            Column::Text(i) => TEXTS[i].0,
            Column::Lr => "lr",
            Column::WeightsUnchanged => "weights_unchanged",
            Column::StepSkipped => "step_skipped",
            Column::TopK => "moe_top_k",
            Column::Moe => "moe",
            Column::ReplicaSpread => "replica_spread",
            Column::Layers => "layers",
            Column::MoeStats => "moe_stats",
            Column::Probe => "probe",
        }
    }

    /// Puts `value` in its column, or what the column cannot hold in `extra`; whether the key is counted
    /// in `moved`.
    fn fill<'v, 'a>(
        self,
        row: &mut Row<'v>,
        key: &'v Text<'a>,
        value: &'v Value<'a>,
        extra: &mut Vec<(&'v Text<'a>, Out<'v, 'a>)>,
    ) -> bool {
        let whole = |extra: &mut Vec<(&'v Text<'a>, Out<'v, 'a>)>, refusal: Refusal| {
            extra.push((key, Out::Value(value)));
            refusal == Counted
        };
        match self {
            Column::Float(i) => match float(value) {
                Ok(number) => row.floats[i] = number,
                Err(refusal) => return whole(extra, refusal),
            },
            Column::Lr => match list(value, float) {
                Ok(numbers) => row.lr = Some(numbers),
                Err(refusal) => return whole(extra, refusal),
            },
            Column::WeightsUnchanged => {
                let texts = list(value, |item| match item {
                    Value::Str(text) => Ok(text),
                    _ => Err(Type),
                });
                match texts {
                    // Arrow refuses the list when one text holds a surrogate.
                    Ok(texts) => match texts.iter().map(|text| text.as_str()).collect::<Option<Vec<&str>>>() {
                        Some(texts) => row.weights_unchanged = Some(texts),
                        None => return whole(extra, Counted),
                    },
                    Err(refusal) => return whole(extra, refusal),
                }
            }
            Column::StepSkipped => match value {
                Value::Bool(flag) => row.step_skipped = Some(*flag),
                _ => return whole(extra, Type),
            },
            Column::FloatMap(0) => match value {
                Value::Object(entries) => return scalars(row, key, value, entries, extra),
                _ => return whole(extra, Type),
            },
            Column::FloatMap(i) => {
                let (held, counted) = split(key, value, extra, i == 1, float);
                if held.is_some() {
                    row.float_maps[i] = held;
                }
                return counted;
            }
            Column::TopK => {
                let (held, counted) = split(key, value, extra, false, |entry| match integer(entry)? {
                    Some(number) => i32::try_from(number).map_err(|_| Counted),
                    None => Err(Counted),
                });
                row.moe_top_k = held;
                return counted;
            }
            Column::Moe => {
                let (held, counted) = split(key, value, extra, false, int64s);
                row.moe_counts = held;
                return counted;
            }
            Column::ReplicaSpread => {
                let (held, counted) = split(key, value, extra, false, |entry| list(entry, float));
                row.replica_spread = held;
                return counted;
            }
            Column::Layers => {
                let (held, counted) = structs(key, value, extra, &LAYER_FIELDS, &[], |fields: &[FieldValue]| {
                    let mut layer = [None; 4];
                    for (slot, field) in layer.iter_mut().zip(fields) {
                        *slot = field.float();
                    }
                    layer
                });
                row.layers = held;
                return counted;
            }
            Column::MoeStats => {
                let (held, counted) = structs(key, value, extra, &MOE_FIELDS, &[0, 3], |fields: &[FieldValue]| {
                    MoeStat {
                        routed_tokens: fields[0].int(),
                        entropy: fields[1].float(),
                        diversity: fields[2].float(),
                        dead_experts: fields[3].int(),
                        dead_frac: fields[4].float(),
                    }
                });
                row.moe_stats = held;
                return counted;
            }
            Column::Probe => {
                let (text, maps, histograms) = split_probe(value);
                row.probe_json = Some(text);
                row.probe_maps = maps;
                row.probe_histograms = histograms;
            }
            Column::Text(i) => {
                let mut text = String::new();
                write_value(&mut text, value, true);
                row.texts[i] = Some(text);
            }
        }
        false
    }
}

/// `flight._split`, and the whole-map path before it: a map held whole when every entry is held, else
/// entry by entry, the entries its column cannot hold in `extra` under the map's key (wave AJ); with
/// `null_refused` (`grad_norms`) a refused entry also stays in the column as null. With no entry held, the
/// whole value travels and the column is null. Returns the column and whether an entry was refused by
/// its size or by Arrow.
fn split<'v, 'a, T>(
    key: &'v Text<'a>,
    value: &'v Value<'a>,
    extra: &mut Vec<(&'v Text<'a>, Out<'v, 'a>)>,
    null_refused: bool,
    item: impl Fn(&'v Value<'a>) -> Result<T, Refusal>,
) -> (Map<'v, T>, bool)
where
    T: NullValue,
{
    let Value::Object(entries) = value else {
        extra.push((key, Out::Value(value)));
        return (None, false);
    };
    let mut held: Vec<(&'v str, T)> = Vec::with_capacity(entries.len());
    let mut refused: Vec<(&'v Text<'a>, Out<'v, 'a>)> = Vec::new();
    let mut counted = false;
    for (name, entry) in entries {
        let converted = item(entry);
        match (name.as_str(), converted) {
            (Some(text), Ok(converted)) => {
                held.push((text, converted));
                continue;
            }
            // A name Arrow cannot hold is refused with the value, by Arrow.
            (None, Ok(_)) | (_, Err(Counted)) => counted = true,
            (_, Err(Type)) => {}
        }
        refused.push((name, Out::Value(entry)));
        if null_refused {
            if let Some(text) = name.as_str() {
                held.push((text, T::null()));
            }
        }
    }
    if refused.is_empty() {
        return (Some(held), false);
    }
    if held.is_empty() {
        extra.push((key, Out::Value(value)));
        return (None, counted);
    }
    extra.push((key, Out::Object(refused)));
    (Some(held), counted)
}

/// The null a refused entry of `grad_norms` is held as.
trait NullValue {
    fn null() -> Self;
}

impl NullValue for Option<f64> {
    fn null() -> Self {
        None
    }
}

impl NullValue for i32 {
    fn null() -> Self {
        0 // never asked: only grad_norms holds a refused entry as null
    }
}

impl<T> NullValue for Vec<T> {
    fn null() -> Self {
        Vec::new() // never asked, as above
    }
}

/// `flight._scalars` (AQ5-D7): a Boolean travels in `extra_json`; an integer a float holds only rounded is
/// held as the nearest float and travels exactly too; any other entry the column refuses travels alone,
/// the rest held; with something refused and nothing held the whole map travels and the column is null.
fn scalars<'v, 'a>(
    row: &mut Row<'v>,
    key: &'v Text<'a>,
    value: &'v Value<'a>,
    entries: &'v [(Text<'a>, Value<'a>)],
    extra: &mut Vec<(&'v Text<'a>, Out<'v, 'a>)>,
) -> bool {
    let mut held: Vec<(&'v str, Option<f64>)> = Vec::with_capacity(entries.len());
    let mut aside: Vec<(&'v Text<'a>, Out<'v, 'a>)> = Vec::new();
    let (mut refused, mut counted) = (false, false);
    for (name, entry) in entries {
        if matches!(entry, Value::Bool(_)) {
            aside.push((name, Out::Value(entry)));
            continue;
        }
        match float(entry) {
            Ok(number) => match name.as_str() {
                Some(text) => {
                    held.push((text, number));
                    if past_float(entry) {
                        aside.push((name, Out::Value(entry)));
                    }
                }
                // Arrow refuses the name: the entry travels alone, counted.
                None => {
                    aside.push((name, Out::Value(entry)));
                    refused = true;
                    counted = true;
                }
            },
            Err(refusal) => {
                aside.push((name, Out::Value(entry)));
                refused = true;
                counted |= refusal == Counted;
            }
        }
    }
    if refused && held.is_empty() {
        extra.push((key, Out::Value(value)));
        return counted;
    }
    row.float_maps[0] = Some(held);
    if !aside.is_empty() {
        extra.push((key, Out::Object(aside)));
    }
    counted
}

/// A struct field's value as `_structs` holds it.
#[derive(Clone, Copy)]
enum FieldValue {
    Absent,
    Float(f64),
    Int(i64),
}

impl FieldValue {
    fn float(self) -> Option<f64> {
        match self {
            FieldValue::Float(number) => Some(number),
            _ => None,
        }
    }
    fn int(self) -> Option<i64> {
        match self {
            FieldValue::Int(number) => Some(number),
            _ => None,
        }
    }
}

/// `flight._structs` (`WAVE_AL_CONTRACT.md` section 1.4): a map of structs in the record's order. A field
/// refused (another type, an explicit null, a size its type cannot hold, a field the struct does not name)
/// is null in the struct and travels alone under the entry's name; an entry that is not an object is a
/// null struct in its place and travels whole; a name Arrow cannot hold leaves the map and travels whole;
/// a value not an object, or one none of whose entries is held, travels whole and the column is null.
/// `ints` are the indexes of the Int64 fields.
fn structs<'v, 'a, S>(
    key: &'v Text<'a>,
    value: &'v Value<'a>,
    extra: &mut Vec<(&'v Text<'a>, Out<'v, 'a>)>,
    fields: &[&str],
    ints: &[usize],
    make: impl Fn(&[FieldValue]) -> S,
) -> (Map<'v, Option<S>>, bool) {
    let Value::Object(entries) = value else {
        extra.push((key, Out::Value(value)));
        return (None, false);
    };
    let mut held: Vec<(&'v str, Option<S>)> = Vec::with_capacity(entries.len());
    let mut refused: Vec<(&'v Text<'a>, Out<'v, 'a>)> = Vec::new();
    let mut counted = false;
    let mut slots = vec![FieldValue::Absent; fields.len()];
    for (name, entry) in entries {
        let Some(text) = name.as_str() else {
            refused.push((name, Out::Value(entry)));
            counted = true;
            continue;
        };
        let Value::Object(members) = entry else {
            held.push((text, None));
            refused.push((name, Out::Value(entry)));
            continue;
        };
        slots.iter_mut().for_each(|slot| *slot = FieldValue::Absent);
        let mut bad: Vec<(&'v Text<'a>, Out<'v, 'a>)> = Vec::new();
        for (field, member) in members {
            let place = fields.iter().position(|known| field.is(known));
            let Some(place) = place.filter(|_| !matches!(member, Value::Null)) else {
                bad.push((field, Out::Value(member)));
                continue;
            };
            let converted = if ints.contains(&place) {
                match integer(member) {
                    Ok(Some(number)) => Ok(FieldValue::Int(number)),
                    Ok(None) => Err(Counted),
                    Err(refusal) => Err(refusal),
                }
            } else {
                match float(member) {
                    Ok(Some(number)) => Ok(FieldValue::Float(number)),
                    Ok(None) => Err(Type),
                    Err(refusal) => Err(refusal),
                }
            };
            match converted {
                Ok(held_value) => slots[place] = held_value,
                Err(refusal) => {
                    counted |= refusal == Counted;
                    bad.push((field, Out::Value(member)));
                }
            }
        }
        held.push((text, Some(make(&slots))));
        if !bad.is_empty() {
            refused.push((name, Out::Object(bad)));
        }
    }
    if !entries.is_empty() && held.is_empty() {
        extra.push((key, Out::Value(value)));
        return (None, counted);
    }
    if !refused.is_empty() {
        extra.push((key, Out::Object(refused)));
    }
    (Some(held), counted)
}

/// A probe's attention maps, by the module's label.
type ProbeMaps<'v> = Vec<(&'v str, Vec<Vec<f32>>)>;
/// A probe as its three columns: `probe_json`, `probe_maps` and `probe_histograms`.
type ProbeColumns<'v> = (String, Option<ProbeMaps<'v>>, Map<'v, Histogram>);

/// `flight._split_probe` (`WAVE_AL_CONTRACT.md` section 2.4): a module's `map` of exact float32 values to
/// `probe_maps`; every histogram as written to `probe_histograms`, or none; the rest, in the probe's order,
/// as `probe_json`. A probe that is not an object is all in `probe_json`.
fn split_probe<'v>(probe: &'v Value<'_>) -> ProbeColumns<'v> {
    let mut text = String::new();
    let Value::Object(entries) = probe else {
        write_value(&mut text, probe, false);
        return (text, None, None);
    };
    let mut light: Vec<(&Text<'_>, Out<'_, '_>)> =
        entries.iter().map(|(key, value)| (key, Out::Value(value))).collect();
    let mut maps = None;
    if let Some(Value::Object(attention)) = probe.get("attention") {
        let mut pairs: ProbeMaps<'v> = Vec::new();
        let mut kept: Vec<(&Text<'_>, Out<'_, '_>)> = Vec::with_capacity(attention.len());
        for (label, entry) in attention {
            let grid = entry.get("map").and_then(|grid| match grid {
                Value::Array(rows) => Some(rows),
                _ => None,
            });
            let exact = |rows: &&Vec<Value<'_>>| {
                rows.iter()
                    .all(|row| matches!(row, Value::Array(values) if values.iter().all(float32_exact)))
            };
            match (grid.filter(exact), label.as_str()) {
                (Some(rows), Some(name)) => {
                    let grid: Vec<Vec<f32>> = rows
                        .iter()
                        .map(|row| match row {
                            Value::Array(values) => values
                                .iter()
                                .map(|value| number(value).unwrap_or(f64::NAN) as f32)
                                .collect(),
                            _ => Vec::new(),
                        })
                        .collect();
                    pairs.push((name, grid));
                    let Value::Object(members) = entry else {
                        unreachable!("a map is read from an object")
                    };
                    let rest = members
                        .iter()
                        .filter(|(member, _)| !member.is("map"))
                        .map(|(member, value)| (member, Out::Value(value)))
                        .collect();
                    kept.push((label, Out::Object(rest)));
                }
                _ => kept.push((label, Out::Value(entry))),
            }
        }
        if !pairs.is_empty() {
            maps = Some(pairs);
            if let Some(place) = light.iter_mut().find(|(key, _)| key.is("attention")) {
                place.1 = Out::Object(kept);
            }
        }
    }
    let mut histograms = None;
    if let Some(Value::Object(written)) = probe.get("histograms") {
        let held: Option<Vec<(&'v str, Histogram)>> = if written.is_empty() {
            None
        } else {
            written
                .iter()
                .map(|(name, entry)| Some((name.as_str()?, histogram(entry)?)))
                .collect()
        };
        if held.is_some() {
            histograms = held;
            light.retain(|(key, _)| !key.is("histograms"));
        }
    }
    write(&mut text, &Out::Object(light), false);
    (text, maps, histograms)
}

/// `flight._histogram_held`: its four keys in the probe's order, `lo` and `hi` numbers, `counts` and
/// `nonfinite` integers Int64 holds.
fn histogram(entry: &Value<'_>) -> Option<Histogram> {
    let Value::Object(members) = entry else { return None };
    if members.len() != HISTOGRAM_KEYS.len() || !members.iter().zip(HISTOGRAM_KEYS).all(|((name, _), key)| name.is(key))
    {
        return None;
    }
    let int64 = |value: &Value<'_>| match value {
        Value::Int(number) => Some(*number),
        _ => None,
    };
    let counts = match &members[2].1 {
        Value::Array(counts) => counts.iter().map(int64).collect::<Option<Vec<i64>>>()?,
        _ => return None,
    };
    Some(Histogram {
        lo: number(&members[0].1)?,
        hi: number(&members[1].1)?,
        counts,
        nonfinite: int64(&members[3].1)?,
    })
}
