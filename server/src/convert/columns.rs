//! The rows as one Arrow record batch of protocol 5's layout: `flight.flight_schema()` field by field, as
//! pyarrow writes it (read from pyarrow 26.0.1 on Nov 28, 2026): the five key columns not nullable, every
//! other column nullable; a list's item field `item`, nullable; a map's entries `entries` (not nullable)
//! of `key` (Utf8, not nullable) and `value` (nullable), its keys not sorted.

use std::sync::Arc;

use arrow::array::{
    ArrayBuilder, ArrayRef, BooleanBuilder, Float32Builder, Float64Builder, Int32Builder, Int64Builder, ListBuilder,
    MapArray, StringBuilder, StructArray,
};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::datatypes::{DataType, Field, FieldRef, Fields, Schema, SchemaRef};
use arrow::error::ArrowError;
use arrow::record_batch::RecordBatch;

use super::row::{Histogram, MoeStat, Row};

fn list_of(item: DataType) -> DataType {
    DataType::List(Arc::new(Field::new_list_field(item, true)))
}

fn entries_of(value: DataType) -> FieldRef {
    Arc::new(Field::new(
        "entries",
        DataType::Struct(Fields::from(vec![
            Field::new("key", DataType::Utf8, false),
            Field::new("value", value, true),
        ])),
        false,
    ))
}

fn map_of(value: DataType) -> DataType {
    DataType::Map(entries_of(value), false)
}

fn layer_type() -> DataType {
    DataType::Struct(Fields::from(
        ["mean", "std", "abs_max", "zero_frac"]
            .iter()
            .map(|name| Field::new(*name, DataType::Float64, true))
            .collect::<Vec<_>>(),
    ))
}

fn moe_type() -> DataType {
    DataType::Struct(Fields::from(vec![
        Field::new("routed_tokens", DataType::Int64, true),
        Field::new("entropy", DataType::Float64, true),
        Field::new("diversity", DataType::Float64, true),
        Field::new("dead_experts", DataType::Int64, true),
        Field::new("dead_frac", DataType::Float64, true),
    ]))
}

fn histogram_type() -> DataType {
    DataType::Struct(histogram_fields())
}

fn histogram_fields() -> Fields {
    Fields::from(vec![
        Field::new("lo", DataType::Float64, true),
        Field::new("hi", DataType::Float64, true),
        Field::new("counts", list_of(DataType::Int64), true),
        Field::new("nonfinite", DataType::Int64, true),
    ])
}

/// Protocol 5's layout, `flight.flight_schema()` at the base, column for column and in its order.
pub fn schema() -> SchemaRef {
    let f64s = || DataType::Float64;
    let nullable = |name: &str, data_type: DataType| Field::new(name, data_type, true);
    Arc::new(Schema::new(vec![
        Field::new("schema_version", DataType::Int32, false),
        Field::new("run_id", DataType::Utf8, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("attempt", DataType::Int64, false),
        Field::new("step", DataType::Int64, false),
        nullable("ts", f64s()),
        nullable("lr", list_of(f64s())),
        nullable("grad_norm", f64s()),
        nullable("clip_grad_norm", f64s()),
        nullable("weight_norm", f64s()),
        nullable("weights_unchanged", list_of(DataType::Utf8)),
        nullable("step_skipped", DataType::Boolean),
        nullable("grad_scale", f64s()),
        nullable("scalars", map_of(f64s())),
        nullable("grad_norms", map_of(f64s())),
        nullable("weight_norms", map_of(f64s())),
        nullable("update_rms", map_of(f64s())),
        nullable("moe_top_k", map_of(DataType::Int32)),
        nullable("moe_counts", map_of(list_of(DataType::Int64))),
        nullable("replica_spread", map_of(list_of(f64s()))),
        nullable("layers", map_of(layer_type())),
        nullable("moe_stats", map_of(moe_type())),
        nullable("probe_json", DataType::Utf8),
        nullable("probe_maps", map_of(list_of(list_of(DataType::Float32)))),
        nullable("probe_histograms", map_of(histogram_type())),
        nullable("data_json", DataType::Utf8),
        nullable("checkpoint_json", DataType::Utf8),
        nullable("data_wait", f64s()),
        nullable("step_time", f64s()),
        nullable("system_json", DataType::Utf8),
        nullable("seq", DataType::Int64),
        nullable("record_version", DataType::Int32),
        nullable("extra_json", DataType::Utf8),
    ]))
}

/// A map column being built: the offsets, the keys, the values and which rows hold a map.
struct MapColumn<V> {
    offsets: Vec<i32>,
    keys: StringBuilder,
    values: V,
    valid: Vec<bool>,
}

impl<V> MapColumn<V> {
    fn new(values: V) -> Self {
        Self {
            offsets: vec![0],
            keys: StringBuilder::new(),
            values,
            valid: Vec::new(),
        }
    }

    fn push<'e, T: 'e>(&mut self, map: Option<&'e [(&'e str, T)]>, mut value: impl FnMut(&mut V, &'e T)) {
        if let Some(entries) = map {
            for (key, item) in entries {
                self.keys.append_value(key);
                value(&mut self.values, item);
            }
        }
        self.offsets.push(self.keys.len() as i32);
        self.valid.push(map.is_some());
    }
}

impl<V: ValueColumn> MapColumn<V> {
    fn finish(mut self, value: DataType) -> Result<ArrayRef, ArrowError> {
        let entries = StructArray::try_new(
            Fields::from(vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", value.clone(), true),
            ]),
            vec![Arc::new(self.keys.finish()), self.values.finish_column()],
            None,
        )?;
        let nulls = NullBuffer::from(self.valid);
        Ok(Arc::new(MapArray::try_new(
            entries_of(value),
            OffsetBuffer::new(self.offsets.into()),
            entries,
            (nulls.null_count() > 0).then_some(nulls),
            false,
        )?))
    }
}

/// The values of a map column.
trait ValueColumn {
    fn finish_column(&mut self) -> ArrayRef;
}

impl<B: ArrayBuilder> ValueColumn for B {
    fn finish_column(&mut self) -> ArrayRef {
        ArrayBuilder::finish(self)
    }
}

/// A map's struct values built field by field, with which entries hold a struct.
struct StructValues {
    fields: Fields,
    columns: Vec<Box<dyn ArrayBuilder>>,
    valid: Vec<bool>,
}

impl StructValues {
    fn finish_struct(&mut self) -> Result<ArrayRef, ArrowError> {
        let arrays: Vec<ArrayRef> = self.columns.iter_mut().map(|column| column.finish()).collect();
        let nulls = NullBuffer::from(std::mem::take(&mut self.valid));
        Ok(Arc::new(StructArray::try_new(
            self.fields.clone(),
            arrays,
            (nulls.null_count() > 0).then_some(nulls),
        )?))
    }

    fn float(&mut self, at: usize) -> &mut Float64Builder {
        self.columns[at].as_any_mut().downcast_mut().expect("a Float64 field")
    }

    fn int(&mut self, at: usize) -> &mut Int64Builder {
        self.columns[at].as_any_mut().downcast_mut().expect("an Int64 field")
    }
}

/// The most bytes of text, and the most items of a list or a map, one column of a batch may hold: Arrow
/// C++'s limits (`kBinaryMemoryLimit` and `kListMaximumElements`, the largest Int32 less one; recalled from
/// its source, not read here), under arrow-rs's (the largest Int32), whose builders panic past it.
pub(crate) const ARROW_LIMIT: usize = i32::MAX as usize - 1;

/// What a row adds to each of the batch's 32-bit offset buffers: the bytes of each text column (and of
/// each map's names and of `weights_unchanged`' items), and the items of each list and map column (and of
/// the lists inside a map's values). Their order is `sizes`'.
pub(crate) type Sizes = [usize; 36];

fn names<T>(map: &Option<Vec<(&str, T)>>) -> (usize, usize) {
    map.as_ref().map_or((0, 0), |entries| {
        (entries.iter().map(|(name, _)| name.len()).sum(), entries.len())
    })
}

fn inner<T, U>(map: &Option<Vec<(&str, T)>>, items: impl Fn(&T) -> &[U]) -> usize {
    map.as_ref()
        .map_or(0, |entries| entries.iter().map(|(_, value)| items(value).len()).sum())
}

/// What `row` adds to the batch's offset buffers (`Sizes`).
pub(crate) fn sizes(row: &Row<'_>, run_id: &str) -> Sizes {
    let text = |value: &Option<String>| value.as_ref().map_or(0, String::len);
    let mut out = [0; 36];
    let mut at = 0;
    let mut put = |value: usize| {
        out[at] = value;
        at += 1;
    };
    put(run_id.len());
    put(text(&row.probe_json));
    row.texts.iter().for_each(|value| put(text(value)));
    put(text(&row.extra_json));
    put(row
        .weights_unchanged
        .as_ref()
        .map_or(0, |items| items.iter().map(|item| item.len()).sum()));
    put(row.weights_unchanged.as_ref().map_or(0, Vec::len));
    put(row.lr.as_ref().map_or(0, Vec::len));
    let mut map = |(bytes, entries): (usize, usize)| {
        put(bytes);
        put(entries);
    };
    row.float_maps.iter().for_each(|column| map(names(column)));
    map(names(&row.moe_top_k));
    map(names(&row.moe_counts));
    map(names(&row.replica_spread));
    map(names(&row.layers));
    map(names(&row.moe_stats));
    map(names(&row.probe_maps));
    map(names(&row.probe_histograms));
    put(inner(&row.moe_counts, |counts| counts));
    put(inner(&row.replica_spread, |spread| spread));
    put(inner(&row.probe_maps, |grid| grid));
    put(row.probe_maps.as_ref().map_or(0, |entries| {
        entries
            .iter()
            .map(|(_, grid)| grid.iter().map(Vec::len).sum::<usize>())
            .sum()
    }));
    put(inner(&row.probe_histograms, |histogram| &histogram.counts));
    debug_assert_eq!(at, out.len());
    out
}

/// Builds the record batch, one row at a time.
pub(crate) struct Columns {
    schema_version: Vec<i32>,
    run_id: StringBuilder,
    rank: Vec<i32>,
    attempt: Vec<i64>,
    step: Vec<i64>,
    floats: [Float64Builder; 7],
    lr: ListBuilder<Float64Builder>,
    weights_unchanged: ListBuilder<StringBuilder>,
    step_skipped: BooleanBuilder,
    float_maps: [MapColumn<Float64Builder>; 4],
    moe_top_k: MapColumn<Int32Builder>,
    moe_counts: MapColumn<ListBuilder<Int64Builder>>,
    replica_spread: MapColumn<ListBuilder<Float64Builder>>,
    // A struct map's values are built in its StructValues beside it.
    layers: MapColumn<()>,
    layer_fields: StructValues,
    moe_stats: MapColumn<()>,
    moe_fields: StructValues,
    probe_json: StringBuilder,
    probe_maps: MapColumn<ListBuilder<ListBuilder<Float32Builder>>>,
    probe_histograms: MapColumn<()>,
    histogram_lo: Float64Builder,
    histogram_hi: Float64Builder,
    histogram_counts: ListBuilder<Int64Builder>,
    histogram_nonfinite: Int64Builder,
    texts: [StringBuilder; 3],
    seq: Int64Builder,
    record_version: Int32Builder,
    extra_json: StringBuilder,
    /// What the rows pushed hold in each offset buffer (`Sizes`).
    held: Sizes,
}

impl Columns {
    pub(crate) fn new() -> Self {
        let struct_values = |data_type: DataType| {
            let DataType::Struct(fields) = data_type else {
                unreachable!("a struct type")
            };
            let columns = fields
                .iter()
                .map(|field| -> Box<dyn ArrayBuilder> {
                    match field.data_type() {
                        DataType::Int64 => Box::new(Int64Builder::new()),
                        _ => Box::new(Float64Builder::new()),
                    }
                })
                .collect();
            StructValues {
                fields,
                columns,
                valid: Vec::new(),
            }
        };
        Self {
            schema_version: Vec::new(),
            run_id: StringBuilder::new(),
            rank: Vec::new(),
            attempt: Vec::new(),
            step: Vec::new(),
            floats: std::array::from_fn(|_| Float64Builder::new()),
            lr: ListBuilder::new(Float64Builder::new()),
            weights_unchanged: ListBuilder::new(StringBuilder::new()),
            step_skipped: BooleanBuilder::new(),
            float_maps: std::array::from_fn(|_| MapColumn::new(Float64Builder::new())),
            moe_top_k: MapColumn::new(Int32Builder::new()),
            moe_counts: MapColumn::new(ListBuilder::new(Int64Builder::new())),
            replica_spread: MapColumn::new(ListBuilder::new(Float64Builder::new())),
            layers: MapColumn::new(()),
            layer_fields: struct_values(layer_type()),
            moe_stats: MapColumn::new(()),
            moe_fields: struct_values(moe_type()),
            probe_json: StringBuilder::new(),
            probe_maps: MapColumn::new(ListBuilder::new(ListBuilder::new(Float32Builder::new()))),
            probe_histograms: MapColumn::new(()),
            histogram_lo: Float64Builder::new(),
            histogram_hi: Float64Builder::new(),
            histogram_counts: ListBuilder::new(Int64Builder::new()),
            histogram_nonfinite: Int64Builder::new(),
            texts: std::array::from_fn(|_| StringBuilder::new()),
            seq: Int64Builder::new(),
            record_version: Int32Builder::new(),
            extra_json: StringBuilder::new(),
            held: [0; 36],
        }
    }

    /// Whether a row of `sizes` fits beside the rows pushed, with no offset buffer past `limit`.
    pub(crate) fn has_room(&self, sizes: &Sizes, limit: usize) -> bool {
        self.held
            .iter()
            .zip(sizes)
            .all(|(held, more)| held.saturating_add(*more) <= limit)
    }

    pub(crate) fn len(&self) -> usize {
        self.step.len()
    }

    /// Appends a row; `sizes` is `sizes(row, run_id)`, which the caller has checked with `has_room`.
    pub(crate) fn push(&mut self, row: &Row<'_>, run_id: &str, sizes: &Sizes) {
        for (held, more) in self.held.iter_mut().zip(sizes) {
            *held += more;
        }
        self.schema_version.push(row.schema_version);
        self.run_id.append_value(run_id);
        self.rank.push(row.rank);
        self.attempt.push(row.attempt);
        self.step.push(row.step);
        for (column, value) in self.floats.iter_mut().zip(row.floats) {
            column.append_option(value);
        }
        match &row.lr {
            Some(values) => self.lr.append_value(values.iter().copied()),
            None => self.lr.append_null(),
        }
        match &row.weights_unchanged {
            Some(values) => self
                .weights_unchanged
                .append_value(values.iter().map(|text| Some(*text))),
            None => self.weights_unchanged.append_null(),
        }
        self.step_skipped.append_option(row.step_skipped);
        for (column, map) in self.float_maps.iter_mut().zip(&row.float_maps) {
            column.push(map.as_deref(), |values, value| values.append_option(*value));
        }
        self.moe_top_k
            .push(row.moe_top_k.as_deref(), |values, value| values.append_value(*value));
        self.moe_counts.push(row.moe_counts.as_deref(), |values, counts| {
            values.append_value(counts.iter().map(|count| Some(*count)))
        });
        self.replica_spread
            .push(row.replica_spread.as_deref(), |values, spread| {
                values.append_value(spread.iter().copied())
            });
        let layer_fields = &mut self.layer_fields;
        self.layers
            .push(row.layers.as_deref(), |_, layer: &Option<[Option<f64>; 4]>| {
                for at in 0..4 {
                    let value = layer.and_then(|layer| layer[at]);
                    layer_fields.float(at).append_option(value);
                }
                layer_fields.valid.push(layer.is_some());
            });
        let moe_fields = &mut self.moe_fields;
        self.moe_stats
            .push(row.moe_stats.as_deref(), |_, stat: &Option<MoeStat>| {
                let stat = stat.as_ref();
                moe_fields
                    .int(0)
                    .append_option(stat.and_then(|stat| stat.routed_tokens));
                moe_fields.float(1).append_option(stat.and_then(|stat| stat.entropy));
                moe_fields.float(2).append_option(stat.and_then(|stat| stat.diversity));
                moe_fields.int(3).append_option(stat.and_then(|stat| stat.dead_experts));
                moe_fields.float(4).append_option(stat.and_then(|stat| stat.dead_frac));
                moe_fields.valid.push(stat.is_some());
            });
        self.probe_json.append_option(row.probe_json.as_deref());
        self.probe_maps
            .push(row.probe_maps.as_deref(), |values, grid: &Vec<Vec<f32>>| {
                for line in grid {
                    values.values().append_value(line.iter().map(|value| Some(*value)));
                }
                values.append(true);
            });
        let (lo, hi, counts, nonfinite) = (
            &mut self.histogram_lo,
            &mut self.histogram_hi,
            &mut self.histogram_counts,
            &mut self.histogram_nonfinite,
        );
        self.probe_histograms
            .push(row.probe_histograms.as_deref(), |_, histogram: &Histogram| {
                lo.append_value(histogram.lo);
                hi.append_value(histogram.hi);
                counts.append_value(histogram.counts.iter().map(|count| Some(*count)));
                nonfinite.append_value(histogram.nonfinite);
            });
        for (column, text) in self.texts.iter_mut().zip(&row.texts) {
            column.append_option(text.as_deref());
        }
        self.seq.append_option(row.seq);
        self.record_version.append_option(row.record_version);
        self.extra_json.append_option(row.extra_json.as_deref());
    }

    pub(crate) fn finish(mut self) -> Result<RecordBatch, ArrowError> {
        let [ts, grad_norm, clip_grad_norm, weight_norm, grad_scale, data_wait, step_time] =
            self.floats.map(|mut builder| Arc::new(builder.finish()) as ArrayRef);
        let [scalars, grad_norms, weight_norms, update_rms] = self.float_maps.map(|map| map.finish(DataType::Float64));
        let [data_json, checkpoint_json, system_json] =
            self.texts.map(|mut builder| Arc::new(builder.finish()) as ArrayRef);
        let layers = {
            let values = self.layer_fields.finish_struct()?;
            finish_struct_map(self.layers, values, layer_type())?
        };
        let moe_stats = {
            let values = self.moe_fields.finish_struct()?;
            finish_struct_map(self.moe_stats, values, moe_type())?
        };
        let probe_histograms = {
            let values: ArrayRef = Arc::new(StructArray::try_new(
                histogram_fields(),
                vec![
                    Arc::new(self.histogram_lo.finish()),
                    Arc::new(self.histogram_hi.finish()),
                    Arc::new(self.histogram_counts.finish()),
                    Arc::new(self.histogram_nonfinite.finish()),
                ],
                None,
            )?);
            finish_struct_map(self.probe_histograms, values, histogram_type())?
        };
        let columns: Vec<ArrayRef> = vec![
            Arc::new(arrow::array::Int32Array::from(self.schema_version)),
            Arc::new(self.run_id.finish()),
            Arc::new(arrow::array::Int32Array::from(self.rank)),
            Arc::new(arrow::array::Int64Array::from(self.attempt)),
            Arc::new(arrow::array::Int64Array::from(self.step)),
            ts,
            Arc::new(self.lr.finish()),
            grad_norm,
            clip_grad_norm,
            weight_norm,
            Arc::new(self.weights_unchanged.finish()),
            Arc::new(self.step_skipped.finish()),
            grad_scale,
            scalars?,
            grad_norms?,
            weight_norms?,
            update_rms?,
            self.moe_top_k.finish(DataType::Int32)?,
            self.moe_counts.finish(list_of(DataType::Int64))?,
            self.replica_spread.finish(list_of(DataType::Float64))?,
            layers,
            moe_stats,
            Arc::new(self.probe_json.finish()),
            self.probe_maps.finish(list_of(list_of(DataType::Float32)))?,
            probe_histograms,
            data_json,
            checkpoint_json,
            data_wait,
            step_time,
            system_json,
            Arc::new(self.seq.finish()),
            Arc::new(self.record_version.finish()),
            Arc::new(self.extra_json.finish()),
        ];
        RecordBatch::try_new(schema(), columns)
    }
}

/// A map of structs, from its keys and offsets and the struct values built beside them.
fn finish_struct_map<V>(mut map: MapColumn<V>, values: ArrayRef, value: DataType) -> Result<ArrayRef, ArrowError> {
    let entries = StructArray::try_new(
        Fields::from(vec![
            Field::new("key", DataType::Utf8, false),
            Field::new("value", value.clone(), true),
        ]),
        vec![Arc::new(map.keys.finish()), values],
        None,
    )?;
    let nulls = NullBuffer::from(map.valid);
    Ok(Arc::new(MapArray::try_new(
        entries_of(value),
        OffsetBuffer::new(map.offsets.into()),
        entries,
        (nulls.null_count() > 0).then_some(nulls),
        false,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Array;

    #[test]
    fn an_empty_batch_has_the_schema() {
        let batch = Columns::new().finish().unwrap();
        assert_eq!(batch.num_rows(), 0);
        assert_eq!(batch.schema(), schema());
        assert!(batch.columns().iter().all(|column| column.is_empty()));
    }
}
