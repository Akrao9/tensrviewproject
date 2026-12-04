//! `GET /v1/runs/{run_id}/ranks/{rank}/router`: one router's tokens per expert over a rank's steps, the matrix the
//! page draws as a heatmap, read from the typed `moe_counts` column (`flight.py` maps the record's `moe` to it: a
//! map of router name to a list of int64 counts, expert 1 first). Its parameters are `name` (the router, required),
//! `from_step`, `to_step` (exclusive) and `points` (the most columns, 5 to 2,000, 500 by default); it reads the
//! resolved view only (each attempt's rows below the next attempt's first step, as a series without
//! `attempts=all`), so `attempts` is refused as any other parameter it does not take.
//!
//! **The columns.** The steps from the first stored step in range to the last are cut into columns of `width`
//! whole steps each, as few as fit in `points` and in [`ROUTER_CELLS`] cells (columns times experts), so a
//! router of 64 experts has at most 512 columns. Each column holds, for each expert, the tokens it took over the
//! column's steps (`tokens`), and the lowest and the highest share of a step's tokens it took on any one step of
//! the column (`low`, `high`). A mean alone would hide an expert starved on one step of a wide column (share 0
//! among shares near even) or one that took most tokens on one step: `low` and `high` keep that step's share,
//! so the page can draw it. A step whose counts are all zero routed no token: it is counted in `no_tokens` and
//! gives no share. A column with no step of this router is null, never zeros.
//!
//! **What is left out.** The number of experts is the length of the first counts read; a step whose list has
//! another length, or holds a null or a negative count, is not drawn and is counted in `left_out` (with the
//! first such step). A router with more than [`ROUTER_EXPERTS`] experts is refused (`422 too_many_experts`). A
//! count past what int64 holds travels in `extra_json` (`flight._SPLIT`), which this route does not read: that
//! step has no entry for the router here.

use super::*;

/// The most columns a read asks for (`points`): 5 to this, [`ROUTER_POINTS_DEFAULT`] when not given.
pub const ROUTER_POINTS_MOST: i64 = 2_000;
pub const ROUTER_POINTS_DEFAULT: i64 = 500;
/// The most cells (columns times experts) one answer holds: about 1.6 MB of JSON at the most.
pub const ROUTER_CELLS: usize = 32_768;
/// The most experts a router read draws (at least eight columns of them).
pub const ROUTER_EXPERTS: usize = 4_096;
/// What a cell costs while it is built and written: its sums and shares, and their JSON.
const CELL_BYTES: usize = 24 + 48;

/// What `.../router` asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouterQuery {
    pub router: String,
    pub from_step: Option<i64>,
    pub to_step: Option<i64>,
    pub points: usize,
}

impl RouterQuery {
    pub fn parse(query: &Query) -> Result<Self, ReadError> {
        query.only(&["name", "from_step", "to_step", "points"])?;
        let (from_step, to_step) = query.steps()?;
        let router = query
            .get("name")
            .filter(|name| !name.is_empty())
            .ok_or_else(|| ReadError::bad_parameter("name", "is required: the router's name"))?
            .to_string();
        let points = query
            .int("points", Some(ROUTER_POINTS_DEFAULT), 5, ROUTER_POINTS_MOST)?
            .unwrap_or(ROUTER_POINTS_DEFAULT) as usize;
        Ok(Self {
            router,
            from_step,
            to_step,
            points,
        })
    }
}

/// What a router read read and will hold: the rank's view and its cost in bytes.
pub struct RouterPrepared {
    view: RankView,
    cost: usize,
}

impl RouterPrepared {
    pub fn cost(&self) -> usize {
        self.cost
    }
}

/// One column of the matrix.
#[derive(Clone, Debug)]
struct GridColumn {
    first: i64,
    last: i64,
    steps: usize,
    no_tokens: usize,
    tokens: Vec<i64>,
    /// Each expert's lowest and highest share of one step's tokens; none while no step of the column routed one.
    shares: Option<(Vec<f64>, Vec<f64>)>,
}

/// The router's matrix as it is read: rows may come in any order (each step counts once in the resolved view).
#[derive(Clone, Debug)]
pub struct Grid {
    /// The steps the columns cover, `lo` to `hi` inclusive; none when the range holds no stored step.
    range: Option<(i64, i64)>,
    points: usize,
    experts: Option<usize>,
    width: i64,
    columns: Vec<Option<GridColumn>>,
    of: usize,
    left_out: usize,
    first_left_out: Option<i64>,
}

/// What a step's entry for the router is: its counts, or a list that cannot be drawn.
pub enum Entry {
    Counts(Vec<i64>),
    Unreadable,
}

impl Grid {
    /// A grid over steps `lo` to `hi` of at most `points` columns, its columns made when the first counts give
    /// the number of experts.
    pub fn new(range: Option<(i64, i64)>, points: usize) -> Self {
        Self {
            range: range.filter(|(lo, hi)| lo <= hi),
            points: points.max(1),
            experts: None,
            width: 1,
            columns: Vec::new(),
            of: 0,
            left_out: 0,
            first_left_out: None,
        }
    }

    fn leave_out(&mut self, step: i64) {
        self.left_out += 1;
        self.first_left_out = Some(self.first_left_out.map_or(step, |first| first.min(step)));
    }

    /// The columns for `experts`: as few steps a column as fit in `points` and in `ROUTER_CELLS` cells.
    fn shape(&mut self, experts: usize) {
        let Some((lo, hi)) = self.range else {
            return;
        };
        let most = (ROUTER_CELLS / experts).clamp(1, self.points) as i128;
        let span = i128::from(hi) - i128::from(lo) + 1;
        let width = (span + most - 1) / most;
        let columns = (span + width - 1) / width;
        self.experts = Some(experts);
        self.width = width as i64;
        self.columns = vec![None; columns as usize];
    }

    /// One step's entry. A step outside the range is passed over; one of another width is left out.
    pub fn add(&mut self, step: i64, entry: Entry, router: &str) -> Result<(), ReadError> {
        let Some((lo, hi)) = self.range else {
            return Ok(());
        };
        if step < lo || step > hi {
            return Ok(());
        }
        let Entry::Counts(counts) = entry else {
            self.leave_out(step);
            return Ok(());
        };
        if self.experts.is_none() {
            if counts.is_empty() {
                self.leave_out(step);
                return Ok(());
            }
            if counts.len() > ROUTER_EXPERTS {
                return Err(ReadError::new(
                    422,
                    "too_many_experts",
                    format!(
                        "router {router:?} has {} experts at step {step}; this path draws at most {ROUTER_EXPERTS}",
                        counts.len()
                    ),
                ));
            }
            self.shape(counts.len());
        }
        let experts = self.experts.unwrap_or(0);
        if counts.len() != experts {
            self.leave_out(step);
            return Ok(());
        }
        let at = ((i128::from(step) - i128::from(lo)) / i128::from(self.width)) as usize;
        let column = self.columns[at].get_or_insert_with(|| GridColumn {
            first: step,
            last: step,
            steps: 0,
            no_tokens: 0,
            tokens: vec![0; experts],
            shares: None,
        });
        column.first = column.first.min(step);
        column.last = column.last.max(step);
        column.steps += 1;
        let total: i128 = counts.iter().map(|count| i128::from(*count)).sum();
        for (sum, count) in column.tokens.iter_mut().zip(&counts) {
            *sum = sum.saturating_add(*count);
        }
        if total == 0 {
            column.no_tokens += 1;
        } else {
            let (low, high) = column
                .shares
                .get_or_insert_with(|| (vec![f64::INFINITY; experts], vec![f64::NEG_INFINITY; experts]));
            for (expert, count) in counts.iter().enumerate() {
                let share = (i128::from(*count) as f64) / (total as f64);
                low[expert] = low[expert].min(share);
                high[expert] = high[expert].max(share);
            }
        }
        self.of += 1;
        Ok(())
    }

    /// The matrix as JSON (the module's doc), with the read's `stored_through` and `held`.
    pub fn json(&self, router: &str) -> Json {
        let numbers = |values: &[f64]| Json::Arr(values.iter().map(|value| Json::Float(significant(*value))).collect());
        let columns: Vec<Json> = self
            .columns
            .iter()
            .map(|column| match column {
                None => Json::Null,
                Some(column) => {
                    let (low, high) = match &column.shares {
                        Some((low, high)) => (numbers(low), numbers(high)),
                        None => (Json::Null, Json::Null),
                    };
                    Json::obj()
                        .with("first", column.first)
                        .with("last", column.last)
                        .with("steps", column.steps)
                        .with("no_tokens", column.no_tokens)
                        .with(
                            "tokens",
                            Json::Arr(column.tokens.iter().map(|sum| Json::Int(*sum)).collect()),
                        )
                        .with("low", low)
                        .with("high", high)
                }
            })
            .collect();
        let shaped = self.experts.is_some();
        Json::obj()
            .with("router", router)
            .with("experts", self.experts)
            .with("from_step", self.range.filter(|_| shaped).map(|(lo, _)| lo))
            .with(
                "to_step",
                self.range.filter(|_| shaped).map(|(_, hi)| hi.saturating_add(1)),
            )
            .with("width", if shaped { Json::Int(self.width) } else { Json::Null })
            .with("downsampled", shaped && self.width > 1)
            .with("columns", Json::Arr(columns))
            .with("of", self.of)
            .with("left_out", self.left_out)
            .with("first_left_out", self.first_left_out)
    }
}

/// A share to six significant digits, which keeps the body near half the size of the shortest exact form: a share
/// that is not zero stays above zero, however small, and zero stays zero.
fn significant(value: f64) -> f64 {
    format!("{value:.5e}").parse().unwrap_or(value)
}

/// The router's entry of `moe_counts` at `row`: none when the row has no entry for it.
fn entry(batch: &RecordBatch, row: usize, router: &str) -> Option<Entry> {
    let map = batch.column_by_name("moe_counts")?.as_map_opt()?;
    let at = map_entry(map, row, router)?;
    let values = map.values();
    let list: ArrayRef = match values.data_type() {
        DataType::List(_) if !values.is_null(at) => values.as_list::<i32>().value(at),
        DataType::LargeList(_) if !values.is_null(at) => values.as_list::<i64>().value(at),
        _ => return Some(Entry::Unreadable),
    };
    let counts: Option<Vec<i64>> = (0..list.len())
        .map(|expert| integer(list.as_ref(), expert).filter(|count| *count >= 0))
        .collect();
    Some(counts.map_or(Entry::Unreadable, Entry::Counts))
}

impl StoreReader {
    /// What a router read will hold: the parts it reads at once and its cells.
    pub async fn router_estimate(
        &self,
        run_id: &str,
        rank: i32,
        query: &RouterQuery,
    ) -> Result<RouterPrepared, ReadError> {
        let view = self.rank_view(run_id, rank).await?;
        let mut sizes: Vec<u64> = view
            .parts
            .iter()
            .filter(|part| meets(part, query.from_step, query.to_step))
            .map(|part| part.size)
            .collect();
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        let at_once: u64 = sizes.iter().take(PARTS_AT_ONCE).sum();
        let cells = ROUTER_CELLS.min(query.points.saturating_mul(ROUTER_EXPERTS));
        let cost = at_once as usize + cells * CELL_BYTES + RESERVE_FLOOR_BYTES;
        Ok(RouterPrepared { view, cost })
    }

    /// `GET .../router` with what `router_estimate` read: every part in range read once, several fetched at
    /// once, and decoded on one thread of the blocking pool into the grid, in memory bounded by its cells.
    pub async fn router_prepared(
        &self,
        query: &RouterQuery,
        held: Option<Held>,
        prepared: RouterPrepared,
    ) -> Result<String, ReadError> {
        let reader = self.clone();
        let query = query.clone();
        let handle = tokio::runtime::Handle::current();
        blocking(move || reader.router_blocking(&handle, &query, held, prepared.view)).await?
    }

    fn router_blocking(
        &self,
        handle: &tokio::runtime::Handle,
        query: &RouterQuery,
        held: Option<Held>,
        view: RankView,
    ) -> Result<String, ReadError> {
        let (from, to) = (query.from_step, query.to_step);
        let cut = |attempt: i64| view.cutoffs.get(&attempt).copied().flatten();
        let mut parts: Vec<RankObject> = view
            .parts
            .iter()
            .filter(|part| meets(part, from, to) && cut(part.attempt).is_none_or(|cut| part.first < cut))
            .cloned()
            .collect();
        // In step order, and read in that order: the number of experts is the first counts read, so the answer does
        // not depend on which part's fetch ends first.
        parts.sort_by_key(|part| (part.first, part.attempt));
        // The range the columns cover, from the parts' names: the steps they can hold in range and below their
        // attempt's cutoff.
        let lo = parts
            .iter()
            .map(|part| from.map_or(part.first, |from| part.first.max(from)))
            .min();
        let hi = parts
            .iter()
            .map(|part| {
                let last = cut(part.attempt).map_or(part.last, |cut| part.last.min(cut.saturating_sub(1)));
                to.map_or(last, |to| last.min(to.saturating_sub(1)))
            })
            .max();
        let mut grid = Grid::new(lo.zip(hi), query.points);
        let wanted = ["step".to_string(), "moe_counts".to_string()];
        let mut fetched = futures::stream::iter(parts.iter())
            .map(|part| async move { self.object_bytes(part).await.map(|bytes| (part, bytes)) })
            .buffered(PARTS_AT_ONCE);
        while let Some(read) = handle.block_on(fetched.next()) {
            let (part, bytes) = read?;
            let below = cut(part.attempt);
            let mut refused: Option<ReadError> = None;
            decode(bytes, &wanted, |batch| {
                let Some(steps) = batch.column_by_name("step") else {
                    return true;
                };
                for row in 0..batch.num_rows() {
                    let Some(step) = integer(steps.as_ref(), row) else {
                        continue;
                    };
                    if !in_range(step, from, to) || below.is_some_and(|cut| step >= cut) {
                        continue;
                    }
                    if let Some(found) = entry(batch, row, &query.router) {
                        if let Err(error) = grid.add(step, found, &query.router) {
                            refused = Some(error);
                            return false;
                        }
                    }
                }
                true
            })
            .map_err(|cause| ReadError::unreadable(&part.location, cause))?;
            if let Some(error) = refused {
                return Err(error);
            }
        }
        Ok(grid
            .json(&query.router)
            .with("stored_through", view.stored_through())
            .with("held", held_json(held))
            .text())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn even(experts: usize, each: i64) -> Vec<i64> {
        vec![each; experts]
    }

    fn column(grid: &Grid, at: usize) -> &GridColumn {
        grid.columns[at].as_ref().unwrap()
    }

    /// The downsampling rule: one step on which an expert took no token, and one on which an expert took 90% of
    /// them, each inside a column of 100 steps whose other steps are even, keep that step's share in the column's
    /// `low` and `high`, where the column's mean share is near even.
    #[test]
    fn a_starved_step_and_a_dominant_step_survive_a_wide_column() {
        let mut grid = Grid::new(Some((0, 999)), 10);
        for step in 0..1000 {
            let mut counts = even(8, 100);
            if step == 500 {
                counts[2] = 0;
            }
            if step == 777 {
                counts = vec![630, 10, 10, 10, 10, 10, 10, 10];
            }
            grid.add(step, Entry::Counts(counts), "r").unwrap();
        }
        assert_eq!(grid.width, 100);
        assert_eq!(grid.columns.len(), 10);
        let starved = column(&grid, 5);
        let (low, _) = starved.shares.as_ref().unwrap();
        assert_eq!(low[2], 0.0);
        let mean = starved.tokens[2] as f64 / starved.tokens.iter().sum::<i64>() as f64;
        assert!(mean > 0.12, "the mean hides it: {mean}");
        let dominant = column(&grid, 7);
        let (_, high) = dominant.shares.as_ref().unwrap();
        assert!((high[0] - 0.9).abs() < 1e-12);
        let mean = dominant.tokens[0] as f64 / dominant.tokens.iter().sum::<i64>() as f64;
        assert!(mean < 0.14, "the mean hides it: {mean}");
        assert_eq!(grid.of, 1000);
    }

    /// A column with no step of the router is null; a step of zero tokens is counted and gives no share; a step of
    /// another width, or with an unreadable list, is left out and counted.
    #[test]
    fn gaps_idle_steps_and_other_widths_are_said_not_drawn_as_zeros() {
        let mut grid = Grid::new(Some((0, 99)), 10);
        grid.add(5, Entry::Counts(even(4, 3)), "r").unwrap();
        grid.add(6, Entry::Counts(even(4, 0)), "r").unwrap();
        grid.add(7, Entry::Counts(even(5, 3)), "r").unwrap();
        grid.add(8, Entry::Unreadable, "r").unwrap();
        grid.add(150, Entry::Counts(even(4, 3)), "r").unwrap();
        let body = grid.json("r").text();
        let value: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(value["experts"], 4);
        assert_eq!(value["columns"][0]["steps"], 2);
        assert_eq!(value["columns"][0]["no_tokens"], 1);
        assert_eq!(value["columns"][0]["low"], serde_json::json!([0.25, 0.25, 0.25, 0.25]));
        assert!(value["columns"][1].is_null());
        assert_eq!(value["left_out"], 2);
        assert_eq!(value["first_left_out"], 7);
        assert_eq!(value["of"], 2);
    }

    /// Six significant digits never make a share that is not zero read as zero.
    #[test]
    fn a_share_is_rounded_to_six_digits_and_never_to_zero() {
        assert_eq!(significant(0.0), 0.0);
        assert_eq!(significant(1.0 / 3.0), 0.333333);
        assert_eq!(significant(1e-300), 1e-300);
        assert!(significant(f64::MIN_POSITIVE) > 0.0);
        assert_eq!(significant(1.0), 1.0);
    }

    /// The columns are bounded by `points` and by the cells: 64 experts take at most 512 columns.
    #[test]
    fn the_columns_are_bounded_by_points_and_by_cells() {
        for (experts, points, most) in [
            (64usize, 2000usize, 512usize),
            (8, 2000, 2000),
            (8, 100, 100),
            (4096, 2000, 8),
        ] {
            let mut grid = Grid::new(Some((0, 64_999)), points);
            grid.add(0, Entry::Counts(even(experts, 1)), "r").unwrap();
            assert!(grid.columns.len() <= most, "{experts} {points}: {}", grid.columns.len());
            assert!(grid.columns.len() * experts <= ROUTER_CELLS);
            assert!(grid.columns.len() as i64 * grid.width >= 65_000);
        }
        let mut grid = Grid::new(Some((0, 9)), 500);
        grid.add(0, Entry::Counts(even(2, 1)), "r").unwrap();
        assert_eq!((grid.columns.len(), grid.width), (10, 1));
        let mut grid = Grid::new(Some((0, 9)), 500);
        let refused = grid
            .add(0, Entry::Counts(even(ROUTER_EXPERTS + 1, 1)), "r")
            .unwrap_err();
        assert_eq!((refused.status, refused.code), (422, "too_many_experts"));
    }
}
