# Maps are held entry by entry, with refused entries in extra_json and exact copies of rounded integers

Status: accepted. Recorded Dec 10, 2026 from the comments of the files below, which were then deleted.

## Context

Before wave AJ (A3; WAVE_AJ_CONTRACT.md section 1), one entry a map column could not hold moved the whole map to extra_json and the store's readers lost its siblings. `scalars` joined later (AQ5-D7).

## Decision

The maps of _SPLIT (grad_norms, weight_norms, update_rms, moe_top_k, moe, replica_spread), each with its entries' converter, are held entry by entry; `scalars` is held entry by entry too, by _scalars, which also keeps a bool and an integer past 2**53 aside. _past_float finds such an integer by `float(value) != value`, which works because Python compares an int with a float exactly. When Arrow refuses a whole map, the entries it refuses alone are found one by one (a name with a lone surrogate). The maps whose refused entry stays in the column as null, not absent (_NULL_REFUSED, only grad_norms): a gradient that is listed with no value, as Python reads the raw `true` or string, so an update comparison takes the whole-total fallback (a non-finite norm ends the split) and a stalled weight's streak resets on it, where an unlisted gradient would leave both alone. On reading back, the entries the column could not hold are merged beside those it did, and the scalars it holds only rounded are restored exactly; an entry of the column's own name is replaced where it stands, so the record keeps its order.

## Consequences

History: the null-not-absent rule was set so the Python and the Rust detectors agreed; the Rust detectors were retired on Nov 30, 2026, and the rule now holds for the Python rules alone.

## Where

- sdk/src/tensorquill/flight_rows.py
