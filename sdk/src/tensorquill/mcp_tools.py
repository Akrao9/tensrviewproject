"""The MCP server's tool list as `tools/list` gives it (`TOOLS`: each tool's name, title, description, input schema
and read-only annotations, with the passages of words several descriptions share), and the function that answers
each tool (`_HANDLERS`).

Divided out of `mcp_server.py` on Dec 6, 2026, moved without a change: `tensorquill.mcp_server` still gives every name
defined here.

Imports: the standard library and, of the package, `evidence_common`, `evidence_kinds`, `mcp_source`, `mcp_render` and
the modules of the tools (`mcp_incidents`, `mcp_series`, `mcp_status`, `mcp_other_runs`), for the functions and the
limits they define. It must not import `mcp_server` or `mcp_protocol`, which import it.
"""

from __future__ import annotations

from typing import Any, Callable

from .evidence_common import NO_PEER_WORDS
from .evidence_kinds import SERVER_KINDS
from .mcp_source import SERIES_KINDS
from .mcp_render import PER_RANK_ROWS
from .mcp_incidents import DEFAULT_INCIDENTS, MAX_INCIDENTS, list_incidents, get_incident
from .mcp_series import DEFAULT_POINTS, MAX_POINTS, get_series
from .mcp_status import get_all_ranks_status
from .mcp_other_runs import DEFAULT_RUNS, MAX_RUNS, MAX_COMPARED, list_runs, compare_runs


_NOT_NEWER_WORDS = (
    " `{where}`, only when the server received rows of {whose} and did not store them because their step was not"
    " above a step it had already kept for their attempt: `rows` is how many such rows, and a row sent again"
    " after the server acknowledged it (or after a restart) is counted again, so it is not a number of steps"
    " lost. `late_steps_confirmed`, beside it only when above zero,"
    " is how many distinct steps among them are confirmed to have arrived out of order inside one stored part, and"
    " are not stored. It is a lower bound: a late step that crosses a part boundary is not in it, so the same rows"
    " can give another count when the parts are cut elsewhere. With no `late_steps_confirmed`, none is confirmed"
    " as a step that arrived out of order. The other rows, if any, are not told apart from rows sent again. `note` says"
    " this with the numbers. Neither count is added to `dropped_rows`. With no key, the server reported no such row."
)

_SKIPS_WORDS = (
    "`skipped_updates`, only where a step record says who skipped an update: the updates skipped by who"
    " reported them (`caller`, `scaler`, `both`, and `optimizer` for an optimizer's own flag on an update the scaler did not skip, only when above zero), with `partial`, only when above zero, for the steps on which the scaler skipped some optimizers and applied others (counted there and under no other name; an update occurred on such a step) and, under `non_finite_gradients` (`steps`, `first_step`,"
    " `gradients`), the steps where a skip the caller or the optimizer reported had a gradient that was not finite. Such a"
    " gradient raises no incident (a skipped update is not judged on its gradient), so this is the only place it"
    " shows. With no key, no record says who skipped an update: none was skipped, or the capture was written"
    " before that was recorded."
)
_TENSORS_WORDS = (
    " `checkpoint_tensors`, only where a judged resume's load recorded what it found of the checkpoint's tensors:"
    " `resumes` counts those loads and `entries` gives the first five by step, each with its `step`, `rank`,"
    " `attempt` and `state`. `compared` means the checkpoint entry named by `entry` was matched with the model's"
    " tensors (`by` says how the entry was found; `model`, `trainable`, `checkpoint`, `matched` count them; `missing`, `missing_frozen`, `missing_buffers`,"
    " `unexpected` and `shape_differs` each give a `count` and `names`); `unavailable` means they could not be,"
    " and `why` says why (for example a folder, an ambiguous source, a model state not identified). No"
    " resume_incomplete incident means every trainable tensor was there only for a resume whose entry says"
    " `compared`. With no key, no load recorded its tensors, so nothing is said of them."
)
_BY_RANK_WORDS = (
    " For a run folder they are `skipped_updates_by_rank` and `checkpoint_tensors_by_rank`: one entry"
    " (`{\"rank\", ...}`) for each judged rank whose report has the block, listed up to"
    f" {PER_RANK_ROWS} (`skipped_updates_by_rank_omitted` or `checkpoint_tensors_by_rank_omitted` counts the rest),"
    " and with `rank`, that rank's entry only; a rank with no entry has no such block, and a rank that is not"
    " judged is in neither."
)
_KIND_KEYS_WORDS = (
    " `kind_checks`, only for kinds whose entry has one of them, gives what `kinds` leaves out of the entry:"
    " `stalled_weights.parameters_not_judged`, the parameters whose gradient could not be read, so no stall was"
    " looked for on them (the kind is still checked on the rest); `replica_drift.coverage`, how many of the ranks'"
    " replica step entries compared fingerprints (`steps`, `compared`), the ranks missing from any"
    " (`missing_ranks`), and the latest steps not compared with why (`not_compared`, `not_compared_omitted` the"
    " rest); `replica_activation_mismatch.coverage`, how many of the ranks' probe steps were compared (`steps`,"
    " `compared`, and `evidence_only` for those that could not raise, on a GPU or with a probe batch not read)"
    " and the latest not compared with why;"
    f" and `note` \"{NO_PEER_WORDS}\" on a cross-rank kind (`duplicate_batches`, `replica_drift`,"
    " `replica_activation_mismatch`) that saw"
    " one rank and had no other to compare it with, which is why it reads not_configured. With no `kind_checks`,"
    " no kind's entry has any of these."
)
_MICROBATCHES_WORDS = (
    " `microbatches`, only where a step record says how many microbatches its update covered: `known` and"
    " `unknown` count the step records with and without a count, `counts` the known steps by their count,"
    " `per_microbatch_gradients`, only where some update covered more than one microbatch, `available` false and"
    " the `reason` (the gradient is read once an update, so no statistic of one microbatch's gradient is recorded), and"
    " `noted_differs`, only where the count the training loop stated differs from its training data notes on some step,"
    " how many such steps, the first, and its `stated` and `noted` counts (the stated one is recorded), and"
    " `batches_differ`, only where a step's data notes of every phase, an evaluation's included, number other than"
    " both its count and its training notes, how many such steps, the first, and its `count` and `batches`. A layer's"
    " mean, std and"
    " zero_frac are of an update's last microbatch, its abs_max the largest over all of them; gradient norms, router"
    " counts and data notes span the update. For a run folder it is `microbatches_by_rank`. With no key, no record"
    " has a count: the loop stated none and noted no data, or the capture was written before the count."
)
_MEASUREMENTS_WORDS = (
    " `gradient_trend`, `attention_trends`, `update_trends` and `weight_jumps`, each only where the records hold"
    " what it reads, are descriptions of the run: numbers with no threshold, which no rule reads and which change"
    " no state. They are not findings or warnings, and a large `growth`, a low `update_trends` ratio or a large"
    " `weight_jumps` ratio is not by itself a fault (a healthy run can rise more than a faulty one). With no key the"
    " records do not hold what it reads (`gradient_trend` needs six points)."
)
_RULES_WORDS = (
    " A `moe_imbalance` incident with `since_start` true began at `step` and became reportable only at"
    " `reportable_step` (`when` says \"collapsed since step S, reportable at step R\"): it was not found at `step`."
    " `kind_checks.moe_imbalance.starting_state` lists routers still flagged on every sample since step 0 and"
    " not yet reportable (`{\"router\", \"samples\"}`); the kind then has not enough history for them."
    " `kind_checks.<kind>.modules_not_judged` names modules an activation kind did not judge because the capture"
    " could not read them (the `layers` entry of not_checked, with `coverage` `partial`; with `coverage` `none` the"
    " kinds are unavailable), and, on an attention kind, modules whose attention the probe did not read at one probe"
    " or more (the `attention_not_read` entry, with `coverage` `partial`): what was read of them is still judged,"
    " and an incident on one stands; where that entry names `kinds` (no module was read, or a reader could not list"
    " its modules) those kinds are unavailable. `stalled_weights.parameters_not_judged_by_rank` gives each rank's list when ranks"
    " differ. `moe_source`, only where the capture said how it read the routing, gives each router's `form`"
    " (scores, indices or map: the representation only) and `point`; `moe_source_words` says what the assignments"
    " are: \"the dispatched assignments\" only for `point` dispatched, \"the assignments the router asked for\""
    " for requested, and for unknown that whether a capacity limit came first is not known. With no `moe_source`,"
    " nothing is said of where the routing was taken."
)
_SCORES_WORDS = (
    " `scores` lists each `ratio` of the incident that has a `score` beside it (the incident's own, then each"
    " parameter's or module's, named under `at`), with `display`: \"score 31.2\", \"no score: fewer than 10 earlier"
    " values\" or \"no score: the earlier values had zero median absolute deviation\". A null score is no score,"
    " never 0. The score is how far the value is from the median of the earlier values, in units of their spread: a"
    " description, from which nothing is judged. An incident written before the score has no `scores`. A"
    " `moe_imbalance` incident with `since_start` has `when` (\"collapsed since step S, reportable at step R\");"
    " an `update_spike` incident may carry `lr` and `lr_before`, the learning rates at the step and at the step it"
    " was compared with; a router's incident carries its `moe_source` and `moe_source_words` where the capture said."
)

_INCIDENT_BLOCKS_WORDS = (
    " By its kind, and only where the evidence has them, it also carries what bears on it, as list_incidents"
    " describes each: `skipped_updates` for non_finite, grad_spike, update_spike, stalled_weights and"
    " loss_scale_trouble, `checkpoint_tensors` for resume_incomplete (for a run folder the `_by_rank` lists, of the"
    " ranks that show the incident), and `kind_checks` with its own kind's `parameters_not_judged`, `coverage` or"
    " the no-peer `note`."
)

_RANK = {
    "type": "integer", "minimum": 0,
    "description": "The rank to read, when the path holds several. Default: the path's own rank, else the lowest.",
}
_READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "list_incidents",
        "title": "List incidents",
        "description": (
            "Call this first. Lists what TensorQuill's detectors found in the run: each incident's id, kind, class"
            " (invariant, anomaly or observation), first step and `where` (the MoE layer and router with expert"
            " numbers, or the parameters or modules it names), in the order the evidence lists them. Also gives the"
            " run state with its reasons, what was not checked, and a text summary. An empty list is not by itself"
            " \"no failure\": read the run state's reasons and `kinds`. With no incidents, a state of healthy means"
            " the recorded steps were judged and nothing was found, for the kinds listed under `kinds.checked`"
            " only. A kind under `kinds.not_enough_history` is checked but its rule is still warming up: it has"
            " seen `records` of the `records_needed` it needs, could not have fired yet, and nothing found is not a"
            " verdict for it, though the state stays healthy (with `reported`, one of its faster rules did find the"
            " listed incident, which stands). A kind under `kinds.not_configured` was never looked"
            " for, because the capture does not record what it needs; one under `kinds.unavailable` was asked for"
            " and could not be judged, and makes the state degraded. Kinds under `kinds.history_not_stated` come"
            " from a file written before this was recorded: treat them as not enough history. When the answer has"
            " no `kinds` (a file from an older version, or a run folder with `kinds_not_stated`, which gives the"
            " reason), what was checked is not stated: do not infer it. A not_checked entry or an unknown rank"
            " means that part was not judged."
            " For a run folder the incidents are grouped across ranks, and `rank` keeps one rank's; `kinds` is"
            " then the whole run's, read as get_all_ranks_status describes; `rank.dropped_rows`, only when the server"
            " dropped rows of that rank (for a null key or a schema version it does not support), counts them (an"
            " upper bound); `rank.refused_batches`, only when it refused whole batches of that rank because a key"
            " column was missing or of another type, counts those batches apart (never added to the rows)."
            + _NOT_NEWER_WORDS.format(where="rank.rows_not_newer", whose="that rank") +
            " For a local .jsonl file, `run_end` says whether its session closed it: any state but `closed` means not"
            " known to have finished (still running, killed or never closed look the same)."
            " `writers`, only when another process wrote the same run ID and rank at once in a file of its own beside"
            " it (`<run_id>.rank<N>.<pid>.jsonl`), names those files: this file is one of the rank's writers, not the"
            " rank's whole, whatever its run state says."
            " Where one rank's evidence has them, `head_trends` gives the probe's language-model head numbers over"
            " the run: values with no threshold, never an incident (get_series with kind head gives each probe's). "
            + _SKIPS_WORDS + _TENSORS_WORDS + _BY_RANK_WORDS + _KIND_KEYS_WORDS + _MEASUREMENTS_WORDS
            + _MICROBATCHES_WORDS + _RULES_WORDS
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "rank": _RANK,
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_INCIDENTS,
                          "description": f"Most incidents to list (default {DEFAULT_INCIDENTS})."},
            },
            "additionalProperties": False,
        },
        "annotations": {"title": "List incidents", **_READ_ONLY},
    },
    {
        "name": "get_incident",
        "title": "Get one incident",
        "description": (
            "One incident in full, by the id list_incidents gave (for example grad_spike@310), or by the `mcp_id` a"
            " trigger handed over (`TENSORQUILL_INCIDENT_MCP_ID`, for example my-run/rank0/grad_spike@310, which names"
            " its run and ranks and needs no `rank`; a stall's is resolved only on the evidence file the trigger"
            " named, and when the stall listed now cannot be shown to be the one that fired, the answer is"
            " `original_incident_no_longer_identifiable` with the current stall's own id): every number the"
            " detector recorded, what its class means, the ranks that show it, for an MoE incident the sample it"
            " points at (largest expert shares, and the sample before; from compact evidence that left the steps"
            " between out, the last earlier one it keeps is `previous_kept_sample` instead), and the get_series"
            " calls that show the data behind it, with the rank to read." + _INCIDENT_BLOCKS_WORDS + _SCORES_WORDS
            + " By its kind it also carries the measurement that bears on it (`gradient_trend` for grad_spike,"
            " `update_trends` and `weight_jumps` for update_spike, `attention_trends` for the attention kinds): a"
            " description, never a finding."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "The incident's id from list_incidents, as <kind>@<step>."},
                "rank": _RANK,
            },
            "required": ["id"],
            "additionalProperties": False,
        },
        "annotations": {"title": "Get one incident", **_READ_ONLY},
    },
    {
        "name": "get_series",
        "title": "Get a series",
        "description": (
            "The recorded values of one layer (module: mean, std, abs_max, zero_frac), parameter (grad_norm, update_rms,"
            " weight_norm), MoE router (diversity, largest share and expert, experts with no tokens; `expert` adds"
            " that expert's share; token_entropy, token_entropy_share, max_abs_logit and z_loss where the capture"
            " recorded the router's token entropy and logit statistics, which routing_entropy_collapse judges), logged scalar (such as the loss, grad_norm, lr or microbatches, how many microbatches each update covered), captured batch data metric (kind='data': input_tokens, pad_tokens, non_pad_tokens, loss_tokens, loss_frac, counted_loss_frac, min_loss_tokens, max_loss_tokens, min_loss_frac, max_loss_frac and zero_loss_batches), or,"
            " from the probe, its language-model head (kind head: norm, mean, log_z, gap, gap_relative, positions)"
            " or an attention module (kind attention: entropy_share, the mean of its heads' finite shares; max_logit;"
            " heads; the rows counted) over a step range. A name that is also a layer's is the layer unless"
            " kind says otherwise, and the answer's `also` says so."
            f" At most `max_points` points come back (default {DEFAULT_POINTS}): a longer range is"
            " thinned to every nth recorded step, with the stride reported, and `over_range` gives the minimum,"
            " maximum (with their steps) and median over every recorded step in the range, so a one-step spike is"
            " not lost. Narrow `start` and `end` to see each step. Numbers have six significant digits; a NaN or"
            ' Inf is the string "nan", "inf" or "-inf". An integer too large for a float is shown as recorded and'
            " counted in `over_range` as `too_large_for_a_float`, out of its minimum, maximum and median."
            " A router's series from compact evidence that left steps"
            " out says under `compact` which steps it covers. A rank's records that hold more than one run ID are"
            " refused with the IDs, as list_incidents refuses them: a series is of one run. A router's series carries"
            " `moe_source` and `moe_source_words` where the capture said how it read the routing: \"the dispatched"
            " assignments\" only when `point` is dispatched. A sharded parameter's own values on a rank are its slice's;"
            " `whole` gives the whole parameter's from the ranks of a run folder in a store or of a folder of records"
            " files every rank writes to, per replica group, and names each step where a rank's slice was missing and"
            " why, with no value made from fewer ranks."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string",
                         "description": "The layer (module), parameter, router, scalar, data metric, head or attention module name,"
                                        " as an incident's `where` gives it."},
                "kind": {"type": "string", "enum": list(SERIES_KINDS), "description": "Only needed when one name is used for two kinds."},
                "stat": {"type": "string", "description": "One column only, such as abs_max or grad_norm. Default: all of them."},
                "expert": {"type": "integer", "minimum": 1,
                           "description": "For a router: also give this expert's share. Experts are numbered from 1."},
                "start": {"type": "integer", "description": "First step of the range (default: the first recorded)."},
                "end": {"type": "integer", "description": "Last step of the range, inclusive (default: the last recorded)."},
                "max_points": {"type": "integer", "minimum": 1, "maximum": MAX_POINTS,
                               "description": f"Most points to return (default {DEFAULT_POINTS})."},
                "rank": _RANK,
                "whole": {"type": "boolean",
                          "description": "For a sharded parameter, or grad_norm for the whole model's total, of a run"
                                         " folder in a store or a folder of records files every rank writes to: the"
                                         " whole values combined from every rank's slices,"
                                         " with each rank's own and the steps where one was not made, and why."},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
        "annotations": {"title": "Get a series", **_READ_ONLY},
    },
    {
        "name": "get_all_ranks_status",
        "title": "Get the all-ranks status",
        "description": (
            "For a run folder in a tensorquill-server store, or an all-ranks evidence file: the run state, how many"
            " ranks are judged, unknown, clean and with incidents, each report state with its reason, the incidents"
            " grouped across ranks and those of the run as a whole (a stall, a silent rank), and the server's"
            " progress status. A rank whose report is not current is unknown and is never counted as clean."
            " `kinds` says what was checked for the run, over the judged ranks only (`kinds.judged_ranks`; those"
            " under `kinds.ranks_not_counted` are in no value). A kind under `kinds.checked` was checked on every"
            " judged rank with enough history, and only for those does nothing found mean anything. A kind takes"
            " its worst judged rank's value, so one under `kinds.not_configured` or `kinds.unavailable` may still"
            " be checked on other ranks: `kinds.differs_by_rank` names each such kind's ranks by value (with"
            " `not_enough_history` for those of its checked ranks still warming up, where nothing found is no"
            " verdict either), and an incident of that kind stands for the ranks that show it. `kinds.not_enough_history` gives the fewest"
            " `records` any judged rank has and the ranks still warming up. When a judged rank's report does not"
            " say what was checked, or no rank is judged, there is no `kinds`: `kinds_not_stated` gives the reason,"
            f" and nothing is to be inferred. `per_rank[].kinds` counts each rank's own {len(SERVER_KINDS)} kinds. While ranks are"
            " stopped, `stopped_stacks` groups those that sent a stack by where their main thread was and names an odd"
            " group only when one is clearly apart (`verdict`); it is an observation, never the cause (see its"
            " `caveats`), and the ranks with no stack are listed, not compared. `dropped_rows`, only when the"
            " server dropped rows of the run (never stored) because a key of theirs was null or their schema version"
            " is one it does not support: how many in all, by key (`unsupported_schema_version` for the version) and"
            " by rank (`per_rank[].dropped_rows`, and in the `rank` entry). It is an upper bound: a batch sent again"
            " after a lost acknowledgement is counted again. With no key, none was dropped. `refused_batches`, only"
            " when the server refused whole batches of the run because a key column was missing or of another type"
            " (no row of them stored): how many batches in all, by key column and by rank (`per_rank[].refused_batches`,"
            " and in the `rank` entry). A count of batches, not rows, never added to `dropped_rows`; the same batch"
            " sent again is not counted again. With no key, none was refused."
            + _NOT_NEWER_WORDS.format(where="rows_not_newer", whose="the run (by rank in `ranks`, in"
                                      " `per_rank[].rows_not_newer` and `per_rank[].late_steps_confirmed`, and in the"
                                      " `rank` entry)") +
            " `rank` gives one rank's entry in full. On one rank's capture or evidence file this is an error that says so."
            " Each judged rank's skipped updates and checkpoint tensors, as list_incidents describes them for one rank:"
            + _BY_RANK_WORDS + " " + _SKIPS_WORDS.replace("`skipped_updates`", "A rank's `skipped_updates`", 1)
            + _TENSORS_WORDS.replace(" `checkpoint_tensors`", " A rank's `checkpoint_tensors`", 1) + _KIND_KEYS_WORDS
            + " `per_rank[].capture_stopped` (and the `rank` entry's), only for a rank whose capture stopped, is the"
            " server's status as written: `reason`, and `step`, the last step the session committed before it"
            " stopped. `step` 0 is step 0; `step` null means it committed none; no `step` key means the sender is older"
            " than the key and the step is not known."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"rank": {"type": "integer", "minimum": 0, "description": "Give this rank's entry in full."}},
            "additionalProperties": False,
        },
        "annotations": {"title": "Get the all-ranks status", **_READ_ONLY},
    },
    {
        "name": "list_runs",
        "title": "List runs",
        "description": (
            "The runs kept in the same folder or store as this one, by project: each run's name, run ID, run state,"
            " last step, incidents by class, first incident (kind and step), how many of the kinds were checked, and"
            " start time. The run ID is the identity; a name is a label and may repeat. It reads each run's manifest,"
            " its small evidence or report files and the ends of its .jsonl files (one over a megabyte is scanned"
            " for the attempts its lines name), and runs no detector: a local run whose evidence file was"
            " never written has `run_state` null and `evidence.state` \"missing\", which is not \"clean\"."
            " `evidence.state` \"several_run_ids\" is a run one of whose .jsonl files holds, for a rank, the records"
            " of more than one run ID (`evidence.run_ids`, and `evidence.files` with each file's ranks and IDs): its"
            " rows are not one run's, so the row gives no run state, last step or incident, whatever evidence file"
            " lies beside it, and compare_runs on another of those IDs names the file."
            " `evidence.state` \"several_writers\" is a run of which a rank was written by two processes at once, each"
            " in a file of its own (`evidence.writers`, each rank's files): the row gives no run state, last step or"
            " incident, and compare_runs refuses that rank."
            " `evidence.state` \"refused\" is a local run of which a .jsonl file holds a record whose identity is not"
            " valid (such as a step past Int64), which compare_runs refuses, and no evidence file was read: the run is"
            " listed with its last step as written and no run state or incident. Any run with such a file has"
            " `refused`: the file (`path`) and `reason`, the words compare_runs refuses it with, cut to 300 characters."
            " Only the lines the listing reads are looked at (a file's first line, its last megabyte and a last line"
            " with no newline): such a record in the middle of a file over a megabyte is not seen by list_runs, and"
            " compare_runs still refuses that run."
            " A run"
            " with `has_manifest` false was recorded before runs had a project, and is listed under"
            " `uncategorized` with its run ID as its name. `rank_count` is how many ranks the run has, or null when the"
            " listing cannot count them without reading every record (`rank_count_not_known` says why). For a run of"
            " several ranks the row is the whole run's, by the all-ranks rules: the incidents of every judged rank"
            " (`ranks_with_incidents` names them), and a kind counts as checked only when every judged rank checked"
            " it. A rank without a current report or evidence file is unknown (`evidence.unknown_ranks`), never"
            " clean; `kinds_not_stated` says why there is no count. `dropped_rows`, on a store run's row only when"
            " the server dropped rows of it (never stored) because a key of theirs was null or their schema version is"
            " one it does not support: how many in all, by key and by rank; an upper bound, since a batch sent again"
            " after a lost acknowledgement is counted again. No key means none was dropped. `refused_batches`, on a"
            " store run's row only when the server refused whole batches of it because a key column was missing or of"
            " another type: how many batches in all, by key column and by rank, never added to `dropped_rows`. No key"
            " means none was refused."
            + _NOT_NEWER_WORDS.format(where="rows_not_newer", whose="a store run, on its row, by rank in `ranks`") +
            " `freshness`, on a local run's row only when its evidence files do not cover the"
            " newest step its records reach: `current` false, `judged_to_step` (the step the evidence says it judged to,"
            " null when the file does not name one, as a file the command line writes does not), `records_to_step` and"
            " `why`. With `why` `records_newer` the row's state and incidents are the evidence's, as of that judgment, and"
            " say nothing of the steps after it; with `nothing_judged` (the evidence judged no step) or"
            " `thresholds_changed` no earlier result is shown and the state is unknown. No key means the evidence covers"
            " the newest step (a store's row never has it: a rank whose report is behind its stored parts is unknown)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Only this project's runs."},
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_RUNS,
                          "description": f"How many runs to list (default {DEFAULT_RUNS})."},
            },
            "additionalProperties": False,
        },
        "annotations": {"title": "List runs", **_READ_ONLY},
    },
    {
        "name": "compare_runs",
        "title": "Compare runs",
        "description": (
            "Compare two or more of the runs list_runs gives, each named by run ID or by name (a name that fits"
            " several runs is refused with their IDs; a path is never taken). The answer has four parts, to be read in"
            " this order. `setup`: the project, group, world size, versions and config keys that differ. `checked`:"
            " the kinds one run checked and another did not configure, could not judge, or has not had enough"
            " history for. `incidents`: by kind and what the incident names, with the runs that show it (`in`), each"
            " run's `first_step`, and `absent_from`, which says for each other run whether it looked: only"
            " `checked` there means that run looked, with enough history, and found none. `divergence`: for two"
            " paired runs, the first step and the layer or parameter where they part (`state` `diverged`), or"
            " `no_divergence`, or `no_answer` with the reason in `detail` (runs that never agreed early); any other"
            " `state` says why it was not asked, such as a run in a server's store or runs whose ranks differ"
            " (`ranks_differ`). Every rank of each run is read: its incidents come from all of its ranks (an entry's"
            " `ranks` names the ranks that show it), and in `checked` a kind is `checked` for the run only when every"
            " judged rank checked it with enough history (`history_not_stated`: some rank does not say). For two runs"
            " of several ranks, `divergence` compares each rank with the same rank of the other run and gives the"
            " earliest, with its `rank` and every rank's answer in `by_rank`. `rank` reads that one rank of every run"
            " instead. `incidents.other_ranks_not_compared` lists a run's ranks whose incidents are not in the answer:"
            " those not read, or, when every rank is read, those without a current report (not clean). Local files"
            " are judged here. A run in a server's store is read from the server's reports and no part is opened; a"
            " rank whose report is not current is unknown, and when no rank's is, the tool says so and compares"
            " nothing. `runs[].dropped_rows`, only for a run in a server's store whose server dropped rows with a"
            " null key or a schema version it does not support (with `rank`, that rank's): the rows in all, by key"
            " and by rank, the ranks listed up to"
            f" {PER_RANK_ROWS} (`ranks_omitted` counts the rest). It is an upper bound: a batch sent again after a"
            " lost acknowledgement is counted again. A run that dropped none has no such key."
            " `runs[].refused_batches`, only for such a run whose server refused whole batches because a key column"
            " was missing or of another type: the batches in all, by key column and by rank, bounded the same way;"
            " a count of batches, never added to `dropped_rows`. A run that refused none has no such key."
            + _NOT_NEWER_WORDS.format(where="runs[].rows_not_newer", whose="such a run (with `rank`, that rank's)")
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "runs": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": MAX_COMPARED,
                         "description": "Run IDs or names, as list_runs gives them. The first is A, the second B."},
                "project": {"type": "string", "description": "Look names up in this project only."},
                "rank": {"type": "integer", "minimum": 0, "description": "Read this one rank of every run (default: every rank)."},
            },
            "required": ["runs"],
            "additionalProperties": False,
        },
        "annotations": {"title": "Compare runs", **_READ_ONLY},
    },
)
_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {
    "list_incidents": list_incidents, "get_incident": get_incident, "get_series": get_series,
    "get_all_ranks_status": get_all_ranks_status, "list_runs": list_runs, "compare_runs": compare_runs,
}
