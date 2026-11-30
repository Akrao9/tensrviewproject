//! A rank's `incidents.json` as the server's own detectors wrote it before they were taken out (Nov 30, 2026):
//! written by the base binary of lane 4R (`334f3c9`, protocol 5) for a run of 10 steps of `grad_norm` 1.0 on one
//! rank, read from its store, and kept here as compact JSON text. Its `run_id` is `ref-run` and its `rank` 0;
//! [`for_rank`] gives it another run's ID and rank, as that binary would have written it there. It has no `engine`
//! key (the Python judge's reports carry `"engine": "python"`) and has `rebuilds` and `thresholds`.

/// The report as written, minified.
pub(crate) const OLD_ENGINE_REPORT: &str = concat!(
    "{\"attempt\":1,\"attempt_order\":\"first_seen\",\"checked\":[\"moe_imbalance\",\"starved_experts\",\"grad_spike\",",
    "\"update_spike\",\"stalled_weights\",\"repeated_steps\",\"loss_scale_trouble\",\"resume_lr_change\",",
    "\"resume_data_mismatch\",\"resume_incomplete\",\"data_stalled\",\"epoch_order_repeated\",\"activation_spike\",",
    "\"activation_drift\",\"dead_activations\",\"attention_collapse\",\"attention_uniform\",",
    "\"attention_logit_growth\",\"non_finite\",\"replica_drift\",\"memory_growth\",\"memory_pressure\",",
    "\"allocator_retries\",\"hardware_errors\",\"gpu_throttled\",\"input_starvation\"],",
    "\"gradient_trend\":{\"first\":1,\"first_step\":0,\"growth\":1,\"last\":1,\"last_step\":9,\"per_100_steps\":0,",
    "\"points\":10,\"series\":\"grad_norm\"},\"head_trends\":null,\"incidents\":[],",
    "\"kind_checks\":{\"activation_drift\":{\"enough_history\":false,\"needs\":\"layers (full capture)\",",
    "\"records\":0,\"records_needed\":110,\"value\":\"not_configured\"},",
    "\"activation_spike\":{\"enough_history\":false,\"needs\":\"layers (full capture)\",\"records\":0,",
    "\"records_needed\":11,\"value\":\"not_configured\"},\"allocator_retries\":{\"enough_history\":false,",
    "\"needs\":\"system.cuda (system=True)\",\"records\":0,\"records_needed\":1,\"value\":\"not_configured\"},",
    "\"attention_collapse\":{\"enough_history\":false,\"needs\":\"probe with attention (probe=)\",\"records\":0,",
    "\"records_needed\":4,\"value\":\"not_configured\"},\"attention_logit_growth\":{\"enough_history\":false,",
    "\"needs\":\"probe with attention (probe=)\",\"records\":0,\"records_needed\":4,\"value\":\"not_configured\"},",
    "\"attention_uniform\":{\"enough_history\":false,\"needs\":\"probe with attention (probe=)\",\"records\":0,",
    "\"records_needed\":4,\"value\":\"not_configured\"},\"data_stalled\":{\"enough_history\":false,",
    "\"needs\":\"data (session.watch_loader)\",\"records\":0,\"records_needed\":4,\"value\":\"not_configured\"},",
    "\"dead_activations\":{\"enough_history\":false,\"needs\":\"layers (full capture)\",\"records\":0,",
    "\"records_needed\":60,\"value\":\"not_configured\"},\"epoch_order_repeated\":{\"enough_history\":false,",
    "\"needs\":\"data (session.watch_loader)\",\"records\":0,\"records_needed\":4,\"value\":\"not_configured\"},",
    "\"gpu_throttled\":{\"enough_history\":false,\"needs\":\"system.nvml (system=True)\",\"records\":0,",
    "\"records_needed\":1,\"value\":\"not_configured\"},\"grad_spike\":{\"enough_history\":false,",
    "\"needs\":\"grad_norm or clip_grad_norm\",\"records\":10,\"records_needed\":13,\"value\":\"checked\"},",
    "\"hardware_errors\":{\"enough_history\":false,\"needs\":\"system.nvml (system=True)\",\"records\":0,",
    "\"records_needed\":2,\"value\":\"not_configured\"},\"input_starvation\":{\"enough_history\":false,",
    "\"needs\":\"data_wait with step_time (data_wait=True)\",\"records\":0,\"records_needed\":21,",
    "\"value\":\"not_configured\"},\"loss_scale_trouble\":{\"enough_history\":false,",
    "\"needs\":\"step_skipped (scaler=)\",\"records\":0,\"records_needed\":10,\"value\":\"not_configured\"},",
    "\"memory_growth\":{\"enough_history\":false,\"needs\":\"system.cuda (system=True)\",\"records\":0,",
    "\"records_needed\":6,\"value\":\"not_configured\"},\"memory_pressure\":{\"enough_history\":false,",
    "\"needs\":\"system.cuda (system=True)\",\"records\":0,\"records_needed\":1,\"value\":\"not_configured\"},",
    "\"moe_imbalance\":{\"enough_history\":false,\"needs\":\"moe: a router's expert counts\",\"records\":0,",
    "\"records_needed\":11,\"value\":\"not_configured\"},\"non_finite\":{\"enough_history\":true,\"needs\":\"layers,",
    " grad_norm, clip_grad_norm or grad_norms\",\"records\":10,\"records_needed\":1,\"value\":\"checked\"},",
    "\"repeated_steps\":{\"enough_history\":true,\"needs\":\"step records\",\"records\":10,\"records_needed\":1,",
    "\"value\":\"checked\"},\"replica_drift\":{\"enough_history\":false,",
    "\"needs\":\"replica_spread (replica_group=)\",\"records\":0,\"records_needed\":1,\"value\":\"not_configured\"},",
    "\"resume_data_mismatch\":{\"enough_history\":false,\"needs\":\"data (session.watch_loader)\",\"records\":0,",
    "\"records_needed\":1,\"value\":\"not_configured\"},\"resume_incomplete\":{\"enough_history\":false,",
    "\"needs\":\"checkpoint, or grad_scale (scaler=)\",\"records\":0,\"records_needed\":1,",
    "\"value\":\"not_configured\"},\"resume_lr_change\":{\"enough_history\":false,\"needs\":\"lr\",\"records\":0,",
    "\"records_needed\":1,\"value\":\"not_configured\"},\"stalled_weights\":{\"enough_history\":false,",
    "\"needs\":\"weights_unchanged with grad_norms (full capture)\",\"records\":0,\"records_needed\":3,",
    "\"value\":\"not_configured\"},\"starved_experts\":{\"enough_history\":false,",
    "\"needs\":\"moe: a router's expert counts\",\"records\":0,\"records_needed\":50,\"value\":\"not_configured\"},",
    "\"update_spike\":{\"enough_history\":false,",
    "\"needs\":\"update_rms with grad_norm or clip_grad_norm (updates=True)\",\"records\":0,",
    "\"records_needed\":102,\"value\":\"not_configured\"}},\"last_step\":9,\"memory\":null,",
    "\"moe_flagged\":{\"last_step\":null,\"samples\":0},\"not_checked\":[{\"check\":\"flight_recorder\",",
    "\"kinds\":[\"collective_hang\",\"collective_desync\"],",
    "\"reason\":\"PyTorch's Flight Recorder dumps stay on the training nodes; python -m tensorquill reads them\"},",
    "{\"check\":\"traincheck\",\"kinds\":[\"traincheck_violation\"],",
    "\"reason\":\"TrainCheck's results are not sent to the server; python -m tensorquill reads them\"}],",
    "\"rank\":0,\"rebuilds\":1,\"run_id\":\"ref-run\",\"schema_version\":1,\"source\":\"tensorquill-server\",",
    "\"steps\":10,\"thresholds\":{\"activation_dead_rise\":0.25,\"activation_drift_factor\":3,",
    "\"activation_spike_factor\":5,\"attention_collapse_ratio\":0.5,\"attention_logit_factor\":2,",
    "\"attention_min_history\":2,\"attention_sustain\":2,\"attention_uniform\":0.98,",
    "\"attention_uniform_rise\":0.2,\"attention_window\":5,\"data_stall_steps\":3,\"diversity_drop\":0.6,",
    "\"drift_tolerance\":0.000001,\"duplicate_window\":4096,\"input_rise\":0.2,\"input_share\":0.3,",
    "\"input_window\":20,\"memory_growth_bytes\":67108864,\"memory_growth_fraction\":0.05,",
    "\"memory_growth_readings\":6,\"memory_reserved_fraction\":0.95,\"order_compare\":64,\"order_min_batches\":3,",
    "\"overload_jump\":0.25,\"overload_threshold\":0.35,\"resume_lr_tolerance\":0.000001,\"scale_floor\":1,",
    "\"scale_skip_run\":10,\"scheduler_slack\":1,\"spike_factor\":5,\"spike_sustain\":3,\"spike_window\":50,",
    "\"stall_steps\":3,\"starve_ratio\":0.1,\"starve_window\":50,\"throttle_reported\":[\"sw_thermal\",",
    "\"hw_thermal\",\"hw_slowdown\",\"hw_power_brake\"],\"top_k\":null,\"update_alpha\":0.05,\"update_window\":100}}",
);

/// [`OLD_ENGINE_REPORT`] with `run_id` and `rank` set.
pub(crate) fn for_rank(run_id: &str, rank: i64) -> serde_json::Value {
    let mut report: serde_json::Value = serde_json::from_str(OLD_ENGINE_REPORT).unwrap();
    report["run_id"] = serde_json::json!(run_id);
    report["rank"] = serde_json::json!(rank);
    report
}
