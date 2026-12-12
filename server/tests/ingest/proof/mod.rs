//! Lane S2 (Dec 2026): the proof on the drop path and the new acknowledgement. Each module's own doc says which
//! rule of the wave-1 contract its tests hold.

mod byte_offsets;
mod differs_and_races;
mod folder_replay;
mod matrix;
mod not_newer;
mod refusal_offsets;
mod refused_rows;
mod replay_scan;
mod replay_values;
mod replay_values_faults;
mod replay_values_honest;
mod replay_values_races;
mod review2;
mod review5;
mod review6;
mod review7;
mod review_s3;
mod round3;
mod round4;
mod round6;
mod row_comparison;
mod shared_cases;
mod streams;
mod support;
mod v3_batches;
mod value_compare;
mod verdicts;
