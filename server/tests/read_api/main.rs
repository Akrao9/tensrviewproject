//! The read API (`WAVE_AN_CONTRACT.md`) and the catalog behind it: the shared cases, the catalog and its
//! seam with the store, the HTTP side's connections, budget, pages, series and reports, and the server's
//! start and stop around them. Each module's own doc says which rule or bug its tests hold.

#[path = "../lane_aa3_support/mod.rs"]
mod lane_aa3_support;

mod busy_beside_wide_pages;
mod byte_oracle;
mod catalog;
mod catalog_and_store;
mod catalog_type_list;
mod judge_intake;
mod old_engine_report;
mod page;
mod records_progress;
mod router_counts;
mod serving;
mod shared_cases;
mod store_health_and_lines;
mod support;
