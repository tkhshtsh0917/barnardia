//! Deterministic evidence-selection baselines.

mod facility_location;
mod mmr;
mod required_coverage;
mod xquad;

pub use facility_location::select_facility_location;
pub use mmr::select_mmr;
pub use required_coverage::{complete_required_coverage, select_required_coverage};
pub use xquad::select_xquad;
