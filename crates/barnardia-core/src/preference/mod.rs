//! Conservative aggregation of complete local permutations into a preference graph.

mod blitz;
mod graph;
mod pairwise;

pub use blitz::{BlitzSchedule, ScoredBlitz};
pub use graph::{GraphLayer, PreferenceGraph};
pub use pairwise::GraphSchedule;
