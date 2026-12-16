//! Deterministic listwise scheduling primitives.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

pub mod boundary;
mod deal;
pub mod hierarchical;
pub mod metrics;
pub mod preference;
pub mod routing;
pub mod selection;
mod setwise;
mod sliding;

pub use deal::{DealSchedule, FinalOrder, Partition};
pub use setwise::SetwiseSchedule;
pub use sliding::SlidingSchedule;

/// A candidate in first-stage retrieval order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Candidate {
    /// Nonempty identifier, unique within the candidate pool.
    pub id: String,
    /// Passage text supplied to the model.
    pub text: String,
}

/// Truncate candidate texts by Unicode scalar value, returning the number changed.
pub fn truncate_candidate_texts(candidates: &mut [Candidate], max_chars: usize) -> usize {
    let mut changed = 0;
    for candidate in candidates {
        if let Some((offset, _)) = candidate.text.char_indices().nth(max_chars) {
            candidate.text.truncate(offset);
            changed += 1;
        }
    }
    changed
}

/// One window of candidates to present to a ranking model.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Window {
    pub id: usize,
    pub candidates: Vec<Candidate>,
}

/// The validated result of one model invocation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Observation {
    Complete(Vec<String>),
    Partial(Vec<String>),
    Failed(String),
}

/// The origin of each returned candidate's position.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Provenance {
    FinalWindow,
    RepairWindow,
    SetwiseSelection,
    GraphSelection,
    BlitzRankSelection,
    BlitzRankTie,
    PartialWindow,
    RetrievalOrder,
}

/// Result of a scheduling run, including the completion status.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerankResult {
    /// Returned candidate IDs in ranked order.
    pub ids: Vec<String>,
    /// Source of each position, in the same order as the IDs.
    pub provenance: Vec<Provenance>,
    /// Whether the schedule completed under its validation rules.
    pub complete: bool,
    /// A reason for an incomplete outcome, if available.
    pub reason: Option<String>,
}

fn validate_candidate_ids(candidates: &[Candidate]) -> Result<(), String> {
    let mut ids = HashSet::new();
    if candidates
        .iter()
        .any(|c| c.id.is_empty() || !ids.insert(&c.id))
    {
        return Err("candidate IDs must be nonempty and unique".into());
    }
    Ok(())
}

fn complete_ranking<'a>(
    window: &Window,
    observation: &'a Observation,
) -> Result<&'a [String], String> {
    let ids = match observation {
        Observation::Complete(ids) => ids,
        Observation::Partial(_) => return Err("partial ranking".into()),
        Observation::Failed(reason) => return Err(format!("ranking failed: {reason}")),
    };
    let expected: HashSet<&str> = window.candidates.iter().map(|c| c.id.as_str()).collect();
    if expected.len() != window.candidates.len() {
        return Err("window contains duplicate IDs".into());
    }
    let actual: HashSet<&str> = ids.iter().map(String::as_str).collect();
    if ids.len() != expected.len() || actual != expected {
        return Err("ranking must be a permutation of window IDs".into());
    }
    Ok(ids)
}
