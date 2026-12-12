mod partition;
mod result;
mod windows;

use serde::{Deserialize, Serialize};

use crate::{validate_candidate_ids, Candidate, Window};

use partition::preliminary_hands;

/// How retrieval-ordered candidates are partitioned into preliminary windows.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Partition {
    /// Distribute candidates cyclically across balanced hands.
    #[default]
    Dealt,
    /// Split candidates into contiguous, balanced hands.
    Contiguous,
    /// Shuffle assignments reproducibly while keeping retrieval order within each hand.
    Random,
}

/// Presentation order of finalists in the final window.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FinalOrder {
    /// Sort by placement within each hand and then original retrieval rank.
    #[default]
    ByPlace,
    /// Legacy order: group all qualifiers from each hand together.
    ByHand,
}

/// A fixed-quota, two-stage schedule inspired by DealRank.
pub struct DealSchedule {
    candidates: Vec<Candidate>,
    hands: Vec<Window>,
    quota: usize,
    top_k: usize,
    final_order: FinalOrder,
    repair_min_replacements: Option<usize>,
}

impl DealSchedule {
    /// Rerank only the first `window_size` candidates as a single window.
    pub fn top_window(
        mut candidates: Vec<Candidate>,
        window_size: usize,
        top_k: usize,
    ) -> Result<Self, String> {
        if window_size == 0 {
            return Err("window size must be positive".into());
        }
        validate_candidate_ids(&candidates)?;
        if top_k.min(candidates.len()) > window_size {
            return Err("top_k exceeds the top window size".into());
        }
        candidates.truncate(window_size);
        Self::new(candidates, window_size, 1, top_k)
    }

    /// Construct a schedule from candidates in retrieval order.
    ///
    /// Returns an error when IDs are empty or duplicated, the quota is invalid,
    /// or the finalists cannot fit in one window or satisfy the requested top-k.
    pub fn new(
        candidates: Vec<Candidate>,
        window_size: usize,
        quota: usize,
        top_k: usize,
    ) -> Result<Self, String> {
        Self::with_partition(candidates, window_size, quota, top_k, Partition::Dealt)
    }

    /// Construct a schedule with a specified preliminary partition.
    pub fn with_partition(
        candidates: Vec<Candidate>,
        window_size: usize,
        quota: usize,
        top_k: usize,
        partition: Partition,
    ) -> Result<Self, String> {
        Self::with_partition_seed(candidates, window_size, quota, top_k, partition, 0)
    }

    /// Construct a schedule with a reproducible random-assignment seed.
    pub fn with_partition_seed(
        candidates: Vec<Candidate>,
        window_size: usize,
        quota: usize,
        top_k: usize,
        partition: Partition,
        seed: u64,
    ) -> Result<Self, String> {
        if window_size == 0 || quota == 0 {
            return Err("window size and quota must be positive".into());
        }
        validate_candidate_ids(&candidates)?;
        let top_k = top_k.min(candidates.len());
        if candidates.is_empty() || top_k == 0 {
            return Ok(Self {
                candidates,
                hands: Vec::new(),
                quota,
                top_k,
                final_order: FinalOrder::default(),
                repair_min_replacements: None,
            });
        }
        if candidates.len() <= window_size {
            let hand = Window {
                id: 0,
                candidates: candidates.clone(),
            };
            return Ok(Self {
                candidates,
                hands: vec![hand],
                quota,
                top_k,
                final_order: FinalOrder::default(),
                repair_min_replacements: None,
            });
        }
        let hands = preliminary_hands(&candidates, window_size, partition, seed);
        let finalist_count: usize = hands.iter().map(|h| quota.min(h.candidates.len())).sum();
        if finalist_count > window_size || finalist_count < top_k {
            return Err("quota cannot fit or satisfy the final window".into());
        }
        Ok(Self {
            candidates,
            hands,
            quota,
            top_k,
            final_order: FinalOrder::default(),
            repair_min_replacements: None,
        })
    }

    /// Override finalist presentation order; use `ByHand` for older traces.
    pub fn with_final_order(mut self, order: FinalOrder) -> Self {
        self.final_order = order;
        self
    }

    /// Gate repair on the number of top-k members replaced by the final ranking.
    pub fn with_repair_min_replacements(mut self, minimum: Option<usize>) -> Self {
        self.repair_min_replacements = minimum;
        self
    }

    /// Return the first-stage windows in deterministic hand order.
    pub fn preliminary_windows(&self) -> &[Window] {
        &self.hands
    }
}
