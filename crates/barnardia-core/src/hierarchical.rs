//! Multi-stage fixed-quota dealing in retrieval order.

use std::collections::HashSet;

use crate::{
    complete_ranking, validate_candidate_ids, Candidate, Observation, Provenance, RerankResult,
    Window,
};

/// Two filtering stages at most, followed by a final window.
pub struct HierarchicalDealSchedule {
    original: Vec<Candidate>,
    window_size: usize,
    top_k: usize,
    quotas: Vec<usize>,
    stage: usize,
    next_id: usize,
    pending: Vec<Window>,
    result: Option<RerankResult>,
}

fn survivor_count(n: usize, hands: usize, quota: usize) -> usize {
    let base = n / hands;
    let larger = n % hands;
    larger * quota.min(base + 1) + (hands - larger) * quota.min(base)
}

fn dealt(pool: &[Candidate], width: usize, first_id: usize) -> Vec<Window> {
    let count = pool.len().div_ceil(width);
    let mut windows: Vec<Window> = (0..count)
        .map(|i| Window {
            id: first_id + i,
            candidates: Vec::new(),
        })
        .collect();
    for (i, candidate) in pool.iter().enumerate() {
        windows[i % count].candidates.push(candidate.clone());
    }
    windows
}

impl HierarchicalDealSchedule {
    /// Construct a dealt plan. The first quota must be smaller than a window;
    /// the optional second quota defaults to `window_size / second_hand_count`.
    /// Plans that cannot fit in a final window or satisfy top-k are rejected.
    pub fn new(
        candidates: Vec<Candidate>,
        window_size: usize,
        first_quota: usize,
        second_quota: Option<usize>,
        top_k: usize,
    ) -> Result<Self, String> {
        if window_size < 2
            || first_quota == 0
            || first_quota >= window_size
            || second_quota == Some(0)
        {
            return Err("invalid hierarchical window or quota".into());
        }
        validate_candidate_ids(&candidates)?;
        let top_k = top_k.min(candidates.len());
        let mut quotas = Vec::new();
        let mut count = candidates.len();
        if top_k > 0 && count > window_size {
            let hands = count.div_ceil(window_size);
            count = survivor_count(count, hands, first_quota);
            quotas.push(first_quota);
            if count > window_size {
                let hands = count.div_ceil(window_size);
                let quota = second_quota.unwrap_or(window_size / hands);
                if quota == 0 {
                    return Err("too many survivors for a final window".into());
                }
                count = survivor_count(count, hands, quota);
                if count > window_size {
                    return Err("second quota overfills the final window".into());
                }
                quotas.push(quota);
            }
            if count < top_k {
                return Err("quotas cannot satisfy top_k".into());
            }
        }
        let pending = if top_k == 0 {
            Vec::new()
        } else {
            dealt(&candidates, window_size, 0)
        };
        let next_id = pending.len();
        let result = (top_k == 0).then(|| RerankResult {
            ids: Vec::new(),
            provenance: Vec::new(),
            complete: true,
            reason: None,
        });
        Ok(Self {
            original: candidates,
            window_size,
            top_k,
            quotas,
            stage: 0,
            next_id,
            pending,
            result,
        })
    }

    /// Pending windows of the current round, ordered by deterministic ID.
    pub fn next_batch(&self) -> &[Window] {
        &self.pending
    }

    pub fn observe_batch(&mut self, observations: &[Observation]) -> Result<(), String> {
        if self.result.is_some() || self.pending.is_empty() {
            return Err("no pending round".into());
        }
        let validation: Result<Vec<Vec<String>>, String> =
            if observations.len() != self.pending.len() {
                Err("one observation per window is required".into())
            } else {
                self.pending
                    .iter()
                    .zip(observations)
                    .map(|(window, observation)| {
                        complete_ranking(window, observation)
                            .map(|ids| ids.to_vec())
                            .map_err(|error| format!("window {}: {error}", window.id))
                    })
                    .collect()
            };
        let rankings = match validation {
            Ok(rankings) => rankings,
            Err(error) => {
                self.result = Some(self.fallback(error.clone()));
                self.pending.clear();
                return Err(error);
            }
        };
        if self.stage == self.quotas.len() {
            let ids = rankings[0][..self.top_k].to_vec();
            self.result = Some(RerankResult {
                ids,
                provenance: vec![Provenance::FinalWindow; self.top_k],
                complete: true,
                reason: None,
            });
            self.pending.clear();
            return Ok(());
        }
        let quota = self.quotas[self.stage];
        let survivors: HashSet<&str> = rankings
            .iter()
            .flat_map(|ranking| ranking.iter().take(quota).map(String::as_str))
            .collect();
        let pool: Vec<Candidate> = self
            .original
            .iter()
            .filter(|candidate| survivors.contains(candidate.id.as_str()))
            .cloned()
            .collect();
        self.stage += 1;
        self.pending = dealt(&pool, self.window_size, self.next_id);
        self.next_id += self.pending.len();
        Ok(())
    }

    fn fallback(&self, reason: String) -> RerankResult {
        RerankResult {
            ids: self
                .original
                .iter()
                .take(self.top_k)
                .map(|candidate| candidate.id.clone())
                .collect(),
            provenance: vec![Provenance::RetrievalOrder; self.top_k],
            complete: false,
            reason: Some(reason),
        }
    }

    pub fn result(&self) -> RerankResult {
        self.result
            .clone()
            .unwrap_or_else(|| self.fallback("schedule incomplete".into()))
    }
}
