mod scored;
pub use scored::ScoredBlitz;

use std::collections::HashSet;

use super::PreferenceGraph;
use crate::{Candidate, Observation, Provenance, RerankResult, Window};

/// Sequential BlitzRank-style tournament graph scheduling (Algorithm 1).
/// Completion reflects graph reachability, not correctness of an LLM oracle.
pub struct BlitzSchedule {
    candidates: Vec<Candidate>,
    graph: PreferenceGraph,
    top_k: usize,
    window_size: usize,
    pending: Option<Window>,
    seen_windows: HashSet<Vec<usize>>,
    next_id: usize,
    ranking: Option<Vec<String>>,
    tied: HashSet<String>,
    failed: Option<String>,
}

impl BlitzSchedule {
    pub fn new(
        candidates: Vec<Candidate>,
        window_size: usize,
        top_k: usize,
    ) -> Result<Self, String> {
        if window_size < 2 {
            return Err("blitz window size must be at least two".into());
        }
        let graph = PreferenceGraph::new(candidates.iter().map(|c| c.id.clone()).collect())?;
        Ok(Self {
            top_k: top_k.min(candidates.len()),
            candidates,
            graph,
            window_size,
            pending: None,
            seen_windows: HashSet::new(),
            next_id: 0,
            ranking: None,
            tied: HashSet::new(),
            failed: None,
        })
    }

    /// Return independent full windows from the untouched initial graph.
    /// Their results must be applied in this order even when executed in parallel.
    pub fn initial_cover(&self) -> Vec<Window> {
        if self.top_k == 0
            || self.next_id != 0
            || self.pending.is_some()
            || self.failed.is_some()
            || self.ranking.is_some()
        {
            return Vec::new();
        }
        let count = self.candidates.len() / self.window_size;
        if count < 2 {
            return Vec::new();
        }
        self.candidates
            .chunks_exact(self.window_size)
            .enumerate()
            .map(|(id, candidates)| Window {
                id,
                candidates: candidates.to_vec(),
            })
            .collect()
    }

    /// Choose one unresolved representative per SCC in stable reach order.
    pub fn next_window(&mut self) -> Option<Window> {
        if self.failed.is_some() || self.ranking.is_some() {
            return None;
        }
        if let Some(window) = &self.pending {
            return Some(window.clone());
        }
        let n = self.candidates.len();
        let Reachability {
            order,
            known,
            component,
        } = reachability_order(&self.graph.closure());
        if order
            .iter()
            .take(self.top_k)
            .all(|&i| known[i] == n.saturating_sub(1))
        {
            self.tied = (0..n)
                .filter(|&i| (0..n).any(|j| j != i && component[i] == component[j]))
                .map(|i| self.candidates[i].id.clone())
                .collect();
            self.ranking = Some(
                order
                    .iter()
                    .take(self.top_k)
                    .map(|&i| self.candidates[i].id.clone())
                    .collect(),
            );
            return None;
        }
        let mut used = HashSet::new();
        let choices: Vec<usize> = order
            .into_iter()
            .filter(|&i| known[i] < n.saturating_sub(1) && used.insert(component[i]))
            .take(self.window_size)
            .collect();
        let mut unordered = choices.clone();
        unordered.sort_unstable();
        if choices.len() < 2 || self.seen_windows.contains(&unordered) {
            self.failed = Some("blitz schedule cannot make further progress".into());
            return None;
        }
        let window = Window {
            id: self.next_id,
            candidates: choices
                .iter()
                .map(|&i| self.candidates[i].clone())
                .collect(),
        };
        self.pending = Some(window.clone());
        Some(window)
    }

    pub fn observe(&mut self, observation: &Observation) -> Result<(), String> {
        let window = self.pending.as_ref().ok_or("no pending window")?;
        let validation = self.graph.observe(window, observation);
        if let Err(error) = validation {
            self.failed = Some(format!("window {}: {error}", window.id));
            self.pending = None;
            return Err(error);
        }
        let mut previous: Vec<usize> = window
            .candidates
            .iter()
            .map(|c| self.graph.candidate_index(&c.id))
            .collect();
        previous.sort_unstable();
        self.seen_windows.insert(previous);
        self.pending = None;
        self.next_id += 1;
        Ok(())
    }

    pub fn result(&self) -> RerankResult {
        let complete = self.ranking.is_some() && self.failed.is_none();
        RerankResult {
            ids: self.ranking.clone().unwrap_or_else(|| {
                self.candidates
                    .iter()
                    .take(self.top_k)
                    .map(|c| c.id.clone())
                    .collect()
            }),
            provenance: if complete {
                self.ranking
                    .as_ref()
                    .unwrap()
                    .iter()
                    .map(|id| {
                        if self.tied.contains(id) {
                            Provenance::BlitzRankTie
                        } else {
                            Provenance::BlitzRankSelection
                        }
                    })
                    .collect()
            } else {
                vec![Provenance::RetrievalOrder; self.top_k]
            },
            complete,
            reason: if complete {
                None
            } else {
                Some(
                    self.failed
                        .clone()
                        .unwrap_or_else(|| "schedule incomplete".into()),
                )
            },
        }
    }
}

struct Reachability {
    order: Vec<usize>,
    known: Vec<usize>,
    component: Vec<usize>,
}

fn reachability_order(reach: &[Vec<bool>]) -> Reachability {
    let n = reach.len();
    let mut incoming = vec![0; n];
    let mut outgoing = vec![0; n];
    let mut known = vec![0; n];
    let mut component = vec![0; n];
    for i in 0..n {
        component[i] = (0..n).find(|&j| reach[i][j] && reach[j][i]).unwrap();
        for (j, row) in reach.iter().enumerate() {
            if i == j {
                continue;
            }
            if row[i] || reach[i][j] {
                known[i] += 1;
            }
            if row[i] && !reach[i][j] {
                incoming[i] += 1;
            }
            if reach[i][j] && !row[i] {
                outgoing[i] += 1;
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| (incoming[i], outgoing[i], i));
    Reachability {
        order,
        known,
        component,
    }
}
