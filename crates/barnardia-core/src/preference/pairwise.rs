use super::PreferenceGraph;
use crate::{Candidate, Observation, Provenance, RerankResult, Window};

/// Deterministic pairwise graph baseline, not the BlitzRank algorithm.
pub struct GraphSchedule {
    candidates: Vec<Candidate>,
    graph: PreferenceGraph,
    top_k: usize,
    pending: Option<Window>,
    next_id: usize,
    ranking: Option<Vec<String>>,
    failed: Option<String>,
}

impl GraphSchedule {
    pub fn new(candidates: Vec<Candidate>, top_k: usize) -> Result<Self, String> {
        let graph = PreferenceGraph::new(candidates.iter().map(|c| c.id.clone()).collect())?;
        Ok(Self {
            top_k: top_k.min(candidates.len()),
            candidates,
            graph,
            pending: None,
            next_id: 0,
            ranking: None,
            failed: None,
        })
    }

    /// Choose two incomparable candidates at the earliest unresolved layer.
    pub fn next_window(&mut self) -> Option<Window> {
        if self.failed.is_some() || self.ranking.is_some() {
            return None;
        }
        if let Some(window) = &self.pending {
            return Some(window.clone());
        }
        let mut prefix = Vec::new();
        for layer in self.graph.layers() {
            if prefix.len() >= self.top_k {
                break;
            }
            if layer
                .components
                .iter()
                .any(|component| component.len() != 1)
            {
                self.failed = Some("comparison graph contains an unresolved cycle".into());
                return None;
            }
            if layer.components.len() > 1 {
                let ids = [&layer.components[0][0], &layer.components[1][0]];
                let candidates = ids
                    .iter()
                    .map(|id| {
                        self.candidates
                            .iter()
                            .find(|candidate| candidate.id.as_str() == id.as_str())
                            .unwrap()
                            .clone()
                    })
                    .collect();
                let window = Window {
                    id: self.next_id,
                    candidates,
                };
                self.pending = Some(window.clone());
                return Some(window);
            }
            prefix.push(layer.components[0][0].clone());
        }
        self.ranking = Some(prefix.into_iter().take(self.top_k).collect());
        None
    }

    pub fn observe(&mut self, observation: &Observation) -> Result<(), String> {
        let window = self.pending.as_ref().ok_or("no pending window")?;
        if let Err(error) = self.graph.observe(window, observation) {
            self.failed = Some(format!("window {}: {error}", window.id));
            self.pending = None;
            return Err(error);
        }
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
            provenance: vec![
                if complete {
                    Provenance::GraphSelection
                } else {
                    Provenance::RetrievalOrder
                };
                self.top_k
            ],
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
