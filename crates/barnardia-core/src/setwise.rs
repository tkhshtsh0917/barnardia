use std::collections::HashSet;

use crate::{
    complete_ranking, validate_candidate_ids, Candidate, Observation, Provenance, RerankResult,
    Window,
};

/// Sequential winner tournament; each winner is removed before the next pass.
pub struct SetwiseSchedule {
    original: Vec<Candidate>,
    level: Vec<Candidate>,
    winners: Vec<Candidate>,
    selected: Vec<Candidate>,
    cursor: usize,
    window_size: usize,
    top_k: usize,
    next_id: usize,
    pending: Option<Window>,
    failed: Option<String>,
}

impl SetwiseSchedule {
    pub fn new(
        candidates: Vec<Candidate>,
        window_size: usize,
        top_k: usize,
    ) -> Result<Self, String> {
        if window_size < 2 {
            return Err("setwise window size must be at least two".into());
        }
        validate_candidate_ids(&candidates)?;
        Ok(Self {
            level: candidates.clone(),
            top_k: top_k.min(candidates.len()),
            original: candidates,
            winners: Vec::new(),
            selected: Vec::new(),
            cursor: 0,
            window_size,
            next_id: 0,
            pending: None,
            failed: None,
        })
    }

    /// Return the pending comparison, advancing automatic byes between rounds.
    pub fn next_window(&mut self) -> Option<Window> {
        if self.failed.is_some() || self.selected.len() == self.top_k {
            return None;
        }
        if let Some(window) = &self.pending {
            return Some(window.clone());
        }
        loop {
            if self.level.len() == 1 {
                self.selected.push(self.level[0].clone());
                if self.selected.len() == self.top_k {
                    return None;
                }
                self.reset_tournament();
            }
            if self.cursor == self.level.len() {
                self.level = std::mem::take(&mut self.winners);
                self.cursor = 0;
                continue;
            }
            let end = self
                .cursor
                .saturating_add(self.window_size)
                .min(self.level.len());
            if end - self.cursor == 1 {
                self.winners.push(self.level[self.cursor].clone());
                self.cursor = end;
                continue;
            }
            let window = Window {
                id: self.next_id,
                candidates: self.level[self.cursor..end].to_vec(),
            };
            self.pending = Some(window.clone());
            return Some(window);
        }
    }

    fn reset_tournament(&mut self) {
        let selected: HashSet<&str> = self.selected.iter().map(|c| c.id.as_str()).collect();
        self.level = self
            .original
            .iter()
            .filter(|c| !selected.contains(c.id.as_str()))
            .cloned()
            .collect();
        self.winners.clear();
        self.cursor = 0;
    }

    /// Validate the complete window permutation and retain its first item.
    pub fn observe(&mut self, observation: &Observation) -> Result<(), String> {
        let window = self.pending.as_ref().ok_or("no pending window")?;
        let ranking = match complete_ranking(window, observation) {
            Ok(ranking) => ranking,
            Err(error) => {
                self.failed = Some(format!("window {}: {error}", window.id));
                self.pending = None;
                return Err(error);
            }
        };
        let winner = window
            .candidates
            .iter()
            .find(|c| c.id == ranking[0])
            .unwrap()
            .clone();
        self.cursor += window.candidates.len();
        self.winners.push(winner);
        self.next_id += 1;
        self.pending = None;
        Ok(())
    }

    pub fn result(&self) -> RerankResult {
        let complete = self.failed.is_none() && self.selected.len() == self.top_k;
        let items = if complete {
            &self.selected
        } else {
            &self.original
        };
        RerankResult {
            ids: items
                .iter()
                .take(self.top_k)
                .map(|c| c.id.clone())
                .collect(),
            provenance: vec![
                if complete {
                    Provenance::SetwiseSelection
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
