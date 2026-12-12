use crate::{
    complete_ranking, validate_candidate_ids, Candidate, Observation, Provenance, RerankResult,
    Window,
};

/// Sliding-window reranking, applied from the tail towards the head.
pub struct SlidingSchedule {
    original: Vec<Candidate>,
    candidates: Vec<Candidate>,
    window_size: usize,
    stride: usize,
    top_k: usize,
    end: usize,
    next_id: usize,
    failed: Option<String>,
}

impl SlidingSchedule {
    /// Construct a schedule with overlapping windows.
    pub fn new(
        candidates: Vec<Candidate>,
        window_size: usize,
        stride: usize,
        top_k: usize,
    ) -> Result<Self, String> {
        if window_size == 0 || stride == 0 || stride > window_size {
            return Err("stride must be between 1 and window size".into());
        }
        validate_candidate_ids(&candidates)?;
        let end = candidates.len();
        let top_k = top_k.min(end);
        Ok(Self {
            original: candidates.clone(),
            candidates,
            window_size,
            stride,
            top_k,
            end,
            next_id: 0,
            failed: None,
        })
    }

    /// Return the next window, or None after completion or failure.
    pub fn next_window(&self) -> Option<Window> {
        if self.top_k == 0 || self.end == 0 || self.failed.is_some() {
            return None;
        }
        let start = self.end.saturating_sub(self.window_size);
        Some(Window {
            id: self.next_id,
            candidates: self.candidates[start..self.end].to_vec(),
        })
    }

    /// Apply a complete observation for the current window.
    pub fn observe(&mut self, observation: &Observation) -> Result<(), String> {
        let window = self.next_window().ok_or("no pending window")?;
        let ranking = match complete_ranking(&window, observation) {
            Ok(ranking) => ranking,
            Err(error) => {
                self.failed = Some(format!("window {}: {error}", window.id));
                return Err(error);
            }
        };
        let start = self.end.saturating_sub(self.window_size);
        let ordered: Vec<Candidate> = ranking
            .iter()
            .map(|id| {
                window
                    .candidates
                    .iter()
                    .find(|c| &c.id == id)
                    .unwrap()
                    .clone()
            })
            .collect();
        self.candidates[start..self.end].clone_from_slice(&ordered);
        self.next_id += 1;
        self.end = if start == 0 {
            0
        } else {
            self.end.saturating_sub(self.stride)
        };
        Ok(())
    }

    /// Return the current prefix, marking an incomplete schedule explicitly.
    pub fn result(&self) -> RerankResult {
        let complete = self.top_k == 0 || (self.end == 0 && self.failed.is_none());
        RerankResult {
            ids: if complete {
                &self.candidates
            } else {
                &self.original
            }
            .iter()
            .take(self.top_k)
            .map(|c| c.id.clone())
            .collect(),
            provenance: vec![
                if complete {
                    Provenance::FinalWindow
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
