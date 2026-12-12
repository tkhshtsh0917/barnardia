use std::collections::HashSet;

use super::DealSchedule;
use crate::{complete_ranking, Observation, Provenance, RerankResult, Window};

impl DealSchedule {
    /// Finish a repair window, preserving the previous result on failure.
    pub fn finish_repair(
        &self,
        window: &Window,
        observation: &Observation,
        previous: &RerankResult,
    ) -> RerankResult {
        match complete_ranking(window, observation) {
            Ok(ids) if ids.len() >= self.top_k => RerankResult {
                ids: ids[..self.top_k].to_vec(),
                provenance: vec![Provenance::RepairWindow; self.top_k],
                complete: true,
                reason: None,
            },
            _ => RerankResult {
                complete: false,
                reason: Some("repair window failed; previous ranking retained".into()),
                ..previous.clone()
            },
        }
    }

    /// Finish from the preliminary observations and the final observation.
    ///
    /// For one window, the preliminary observation is the final ranking. For
    /// multiple windows, all preliminary observations must validate before the
    /// final observation is accepted. Invalid or failed observations preserve
    /// their reason in a retrieval-order fallback.
    pub fn finish(
        &self,
        preliminary: &[Observation],
        final_result: Option<&Observation>,
    ) -> RerankResult {
        if self.top_k == 0 {
            return RerankResult {
                ids: Vec::new(),
                provenance: Vec::new(),
                complete: true,
                reason: None,
            };
        }
        let final_window = match self.final_window(preliminary) {
            Ok(window) => window,
            Err(reason) => return self.fallback(reason),
        };
        let (window, observation) = match final_window.as_ref() {
            Some(window) => (window, final_result),
            None => (&self.hands[0], preliminary.first()),
        };
        let ranked = match observation {
            Some(result) => complete_ranking(window, result),
            None => Err("final ranking unavailable".into()),
        };
        match ranked {
            Ok(ids) if ids.len() >= self.top_k => RerankResult {
                ids: ids[..self.top_k].to_vec(),
                provenance: vec![Provenance::FinalWindow; self.top_k],
                complete: true,
                reason: None,
            },
            Ok(_) => self.fallback("ranking window has too few candidates".into()),
            Err(reason) => self.fallback(reason),
        }
    }

    /// For a partial final observation, retain its valid observed IDs and
    /// fill only from final-window candidates in original retrieval order.
    /// Preliminary windows must still be complete. The result stays incomplete.
    pub fn finish_best_effort(
        &self,
        preliminary: &[Observation],
        final_result: Option<&Observation>,
    ) -> RerankResult {
        let fallback = || self.finish(preliminary, final_result);
        if self.top_k == 0 {
            return fallback();
        }
        let final_window = match self.final_window(preliminary) {
            Ok(window) => window,
            Err(_) => return fallback(),
        };
        let (window, observation) = match final_window.as_ref() {
            Some(window) => (window, final_result),
            None => (&self.hands[0], preliminary.first()),
        };
        let Some(Observation::Partial(observed)) = observation else {
            return fallback();
        };
        let allowed: HashSet<&str> = window.candidates.iter().map(|c| c.id.as_str()).collect();
        let mut seen = HashSet::new();
        if observed.is_empty()
            || observed
                .iter()
                .any(|id| !allowed.contains(id.as_str()) || !seen.insert(id.as_str()))
        {
            return fallback();
        }
        let mut ids: Vec<String> = observed.iter().take(self.top_k).cloned().collect();
        let mut provenance = vec![Provenance::PartialWindow; ids.len()];
        for candidate in &self.candidates {
            if ids.len() == self.top_k {
                break;
            }
            if allowed.contains(candidate.id.as_str()) && !seen.contains(candidate.id.as_str()) {
                ids.push(candidate.id.clone());
                provenance.push(Provenance::RetrievalOrder);
            }
        }
        RerankResult {
            ids,
            provenance,
            complete: false,
            reason: Some("partial ranking supplemented in retrieval order".into()),
        }
    }

    fn fallback(&self, reason: String) -> RerankResult {
        RerankResult {
            ids: self
                .candidates
                .iter()
                .take(self.top_k)
                .map(|c| c.id.clone())
                .collect(),
            provenance: vec![Provenance::RetrievalOrder; self.top_k],
            complete: false,
            reason: Some(reason),
        }
    }
}
