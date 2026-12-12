use super::{DealSchedule, FinalOrder};
use crate::{complete_ranking, Observation, Window};

impl DealSchedule {
    /// Build the final window only after every preliminary response is complete.
    pub fn final_window(&self, results: &[Observation]) -> Result<Option<Window>, String> {
        if results.len() != self.hands.len() {
            return Err("one observation per preliminary window is required".into());
        }
        if self.hands.len() <= 1 {
            return Ok(None);
        }
        let original_ranks: std::collections::HashMap<&str, usize> = self
            .candidates
            .iter()
            .enumerate()
            .map(|(i, candidate)| (candidate.id.as_str(), i))
            .collect();
        let mut finalists = Vec::new();
        for (hand, result) in self.hands.iter().zip(results) {
            let ranking = complete_ranking(hand, result)
                .map_err(|error| format!("preliminary window {}: {error}", hand.id))?;
            for (place, id) in ranking.iter().take(self.quota).enumerate() {
                let candidate = hand.candidates.iter().find(|c| &c.id == id).unwrap();
                finalists.push((
                    place,
                    original_ranks[candidate.id.as_str()],
                    candidate.clone(),
                ));
            }
        }
        if self.final_order == FinalOrder::ByPlace {
            finalists.sort_by_key(|(place, rank, _)| (*place, *rank));
        }
        let candidates = finalists
            .into_iter()
            .map(|(_, _, candidate)| candidate)
            .collect();
        Ok(Some(Window {
            id: self.hands.len(),
            candidates,
        }))
    }

    /// Construct a comparison window from the final top-k and each hand's
    /// first eliminated candidate, then fill from the remaining finalists.
    /// The input observations must be complete. The returned window is absent
    /// when there was no preliminary elimination stage.
    pub fn repair_window(
        &self,
        preliminary: &[Observation],
        final_result: &Observation,
        window_size: usize,
    ) -> Result<Option<Window>, String> {
        let Some(final_window) = self.final_window(preliminary)? else {
            return Ok(None);
        };
        let final_ids = complete_ranking(&final_window, final_result)?;
        let mut ids: Vec<String> = final_ids.iter().take(self.top_k).cloned().collect();
        if self.repair_min_replacements.is_some_and(|minimum| {
            let replacements = final_window
                .candidates
                .iter()
                .take(self.top_k)
                .filter(|candidate| !ids.contains(&candidate.id))
                .count();
            replacements < minimum
        }) {
            return Ok(None);
        }
        for (hand, result) in self.hands.iter().zip(preliminary) {
            let ranking = complete_ranking(hand, result)?;
            if let Some(id) = ranking.get(self.quota) {
                ids.push(id.clone());
            }
        }
        if ids.len() > window_size {
            return Err("repair window cannot fit top-k and hand runners-up".into());
        }
        for id in final_ids.iter().skip(self.top_k) {
            if ids.len() == window_size {
                break;
            }
            ids.push(id.clone());
        }
        let candidates = ids
            .iter()
            .map(|id| {
                self.candidates
                    .iter()
                    .find(|candidate| candidate.id == *id)
                    .expect("validated candidate ID")
                    .clone()
            })
            .collect();
        Ok(Some(Window {
            id: self.hands.len() + 1,
            candidates,
        }))
    }
}
