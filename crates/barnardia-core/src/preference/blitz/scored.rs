//! Resolve inconsistent local orderings using observed score gaps.

use std::collections::{HashMap, HashSet};

use super::{BlitzSchedule, Candidate, Observation, RerankResult, Window};

/// Scored Blitz windows. Scores are aligned with the pending window, not retrieval order.
pub struct ScoredBlitz {
    plan: BlitzSchedule,
    gaps: HashMap<(usize, usize), f64>,
    margin: f64,
}

impl ScoredBlitz {
    pub fn new(
        candidates: Vec<Candidate>,
        width: usize,
        k: usize,
        margin: f64,
    ) -> Result<Self, String> {
        if margin.is_nan() || margin < 0.0 {
            return Err("expected a nonnegative cycle margin".into());
        }

        Ok(Self {
            plan: BlitzSchedule::new(candidates, width, k)?,
            gaps: HashMap::new(),
            margin,
        })
    }

    pub fn next_window(&mut self) -> Option<Window> {
        self.plan.next_window()
    }

    pub fn result(&self) -> RerankResult {
        self.plan.result()
    }

    /// Accept one probability per item. Invalid scores leave the window pending.
    pub fn observe(&mut self, scores: &[f64]) -> Result<(), String> {
        let window = self.plan.pending.as_ref().ok_or("no pending window")?;
        if scores.len() != window.candidates.len()
            || !scores.iter().all(|x| (0.0..=1.0).contains(x))
        {
            return Err("expected one probability per candidate".into());
        }

        let mut order: Vec<_> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
        let ids: Vec<_> = order
            .iter()
            .map(|&i| window.candidates[i].id.clone())
            .collect();
        let indices: Vec<_> = ids
            .iter()
            .map(|id| self.plan.graph.candidate_index(id))
            .collect();
        self.plan.observe(&Observation::Complete(ids))?;

        if self.margin.is_finite() {
            for (i, &winner) in indices.iter().enumerate() {
                for j in i + 1..indices.len() {
                    let gap = scores[order[i]] - scores[order[j]];
                    let best = self.gaps.entry((winner, indices[j])).or_default();
                    *best = best.max(gap);
                }
            }
            self.plan.graph.edges = resolve(&self.gaps, self.margin, self.plan.candidates.len());
        }
        Ok(())
    }
}

fn resolve(gaps: &HashMap<(usize, usize), f64>, margin: f64, n: usize) -> HashSet<(usize, usize)> {
    let mut edges: Vec<_> = gaps.iter().map(|(&pair, &gap)| (pair, gap)).collect();
    edges.sort_unstable_by(|(a, x), (b, y)| y.total_cmp(x).then(a.cmp(b)));

    let mut accepted = vec![Vec::new(); n];
    let mut result = HashSet::new();
    for ((u, v), gap) in edges {
        if !stronger_path(&accepted, v, u, gap, margin) {
            accepted[u].push((v, gap));
            result.insert((u, v));
        }
    }
    result
}

// A reverse path beats the proposed edge iff every hop beats it by more than the margin.
fn stronger_path(
    edges: &[Vec<(usize, f64)>],
    from: usize,
    to: usize,
    gap: f64,
    margin: f64,
) -> bool {
    let mut seen = vec![false; edges.len()];
    let mut stack = vec![from];
    seen[from] = true;
    while let Some(node) = stack.pop() {
        for &(next, weight) in &edges[node] {
            if weight - gap <= margin || seen[next] {
                continue;
            }
            if next == to {
                return true;
            }
            seen[next] = true;
            stack.push(next);
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserve_equal_margin_and_rebuild_from_all_observations() {
        let mut gaps = HashMap::from([((0, 1), 0.75), ((1, 2), 0.5), ((2, 0), 0.25)]);
        assert_eq!(resolve(&gaps, 0.25, 3).len(), 3);
        assert_eq!(resolve(&gaps, 0.24, 3), HashSet::from([(0, 1), (1, 2)]));

        gaps.insert((2, 0), 1.0);
        assert_eq!(resolve(&gaps, 0.0, 3), HashSet::from([(0, 1), (2, 0)]));
    }

    #[test]
    fn keep_weak_reverse_paths_and_equal_cycles() {
        let gaps = HashMap::from([((0, 1), 0.4), ((1, 2), 0.4), ((2, 0), 0.4), ((3, 0), 0.0)]);
        assert_eq!(resolve(&gaps, 0.0, 4).len(), 4);
    }
}
