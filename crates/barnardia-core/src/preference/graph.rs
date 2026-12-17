use std::collections::{HashMap, HashSet};

use crate::{complete_ranking, Observation, Window};

/// Each layer contains incomparable strongly connected components. Components
/// with multiple IDs represent observed cycles, not ties or resolved rankings.
#[derive(Debug, PartialEq, Eq)]
pub struct GraphLayer {
    pub components: Vec<Vec<String>>,
}

/// Pairwise evidence from complete observations. Partial or failed observations
/// never contribute edges. Node order is the original retrieval order.
pub struct PreferenceGraph {
    ids: Vec<String>,
    indices: HashMap<String, usize>,
    pub(super) edges: HashSet<(usize, usize)>,
}

impl PreferenceGraph {
    pub fn new(ids: Vec<String>) -> Result<Self, String> {
        let mut indices = HashMap::new();
        for (i, id) in ids.iter().enumerate() {
            if id.is_empty() || indices.insert(id.clone(), i).is_some() {
                return Err("graph IDs must be nonempty and unique".into());
            }
        }
        Ok(Self {
            ids,
            indices,
            edges: HashSet::new(),
        })
    }

    /// Add the ordered pairs directly implied by a complete local permutation.
    pub fn observe(&mut self, window: &Window, observation: &Observation) -> Result<(), String> {
        let ranking = complete_ranking(window, observation)?;
        let indices: Vec<usize> = ranking
            .iter()
            .map(|id| {
                self.indices
                    .get(id)
                    .copied()
                    .ok_or("window contains an unknown graph ID")
            })
            .collect::<Result<_, _>>()?;
        for (i, &winner) in indices.iter().enumerate() {
            for &loser in &indices[i + 1..] {
                self.edges.insert((winner, loser));
            }
        }
        Ok(())
    }

    pub(super) fn candidate_index(&self, id: &str) -> usize {
        self.indices[id]
    }

    pub(super) fn closure(&self) -> Vec<Vec<bool>> {
        let n = self.ids.len();
        let words = n.div_ceil(64);
        let mut bits = vec![vec![0_u64; words]; n];
        for (i, row) in bits.iter_mut().enumerate() {
            row[i / 64] |= 1_u64 << (i % 64);
        }
        for &(a, b) in &self.edges {
            bits[a][b / 64] |= 1_u64 << (b % 64);
        }
        for k in 0..n {
            let via = bits[k].clone();
            for row in &mut bits {
                if (row[k / 64] & (1_u64 << (k % 64))) != 0 {
                    for (cell, &value) in row.iter_mut().zip(&via) {
                        *cell |= value;
                    }
                }
            }
        }
        bits.iter()
            .map(|row| {
                (0..n)
                    .map(|j| (row[j / 64] & (1_u64 << (j % 64))) != 0)
                    .collect()
            })
            .collect()
    }

    /// Return SCC-condensed topological layers in stable original-ID order.
    /// The implementation uses O(n²) space; SCC layering may take O(n³) time.
    pub fn layers(&self) -> Vec<GraphLayer> {
        let n = self.ids.len();
        let reach = self.closure();
        let mut assigned = vec![false; n];
        let mut components = Vec::<Vec<usize>>::new();
        for i in 0..n {
            if assigned[i] {
                continue;
            }
            let component: Vec<usize> = (i..n)
                .filter(|&j| !assigned[j] && reach[i][j] && reach[j][i])
                .collect();
            for &j in &component {
                assigned[j] = true;
            }
            components.push(component);
        }
        let mut remaining: HashSet<usize> = (0..components.len()).collect();
        let mut layers = Vec::new();
        while !remaining.is_empty() {
            let ready: Vec<usize> = (0..components.len())
                .filter(|&b| {
                    remaining.contains(&b)
                        && !(0..components.len()).any(|a| {
                            a != b
                                && remaining.contains(&a)
                                && reach[components[a][0]][components[b][0]]
                        })
                })
                .collect();
            debug_assert!(!ready.is_empty());
            for &c in &ready {
                remaining.remove(&c);
            }
            layers.push(GraphLayer {
                components: ready
                    .iter()
                    .map(|&c| components[c].iter().map(|&i| self.ids[i].clone()).collect())
                    .collect(),
            });
        }
        layers
    }
}
