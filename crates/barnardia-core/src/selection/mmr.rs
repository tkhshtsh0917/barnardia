use std::collections::HashSet;

/// Greedy maximal marginal relevance with a fixed output size.
///
/// `candidates` contains unique IDs and caller-supplied relevance scores in
/// `[0, 1]` in retrieval order. `similarities` is a square symmetric matrix in
/// the same order, with entries in `[0, 1]`. At each step, choose the candidate
/// maximizing `lambda * relevance - (1 - lambda) * max_similarity_to_selected`;
/// the redundancy term is zero for the first selection. Ties retain input order.
/// The result contains exactly `k` IDs, including when all scores are zero.
///
/// This algorithm does not estimate relevance or similarity, provide a
/// multi-hop coverage guarantee, or optimize UDCG. Scores must be comparable
/// within this query; `lambda` must be selected independently of test data.
pub fn select_mmr(
    candidates: &[(String, f64)],
    similarities: &[Vec<f64>],
    k: usize,
    lambda: f64,
) -> Result<Vec<String>, String> {
    let n = candidates.len();
    if k > n {
        return Err("k cannot exceed the number of candidates".into());
    }
    if !lambda.is_finite() || !(0.0..=1.0).contains(&lambda) {
        return Err("lambda must be finite and in [0, 1]".into());
    }
    let mut seen = HashSet::new();
    if candidates.iter().any(|(id, score)| {
        id.is_empty() || !seen.insert(id) || !score.is_finite() || !(0.0..=1.0).contains(score)
    }) {
        return Err("IDs must be unique and nonempty and relevance finite in [0, 1]".into());
    }
    if similarities.len() != n || similarities.iter().any(|row| row.len() != n) {
        return Err("similarities must be a square matrix matching candidates".into());
    }
    for (i, row) in similarities.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err("similarities must be finite and in [0, 1]".into());
            }
            if value != similarities[j][i] {
                return Err("similarities must be symmetric".into());
            }
        }
    }
    let mut selected = vec![false; n];
    let mut redundancy = vec![0.0_f64; n];
    let mut result = Vec::with_capacity(k);
    for _ in 0..k {
        let mut best: Option<(usize, f64)> = None;
        for i in 0..n {
            if !selected[i] {
                let score = lambda * candidates[i].1 - (1.0 - lambda) * redundancy[i];
                if best.as_ref().is_none_or(|(_, value)| score > *value) {
                    best = Some((i, score));
                }
            }
        }
        let index = best.expect("k is bounded by the candidate count").0;
        selected[index] = true;
        result.push(candidates[index].0.clone());
        for i in 0..n {
            redundancy[i] = redundancy[i].max(similarities[i][index]);
        }
    }
    Ok(result)
}
