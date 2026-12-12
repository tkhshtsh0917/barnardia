use std::collections::{HashMap, HashSet};

/// Linear-gain nDCG@k, with IDCG computed from all supplied qrels.
///
/// Unjudged ranked IDs receive zero gain. Returns `None` when all qrels have
/// zero gain, for which nDCG is undefined. Duplicate IDs and negative or
/// non-finite labels are errors.
pub fn ndcg_at_k(
    ranking: &[String],
    qrels: &[(String, f64)],
    k: usize,
) -> Result<Option<f64>, String> {
    if k == 0 {
        return Err("k must be positive".into());
    }
    let mut grades = HashMap::new();
    for (id, gain) in qrels {
        if id.is_empty()
            || !gain.is_finite()
            || *gain < 0.0
            || grades.insert(id.as_str(), *gain).is_some()
        {
            return Err("qrels must have unique nonempty IDs and finite nonnegative gains".into());
        }
    }
    let mut seen = HashSet::new();
    if ranking.iter().any(|id| id.is_empty() || !seen.insert(id)) {
        return Err("ranking must have unique nonempty IDs".into());
    }
    let discount = |index: usize| ((index + 2) as f64).log2();
    let dcg: f64 = ranking
        .iter()
        .take(k)
        .enumerate()
        .map(|(i, id)| grades.get(id.as_str()).copied().unwrap_or(0.0) / discount(i))
        .sum();
    let mut ideal: Vec<f64> = grades.values().copied().collect();
    ideal.sort_by(|a, b| b.total_cmp(a));
    let idcg: f64 = ideal
        .iter()
        .take(k)
        .enumerate()
        .map(|(i, gain)| gain / discount(i))
        .sum();
    if idcg == 0.0 {
        return Ok(None);
    }
    if !dcg.is_finite() || !idcg.is_finite() {
        return Err("metric overflow".into());
    }
    Ok(Some(dcg / idcg))
}
