use std::collections::HashSet;

/// Greedy xQuAD with relevance and intent-specific relevance probabilities.
///
/// `intent_probabilities` sum to one within 1e-6. Each row of `coverage`
/// corresponds to an intent and each column to a candidate. The novelty term
/// assumes conditional independence of selected documents for each intent.
/// Exactly `k` IDs are returned, with input order breaking ties.
pub fn select_xquad(
    candidates: &[(String, f64)],
    coverage: &[Vec<f64>],
    intent_probabilities: &[f64],
    k: usize,
    lambda: f64,
) -> Result<Vec<String>, String> {
    if k > candidates.len() || !lambda.is_finite() || !(0.0..=1.0).contains(&lambda) {
        return Err("invalid k or lambda".into());
    }
    let mut seen = HashSet::new();
    if candidates.iter().any(|(id, value)| {
        id.is_empty() || !seen.insert(id) || !value.is_finite() || !(0.0..=1.0).contains(value)
    }) {
        return Err("candidate IDs must be unique and scores finite in [0, 1]".into());
    }
    if intent_probabilities.is_empty()
        || coverage.len() != intent_probabilities.len()
        || coverage.iter().any(|row| row.len() != candidates.len())
        || intent_probabilities
            .iter()
            .chain(coverage.iter().flatten())
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        || (intent_probabilities.iter().sum::<f64>() - 1.0).abs() > 1e-6
    {
        return Err(
            "intent probabilities and coverage must be valid and dimensions must match".into(),
        );
    }
    let mut remaining = vec![1.0; coverage.len()];
    let mut selected = vec![false; candidates.len()];
    let mut result = Vec::with_capacity(k);
    for _ in 0..k {
        let mut best: Option<(usize, f64)> = None;
        for (i, (_, relevance)) in candidates.iter().enumerate() {
            if selected[i] {
                continue;
            }
            let novelty: f64 = coverage
                .iter()
                .zip(intent_probabilities)
                .zip(&remaining)
                .map(|((row, probability), residual)| probability * row[i] * residual)
                .sum();
            let score = (1.0 - lambda) * relevance + lambda * novelty;
            if best.as_ref().is_none_or(|(_, value)| score > *value) {
                best = Some((i, score));
            }
        }
        let index = best.expect("k is bounded by candidate count").0;
        selected[index] = true;
        result.push(candidates[index].0.clone());
        for (residual, row) in remaining.iter_mut().zip(coverage) {
            *residual *= 1.0 - row[index];
        }
    }
    Ok(result)
}
