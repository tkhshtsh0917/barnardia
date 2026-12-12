use std::collections::HashSet;

/// Greedily maximize a monotone facility-location objective at fixed size.
///
/// `coverage[r][j]` is how well candidate `j` covers reference item `r`;
/// each coverage, reference weight and relevance is finite in `[0, 1]`.
/// The objective for a set S is `tradeoff * sum(relevance[j]) +
/// (1 - tradeoff) / m * sum(weight[r] * max(coverage[r][j] for j in S))`,
/// with zero coverage when there are no references or S is empty. The `m`
/// reference count normalizes only the coverage component. Ties use input
/// order and exactly `k` unique IDs are returned. The matrix may be rectangular
/// or asymmetric: reference items need not be selectable candidates.
///
/// In exact arithmetic this objective is normalized, nonnegative, monotone,
/// and submodular, so cardinality-constrained greedy has the standard
/// `1 - 1/e` lower bound relative to the optimal value of this objective.
/// Floating-point error, noisy scores and downstream task quality are not
/// covered by that guarantee. This does not model complementary evidence.
pub fn select_facility_location(
    candidates: &[(String, f64)],
    coverage: &[Vec<f64>],
    reference_weights: &[f64],
    k: usize,
    tradeoff: f64,
) -> Result<Vec<String>, String> {
    let n = candidates.len();
    if k > n {
        return Err("k cannot exceed the number of candidates".into());
    }
    if !tradeoff.is_finite() || !(0.0..=1.0).contains(&tradeoff) {
        return Err("tradeoff must be finite and in [0, 1]".into());
    }
    let mut ids = HashSet::new();
    if candidates.iter().any(|(id, value)| {
        id.is_empty() || !ids.insert(id) || !value.is_finite() || !(0.0..=1.0).contains(value)
    }) {
        return Err("IDs must be unique and nonempty and relevance finite in [0, 1]".into());
    }
    if coverage.len() != reference_weights.len() || coverage.iter().any(|row| row.len() != n) {
        return Err("coverage must have one row per reference and one column per candidate".into());
    }
    if reference_weights
        .iter()
        .any(|w| !w.is_finite() || !(0.0..=1.0).contains(w))
        || coverage
            .iter()
            .flatten()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
    {
        return Err("reference weights and coverage must be finite and in [0, 1]".into());
    }
    let mut selected = vec![false; n];
    let mut covered = vec![0.0_f64; coverage.len()];
    let mut result = Vec::with_capacity(k);
    for _ in 0..k {
        let mut best: Option<(usize, f64)> = None;
        for (i, (_, relevance)) in candidates.iter().enumerate() {
            if selected[i] {
                continue;
            }
            let mut gain = 0.0;
            for (r, row) in coverage.iter().enumerate() {
                gain +=
                    reference_weights[r] * (row[i] - covered[r]).max(0.0) / coverage.len() as f64;
            }
            let value = tradeoff * relevance + (1.0 - tradeoff) * gain;
            if best.as_ref().is_none_or(|(_, current)| value > *current) {
                best = Some((i, value));
            }
        }
        let index = best.expect("k is bounded by the candidate count").0;
        selected[index] = true;
        result.push(candidates[index].0.clone());
        for (r, row) in coverage.iter().enumerate() {
            covered[r] = covered[r].max(row[index]);
        }
    }
    Ok(result)
}
