use std::collections::HashSet;

/// Find the highest-relevance fixed-size set covering every required row.
///
/// Each `coverage` row is a required condition and each column corresponds to
/// a candidate. `token_costs` are caller-supplied per-document costs, excluding
/// any shared prompt overhead. At most 20 candidates are accepted. Equal-score
/// sets use ascending candidate bitmask order. IDs are returned in input order.
/// `Ok(None)` means no set satisfies the conditions, cardinality and budget.
pub fn select_required_coverage(
    candidates: &[(String, f64)],
    coverage: &[Vec<bool>],
    token_costs: &[u64],
    max_tokens: u64,
    k: usize,
) -> Result<Option<Vec<String>>, String> {
    complete_required_coverage(candidates, coverage, token_costs, max_tokens, k, &[])
}

/// Fill a fixed-size evidence set while retaining every pinned candidate.
/// Coverage and token limits apply to the complete set, including pinned IDs.
pub fn complete_required_coverage(
    candidates: &[(String, f64)],
    coverage: &[Vec<bool>],
    token_costs: &[u64],
    max_tokens: u64,
    k: usize,
    pinned_ids: &[String],
) -> Result<Option<Vec<String>>, String> {
    let n = candidates.len();
    if n > 20 || k > n {
        return Err("at most 20 candidates and k no greater than their count are supported".into());
    }
    let mut ids = HashSet::new();
    if candidates.iter().any(|(id, score)| {
        id.is_empty() || !ids.insert(id) || !score.is_finite() || !(0.0..=1.0).contains(score)
    }) {
        return Err("IDs must be unique and nonempty and relevance finite in [0, 1]".into());
    }
    if token_costs.len() != n || coverage.iter().any(|row| row.len() != n) {
        return Err("coverage rows and token costs must match candidates".into());
    }
    let mut pinned_mask = 0;
    for id in pinned_ids {
        let index = candidates
            .iter()
            .position(|(candidate, _)| candidate == id)
            .ok_or("pinned candidate ID is outside the candidate pool")?;
        let bit = 1_usize << index;
        if pinned_mask & bit != 0 {
            return Err("pinned candidate IDs must be unique".into());
        }
        pinned_mask |= bit;
    }
    let mut best: Option<(usize, f64)> = None;
    for mask in 0..(1_usize << n) {
        if mask & pinned_mask != pinned_mask || mask.count_ones() as usize != k {
            continue;
        }
        if coverage.iter().any(|row| {
            !row.iter()
                .enumerate()
                .any(|(i, covered)| *covered && mask & (1 << i) != 0)
        }) {
            continue;
        }
        let mut tokens = 0_u64;
        let mut score = 0.0;
        let mut valid = true;
        for (i, (_, relevance)) in candidates.iter().enumerate() {
            if mask & (1 << i) != 0 {
                match tokens.checked_add(token_costs[i]) {
                    Some(value) if value <= max_tokens => tokens = value,
                    _ => {
                        valid = false;
                        break;
                    }
                }
                score += relevance;
            }
        }
        if valid && best.as_ref().is_none_or(|(_, value)| score > *value) {
            best = Some((mask, score));
        }
    }
    Ok(best.map(|(mask, _)| {
        candidates
            .iter()
            .enumerate()
            .filter(|(i, _)| mask & (1 << i) != 0)
            .map(|(_, (id, _))| id.clone())
            .collect()
    }))
}
