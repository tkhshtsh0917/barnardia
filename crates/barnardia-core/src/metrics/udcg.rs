use std::collections::HashSet;

/// Fixed-size, position-independent UDCG: sigmoid(mean(g(u))).
///
/// Each entry is `(non_abstention_probability, relevant)` and
/// `u = p` for relevant or `u = -p` otherwise. `gamma` scales negative
/// utility. The input must be nonempty and fully annotated. Compare only
/// equal-sized selections; an empty selection needs a separate reader baseline.
pub fn udcg_fixed(items: &[(f64, bool)], gamma: f64) -> Result<f64, String> {
    if items.is_empty() {
        return Err("UDCG requires a nonempty selection".into());
    }
    if !gamma.is_finite() || gamma < 0.0 {
        return Err("gamma must be finite and nonnegative".into());
    }
    if items
        .iter()
        .any(|(p, _)| !p.is_finite() || !(0.0..=1.0).contains(p))
    {
        return Err("probabilities must be finite and in [0, 1]".into());
    }
    let mean: f64 = items
        .iter()
        .map(|(p, relevant)| if *relevant { *p } else { -gamma * p })
        .sum::<f64>()
        / items.len() as f64;
    if !mean.is_finite() {
        return Err("metric overflow".into());
    }
    let sigmoid = if mean >= 0.0 {
        1.0 / (1.0 + (-mean).exp())
    } else {
        let e = mean.exp();
        e / (1.0 + e)
    };
    Ok(sigmoid)
}

/// Select a fixed-size set maximizing position-independent UDCG, assuming
/// supplied utilities are valid independent estimates `u` in [-1, 1].
/// Equal transformed utilities retain input order. This is not a model for
/// interaction, multi-hop evidence, position effects, or a variable-size set.
pub fn select_udcg_fixed(
    utilities: &[(String, f64)],
    k: usize,
    gamma: f64,
) -> Result<Vec<String>, String> {
    if k == 0 || k > utilities.len() {
        return Err("k must be between one and the number of candidates".into());
    }
    if !gamma.is_finite() || gamma < 0.0 {
        return Err("gamma must be finite and nonnegative".into());
    }
    let mut seen = HashSet::new();
    if utilities.iter().any(|(id, utility)| {
        id.is_empty() || !seen.insert(id) || !utility.is_finite() || !(-1.0..=1.0).contains(utility)
    }) {
        return Err("IDs must be unique and nonempty and utilities finite in [-1, 1]".into());
    }
    let mut indices: Vec<usize> = (0..utilities.len()).collect();
    let gain = |u: f64| {
        let value = if u < 0.0 { gamma * u } else { u };
        if value == 0.0 {
            0.0
        } else {
            value
        }
    };
    indices.sort_by(|&a, &b| {
        gain(utilities[b].1)
            .total_cmp(&gain(utilities[a].1))
            .then(a.cmp(&b))
    });
    Ok(indices
        .into_iter()
        .take(k)
        .map(|i| utilities[i].0.clone())
        .collect())
}
