use std::collections::{HashMap, HashSet};

/// Result of intent-aware alpha-nDCG with an explicit ideal-ranking method.
#[derive(Clone, Debug, PartialEq)]
pub struct AlphaNdcg {
    pub alpha_dcg: f64,
    pub ideal_alpha_dcg: f64,
    pub score: Option<f64>,
    /// False means the denominator is a greedy approximation, not a bound.
    pub exact_ideal: bool,
}

/// Binary-intent alpha-nDCG@k with either an exact or greedy ideal ranking.
///
/// Each qrel is `(document ID, binary intent labels)` in a common intent order;
/// qrels outside the returned ranking remain eligible for the ideal. Unjudged
/// ranked documents have zero gain. Ideal ties in greedy mode use qrel order.
/// For exact normalization at most 16 judged documents are accepted to bound
/// exponential time and memory. Zero ideal gain yields an undefined score.
/// Greedy normalization may produce a score above one; it is not clipped.
pub fn alpha_ndcg_at_k(
    ranking: &[String],
    qrels: &[(String, Vec<bool>)],
    k: usize,
    alpha: f64,
    exact_ideal: bool,
) -> Result<AlphaNdcg, String> {
    if k == 0 {
        return Err("k must be positive".into());
    }
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err("alpha must be finite and in [0, 1]".into());
    }
    if exact_ideal && qrels.len() > 16 {
        return Err("exact alpha-nDCG ideal is limited to 16 judged documents".into());
    }
    let intents = qrels.first().map_or(0, |(_, labels)| labels.len());
    let mut labels = HashMap::new();
    for (id, values) in qrels {
        if id.is_empty() || values.len() != intents || labels.insert(id.as_str(), values).is_some()
        {
            return Err(
                "qrels must have unique nonempty IDs and equally sized intent labels".into(),
            );
        }
    }
    let mut seen = HashSet::new();
    if ranking.iter().any(|id| id.is_empty() || !seen.insert(id)) {
        return Err("ranking must have unique nonempty IDs".into());
    }
    let gain = |values: &[bool], counts: &[usize]| -> f64 {
        values
            .iter()
            .zip(counts)
            .filter(|(relevant, _)| **relevant)
            .map(|(_, count)| (1.0 - alpha).powf(*count as f64))
            .sum()
    };
    let mut counts = vec![0; intents];
    let mut actual = 0.0;
    for (position, id) in ranking.iter().take(k).enumerate() {
        if let Some(values) = labels.get(id.as_str()) {
            actual += gain(values, &counts) / ((position + 2) as f64).log2();
            for (count, relevant) in counts.iter_mut().zip(values.iter()) {
                *count += usize::from(*relevant);
            }
        }
    }
    let ideal = if exact_ideal {
        exact_ideal_dcg(qrels, k, intents, gain)
    } else {
        greedy_ideal_dcg(qrels, k, intents, gain)
    };
    if !actual.is_finite() || !ideal.is_finite() {
        return Err("metric overflow".into());
    }
    Ok(AlphaNdcg {
        alpha_dcg: actual,
        ideal_alpha_dcg: ideal,
        score: (ideal > 0.0).then_some(actual / ideal),
        exact_ideal,
    })
}

fn exact_ideal_dcg(
    qrels: &[(String, Vec<bool>)],
    k: usize,
    intents: usize,
    gain: impl Fn(&[bool], &[usize]) -> f64,
) -> f64 {
    let n = qrels.len();
    let mut dp = vec![f64::NEG_INFINITY; 1 << n];
    dp[0] = 0.0;
    let mut best = 0.0_f64;
    for mask in 0..(1_usize << n) {
        let position = mask.count_ones() as usize;
        if position >= k || !dp[mask].is_finite() {
            continue;
        }
        let mut counts = vec![0_usize; intents];
        for (i, (_, values)) in qrels.iter().enumerate() {
            if mask & (1 << i) != 0 {
                for (count, relevant) in counts.iter_mut().zip(values) {
                    *count += usize::from(*relevant);
                }
            }
        }
        for (i, (_, values)) in qrels.iter().enumerate() {
            if mask & (1 << i) == 0 {
                let next = mask | (1 << i);
                let value = dp[mask] + gain(values, &counts) / ((position + 2) as f64).log2();
                dp[next] = dp[next].max(value);
                best = best.max(value);
            }
        }
    }
    best
}

fn greedy_ideal_dcg(
    qrels: &[(String, Vec<bool>)],
    k: usize,
    intents: usize,
    gain: impl Fn(&[bool], &[usize]) -> f64,
) -> f64 {
    let mut chosen = vec![false; qrels.len()];
    let mut counts = vec![0_usize; intents];
    let mut total = 0.0;
    for position in 0..k.min(qrels.len()) {
        let mut best: Option<(usize, f64)> = None;
        for (i, (_, values)) in qrels.iter().enumerate() {
            if !chosen[i] {
                let value = gain(values, &counts);
                if best.as_ref().is_none_or(|(_, current)| value > *current) {
                    best = Some((i, value));
                }
            }
        }
        let (i, value) = best.expect("remaining qrel exists");
        chosen[i] = true;
        total += value / ((position + 2) as f64).log2();
        for (count, relevant) in counts.iter_mut().zip(&qrels[i].1) {
            *count += usize::from(*relevant);
        }
    }
    total
}
