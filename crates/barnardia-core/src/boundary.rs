//! Reconsider a bounded range of preliminary ranks before final scoring.

/// Protect a prefix and rescore the remaining contenders up to a fixed depth.
#[derive(Debug, Clone, Copy)]
pub struct Boundary {
    pub protected: usize,
    pub depth: usize,
    pub weight: f64,
    pub bonus: f64,
}

impl Boundary {
    /// Return candidate indices. Input order supplies the retrieval ranks.
    /// Exact ties in the second sort retain the original preliminary order.
    pub fn order(
        self,
        scores: &[f64],
        shortlist: usize,
        retrieval_weight: f64,
    ) -> Result<Vec<usize>, &'static str> {
        if self.protected >= shortlist || self.depth <= shortlist {
            return Err("expected protected < shortlist < depth");
        }
        if [retrieval_weight, self.weight, self.bonus]
            .iter()
            .any(|x| !x.is_finite() || *x < 0.0)
        {
            return Err("weights must be finite and nonnegative");
        }

        let mut entries = Vec::with_capacity(scores.len());
        for (i, score) in scores.iter().enumerate() {
            let rank = ((i + 1) as f64).log2();
            let adjusted = score - retrieval_weight * rank;
            if !adjusted.is_finite() {
                return Err("invalid preliminary score");
            }
            entries.push((i, adjusted, rank));
        }
        entries.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        if scores.len() > shortlist {
            let band = &mut entries[self.protected..self.depth.min(scores.len())];
            for (offset, (i, score, rank)) in band.iter_mut().enumerate() {
                *score = scores[*i] - self.weight * *rank;
                if offset < shortlist - self.protected {
                    *score += self.bonus;
                }
                if !score.is_finite() {
                    return Err("invalid boundary score");
                }
            }
            band.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        }
        Ok(entries.into_iter().map(|entry| entry.0).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const POLICY: Boundary = Boundary {
        protected: 1,
        depth: 3,
        weight: 0.0,
        bonus: 0.0,
    };

    #[test]
    fn only_the_boundary_changes() {
        let scores = [1.0, 1.5, 1.75, 1.9];
        assert_eq!(POLICY.order(&scores, 2, 1.0).unwrap(), [0, 2, 1, 3]);
        let stable = Boundary {
            bonus: 0.25,
            ..POLICY
        };
        assert_eq!(stable.order(&scores, 2, 1.0).unwrap(), [0, 1, 2, 3]);
    }

    #[test]
    fn small_windows_and_invalid_scores() {
        assert!(POLICY.order(&[f64::NAN], 2, 0.0).is_err());
        assert!(POLICY.order(&[1.0], 1, 0.0).is_err());
        assert!(POLICY.order(&[1.0], 3, 0.0).is_err());
        assert_eq!(POLICY.order(&[1.0], 2, 0.0).unwrap(), [0]);
        let bad = Boundary {
            weight: f64::MAX,
            ..POLICY
        };
        assert!(bad.order(&[0.0; 3], 2, 0.0).is_err());
    }
}
