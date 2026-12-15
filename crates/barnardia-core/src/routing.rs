//! Prefix-constrained allocation of final-stage scoring pairs.

/// One budget per ordered stream. A reservation remains charged on failure.
#[derive(Debug)]
pub struct PairBudget {
    allowance: u64,
    credit: u64,
}

impl PairBudget {
    /// Start with no credit. Unspent pairs carry forward, saturating at u64::MAX.
    pub fn new(allowance: u64) -> Self {
        Self {
            allowance,
            credit: 0,
        }
    }

    /// Accrue one request's allowance and optionally reserve the entire shortlist.
    pub fn admit(&mut self, requested: bool, pairs: std::num::NonZeroU64) -> bool {
        self.credit = self.credit.saturating_add(self.allowance);
        if requested && self.credit >= pairs.get() {
            self.credit -= pairs.get();
            return true;
        }
        false
    }

    /// Return unspent pairs.
    pub fn credit(&self) -> u64 {
        self.credit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_prefix_is_funded() {
        for mask in 0..1024 {
            let mut budget = PairBudget::new(10);
            let mut spent = 0;
            for i in 0..10 {
                let requested = mask & (1 << i) != 0;
                let funded = spent + 16 <= (i + 1) * 10;
                let admitted = budget.admit(requested, 16.try_into().unwrap());

                assert_eq!(admitted, requested && funded);
                spent += 16 * u64::from(admitted);
                assert_eq!(spent + budget.credit(), (i + 1) * 10);
            }
        }
    }

    #[test]
    fn accrual_never_wraps() {
        let mut budget = PairBudget::new(u64::MAX);
        let cost = 1.try_into().unwrap();
        assert!(!budget.admit(false, cost));
        assert!(budget.admit(true, cost));
        assert_eq!(budget.credit(), u64::MAX - 1);
    }
}
