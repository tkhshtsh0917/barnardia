use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::{CallRecord, CancellationToken};
/// Request-level limits. The character limit applies to each candidate.
#[derive(Clone, Debug)]
pub struct ExecutionLimits {
    pub max_calls: usize,
    pub deadline: Duration,
    pub max_candidate_chars: usize,
    /// Maximum serialized HTTP JSON body size in bytes.
    pub max_request_bytes: usize,
    pub max_http_attempts: usize,
    pub max_retries: usize,
    /// Maximum number of preliminary windows executed concurrently.
    pub max_concurrency: usize,
    /// Optional conservative reservation per HTTP attempt.
    pub reservation: Option<ReservationBudget>,
    pub cancellation: Option<CancellationToken>,
}

/// Caller-provided per-attempt bounds and aggregate reservation limits.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReservationBudget {
    pub input_per_attempt: u64,
    pub output_per_attempt: u64,
    pub max_input: u64,
    pub max_output: u64,
    /// Optional upper-bound prices and cumulative cost limit in nanounits.
    #[serde(default)]
    pub pricing: Option<ReservationPricing>,
}

/// Caller-provided upper-bound prices per million tokens, in currency nanounits.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReservationPricing {
    pub input_per_million: u64,
    pub output_per_million: u64,
    pub max_cost: u64,
}

/// Reservations are retained even when a sent request has unknown usage.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct Reservations {
    pub available: bool,
    pub enabled: bool,
    pub attempts: usize,
    /// Number of vLLM preflight HTTP sends, separate from generation attempts.
    #[serde(default)]
    pub preflight_attempts: usize,
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// Whether a pricing configuration was supplied for this execution.
    #[serde(default)]
    pub cost_available: bool,
    /// Sum of per-attempt cost reservations rounded up to whole nanounits.
    #[serde(default)]
    pub cost_nanounits: u64,
    /// True if any reported usage exceeds its caller-provided bound.
    #[serde(default)]
    pub known_usage_exceeded: bool,
    /// A completed attempt reported a prompt count different from preflight.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub preflight_mismatch_detected: bool,
}

impl Reservations {
    pub(crate) fn for_execution(limits: &ExecutionLimits) -> Self {
        Self {
            available: true,
            enabled: limits.reservation.is_some(),
            ..Self::default()
        }
    }

    pub(crate) fn check_usage(&mut self, limits: &ExecutionLimits, calls: &[CallRecord]) {
        if let Some(budget) = &limits.reservation {
            self.known_usage_exceeded = calls
                .iter()
                .flat_map(|c| &c.attempts)
                .filter_map(|attempt| attempt.usage.as_ref())
                .any(|usage| {
                    usage
                        .prompt_tokens
                        .is_some_and(|v| v > budget.input_per_attempt)
                        || usage
                            .completion_tokens
                            .is_some_and(|v| v > budget.output_per_attempt)
                });
        }
    }
    pub(crate) fn reserve(&mut self, limits: &ExecutionLimits) -> Result<(), &'static str> {
        if self.preflight_mismatch_detected {
            return Err("reported prompt tokens differ from vLLM preflight");
        }
        if self.known_usage_exceeded {
            return Err("reported usage exceeded per-attempt reservation");
        }
        if self.attempts >= limits.max_http_attempts {
            return Err("HTTP attempt budget exhausted");
        }
        if let Some(budget) = &limits.reservation {
            let input = self
                .input_tokens
                .checked_add(budget.input_per_attempt)
                .ok_or("input token reservation exhausted")?;
            let output = self
                .output_tokens
                .checked_add(budget.output_per_attempt)
                .ok_or("output token reservation exhausted")?;
            if input > budget.max_input || output > budget.max_output {
                return Err("token reservation budget exhausted");
            }
            let cost = if let Some(pricing) = &budget.pricing {
                let input_cost =
                    u128::from(budget.input_per_attempt) * u128::from(pricing.input_per_million);
                let output_cost =
                    u128::from(budget.output_per_attempt) * u128::from(pricing.output_per_million);
                let numerator = input_cost
                    .checked_add(output_cost)
                    .ok_or("cost reservation overflow")?;
                let attempt_cost = u64::try_from(numerator.div_ceil(1_000_000))
                    .map_err(|_| "cost reservation overflow")?;
                let total = self
                    .cost_nanounits
                    .checked_add(attempt_cost)
                    .ok_or("cost reservation overflow")?;
                if total > pricing.max_cost {
                    return Err("cost reservation budget exhausted");
                }
                total
            } else {
                self.cost_nanounits
            };
            self.input_tokens = input;
            self.output_tokens = output;
            self.cost_nanounits = cost;
            self.cost_available = budget.pricing.is_some();
        }
        self.attempts += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cost_reservations_round_up_and_are_atomic() {
        let mut limits = ExecutionLimits {
            max_calls: 10,
            deadline: Duration::from_secs(1),
            max_candidate_chars: 100,
            max_request_bytes: 1000,
            max_http_attempts: 10,
            max_retries: 0,
            max_concurrency: 1,
            cancellation: None,
            reservation: Some(ReservationBudget {
                input_per_attempt: 100,
                output_per_attempt: 128,
                max_input: 1000,
                max_output: 1000,
                pricing: Some(ReservationPricing {
                    input_per_million: 10001,
                    output_per_million: 1000,
                    max_cost: 3,
                }),
            }),
        };
        let mut ledger = Reservations::default();
        ledger.reserve(&limits).unwrap();
        assert_eq!(ledger.cost_nanounits, 2);
        assert!(ledger.cost_available);
        assert!(ledger.reserve(&limits).is_err());
        assert_eq!(
            (
                ledger.attempts,
                ledger.input_tokens,
                ledger.output_tokens,
                ledger.cost_nanounits
            ),
            (1, 100, 128, 2)
        );
        let budget = limits.reservation.as_mut().unwrap();
        budget.input_per_attempt = u64::MAX;
        budget.output_per_attempt = u64::MAX;
        budget.max_input = u64::MAX;
        budget.max_output = u64::MAX;
        budget.pricing = Some(ReservationPricing {
            input_per_million: u64::MAX,
            output_per_million: u64::MAX,
            max_cost: u64::MAX,
        });
        let mut overflow = Reservations::default();
        assert_eq!(overflow.reserve(&limits), Err("cost reservation overflow"));
        assert_eq!(overflow.attempts, 0);
        assert_eq!(overflow.input_tokens, 0);
    }
}
