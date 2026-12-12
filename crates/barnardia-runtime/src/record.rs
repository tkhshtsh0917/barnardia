use std::sync::Mutex;
use std::time::{Duration, Instant};

use barnardia_core::{Observation, RerankResult, Window};
use serde::{Deserialize, Serialize};

use crate::{tokenize, ExecutionLimits, Reservations};
/// Token usage reported by a provider.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
}

/// A recorded model observation for one logical call.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CallRecord {
    pub window: Window,
    pub observation: Observation,
    pub usage: Option<Usage>,
    /// Whether the provider was contacted. A sent request may still have unknown usage.
    #[serde(default)]
    pub sent: Option<bool>,
    /// Individual HTTP attempts, including failed attempts with unknown usage.
    #[serde(default)]
    pub attempts: Vec<Attempt>,
    /// SHA-256 of the rendered request and endpoint profile for a sent call.
    #[serde(default)]
    pub request_fingerprint: Option<String>,
    /// Optional vLLM preflight; this is a separate external HTTP request.
    #[serde(default)]
    pub preflight: Option<PreflightRecord>,
}

/// Preflight send status and measured context, when available.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreflightRecord {
    pub sent: bool,
    pub count: Option<tokenize::TokenCount>,
    pub error: Option<String>,
    pub elapsed_ms: u64,
}

/// One HTTP attempt and the provider-reported usage, if available.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Attempt {
    pub observation: Observation,
    pub usage: Option<Usage>,
    /// Wall time spent on the HTTP attempt, if recorded.
    #[serde(default)]
    pub elapsed_ms: Option<u64>,
    /// Requested backoff after this attempt, if a retry wait was entered.
    #[serde(default)]
    pub retry_wait_ms: Option<u64>,
}

/// A deterministic execution record suitable for offline replay.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Execution {
    pub result: RerankResult,
    pub calls: Vec<CallRecord>,
    #[serde(default)]
    pub usage_summary: UsageSummary,
    #[serde(default)]
    pub reservations: Reservations,
    #[serde(default)]
    pub elapsed_ms: Option<u64>,
}

impl Execution {
    pub(crate) fn finish(
        result: RerankResult,
        calls: Vec<CallRecord>,
        reservations: Mutex<Reservations>,
        limits: &ExecutionLimits,
        started: Instant,
    ) -> Self {
        let usage_summary = UsageSummary::from_calls(&calls);
        let mut reservations = reservations.into_inner().unwrap_or_else(|e| e.into_inner());
        reservations.check_usage(limits, &calls);
        Self {
            result,
            calls,
            usage_summary,
            reservations,
            elapsed_ms: Some(elapsed_ms(started.elapsed())),
        }
    }
}

impl CallRecord {
    pub(crate) fn unsent(window: &Window, reason: impl Into<String>) -> Self {
        Self {
            window: window.clone(),
            observation: Observation::Failed(reason.into()),
            usage: None,
            sent: Some(false),
            attempts: Vec::new(),
            preflight: None,
            request_fingerprint: None,
        }
    }
}

pub(crate) fn elapsed_ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

/// Provider-reported totals and the number of attempts with unknown values.
/// Known totals are lower bounds, not guarantees about billed usage.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct UsageSummary {
    /// False when deserializing an older execution without a summary.
    pub available: bool,
    pub known_prompt_tokens: u64,
    pub known_completion_tokens: u64,
    pub known_total_tokens: u64,
    pub unknown_prompt_attempts: u64,
    pub unknown_completion_attempts: u64,
    pub unknown_total_attempts: u64,
    pub unknown_send_calls: u64,
    pub overflowed: bool,
}

impl UsageSummary {
    fn add(&mut self, usage: Option<&Usage>) {
        fn add_value(total: &mut u64, unknown: &mut u64, value: Option<u64>, overflow: &mut bool) {
            if let Some(value) = value {
                let (sum, did_overflow) = total.overflowing_add(value);
                *total = if did_overflow { u64::MAX } else { sum };
                *overflow |= did_overflow;
            } else {
                *unknown = unknown.saturating_add(1);
            }
        }
        add_value(
            &mut self.known_prompt_tokens,
            &mut self.unknown_prompt_attempts,
            usage.and_then(|u| u.prompt_tokens),
            &mut self.overflowed,
        );
        add_value(
            &mut self.known_completion_tokens,
            &mut self.unknown_completion_attempts,
            usage.and_then(|u| u.completion_tokens),
            &mut self.overflowed,
        );
        add_value(
            &mut self.known_total_tokens,
            &mut self.unknown_total_attempts,
            usage.and_then(|u| u.total_tokens),
            &mut self.overflowed,
        );
    }

    /// Summarize every attempt exactly once; older call-only records remain supported.
    pub fn from_calls(calls: &[CallRecord]) -> Self {
        let mut summary = Self {
            available: true,
            ..Self::default()
        };
        for call in calls {
            if !call.attempts.is_empty() {
                for attempt in &call.attempts {
                    summary.add(attempt.usage.as_ref());
                }
            } else {
                match call.sent {
                    Some(true) => summary.add(call.usage.as_ref()),
                    Some(false) => {}
                    None => {
                        summary.unknown_send_calls = summary.unknown_send_calls.saturating_add(1)
                    }
                }
            }
        }
        summary
    }
}
