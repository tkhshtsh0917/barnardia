use std::sync::Mutex;
use std::time::Instant;

use barnardia_core::{Observation, Window};

use super::{CancellationToken, HttpRanker};
use crate::record::elapsed_ms;
use crate::{CallRecord, ExecutionLimits, PreflightRecord, Reservations};

#[derive(Clone, Copy)]
pub(super) struct WindowExecution<'a> {
    pub limits: &'a ExecutionLimits,
    pub started: Instant,
    pub reservations: &'a Mutex<Reservations>,
    pub batch_failure: Option<&'a CancellationToken>,
}

impl WindowExecution<'_> {
    pub fn batch_failed(&self) -> bool {
        self.batch_failure
            .is_some_and(CancellationToken::is_cancelled)
    }
}

impl HttpRanker {
    pub(super) fn rank_window(
        &self,
        query: &str,
        window: &Window,
        limits: &ExecutionLimits,
        started: Instant,
        within_call_budget: bool,
        reservations: &Mutex<Reservations>,
    ) -> CallRecord {
        self.rank_window_in_execution(
            query,
            window,
            within_call_budget,
            WindowExecution {
                limits,
                started,
                reservations,
                batch_failure: None,
            },
        )
    }

    pub(super) fn rank_window_in_execution(
        &self,
        query: &str,
        window: &Window,
        within_call_budget: bool,
        execution: WindowExecution<'_>,
    ) -> CallRecord {
        let WindowExecution {
            limits,
            started,
            reservations,
            ..
        } = execution;

        let local_error = self
            .request_profile_error()
            .or_else(|| self.first_token_error(window))
            .or_else(|| {
                self.window_request_error(query, window, limits, started, within_call_budget)
            });
        if let Some(reason) = local_error {
            return CallRecord::unsent(window, reason);
        }

        if self.tokenize.is_none() {
            return self.rank_with_permutation_fallback(query, window, execution);
        }
        if self.fallback_to_permutation && self.request_profile.first_tokens.is_some() {
            return CallRecord::unsent(
                window,
                "permutation fallback cannot be combined with tokenization preflight",
            );
        }

        let body = self.request_body(query, window).1;
        let preflight_started = Instant::now();
        let mut preflight = PreflightRecord {
            sent: false,
            count: None,
            error: None,
            elapsed_ms: 0,
        };

        let result = self.run_preflight(&body, limits, started, reservations, &mut preflight.sent);
        preflight.elapsed_ms = elapsed_ms(preflight_started.elapsed());

        match result {
            Ok(count) => {
                let expected_prompt_tokens = count.count;
                preflight.count = Some(count);

                let mut record =
                    self.rank_with_retries(query, window, execution, Some(expected_prompt_tokens));
                if record.request_fingerprint.is_none() && preflight.sent {
                    record.request_fingerprint = Some(self.request_fingerprint(query, window));
                }

                record.preflight = Some(preflight);
                record
            }
            Err(reason) => {
                preflight.error = Some(reason.clone());
                CallRecord {
                    window: window.clone(),
                    observation: Observation::Failed(reason),
                    usage: None,
                    sent: Some(false),
                    attempts: Vec::new(),
                    request_fingerprint: preflight
                        .sent
                        .then(|| self.request_fingerprint(query, window)),
                    preflight: Some(preflight),
                }
            }
        }
    }

    fn rank_with_permutation_fallback(
        &self,
        query: &str,
        window: &Window,
        execution: WindowExecution<'_>,
    ) -> CallRecord {
        let mut first = self.rank_with_retries(query, window, execution, None);

        if execution.batch_failed()
            || !self.fallback_to_permutation
            || self.request_profile.first_tokens.is_none()
            || !matches!(&first.observation, Observation::Failed(reason)
                if matches!(reason.as_str(), "first-token logprobs unavailable"
                    | "invalid or duplicate token logprobs"
                    | "provider rejected logprobs as unsupported"
                    | "logprobs missing one or more candidate tokens"))
        {
            return first;
        }

        let WindowExecution {
            limits, started, ..
        } = execution;
        let alternate = self.permutation_ranker();
        if alternate
            .window_request_error(query, window, limits, started, true)
            .is_some()
        {
            return first;
        }

        let retry_limits = ExecutionLimits {
            max_retries: 0,
            ..limits.clone()
        };
        let fallback_execution = WindowExecution {
            limits: &retry_limits,
            ..execution
        };

        let mut fallback = alternate.rank_with_retries(query, window, fallback_execution, None);
        if fallback.sent != Some(true) {
            return first;
        }

        first.attempts.append(&mut fallback.attempts);
        fallback.attempts = first.attempts;
        fallback.request_fingerprint = first.request_fingerprint;
        fallback
    }

    fn window_request_error(
        &self,
        query: &str,
        window: &Window,
        limits: &ExecutionLimits,
        started: Instant,
        within_call_budget: bool,
    ) -> Option<&'static str> {
        if limits
            .cancellation
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            Some("request cancelled")
        } else if limits.max_concurrency == 0 {
            Some("max concurrency must be positive")
        } else if !within_call_budget {
            Some("call budget exhausted")
        } else if started.elapsed() >= limits.deadline {
            Some("deadline exhausted")
        } else if window
            .candidates
            .iter()
            .any(|c| c.text.chars().count() > limits.max_candidate_chars)
        {
            Some("candidate character limit exceeded")
        } else if limits.max_request_bytes != usize::MAX
            && serde_json::to_vec(&self.request_body(query, window).1)
                .map_or(true, |body| body.len() > limits.max_request_bytes)
        {
            Some("request byte limit exceeded")
        } else if limits.reservation.as_ref().is_some_and(|b| {
            b.input_per_attempt == 0
                || b.output_per_attempt < u64::from(self.requested_output_tokens())
        }) {
            Some("invalid per-attempt token reservation")
        } else {
            None
        }
    }
}
