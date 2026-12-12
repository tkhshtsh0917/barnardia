use std::sync::Mutex;
use std::time::{Duration, Instant};

use barnardia_core::{Observation, Window};

use super::retry::retry_delay;
use super::window::WindowExecution;
use super::{CancellationToken, HttpRanker};
use crate::record::elapsed_ms;
use crate::{Attempt, CallRecord, ExecutionLimits, Reservations};

impl HttpRanker {
    pub(super) fn rank_with_retries(
        &self,
        query: &str,
        window: &Window,
        execution: WindowExecution<'_>,
        expected_prompt_tokens: Option<u64>,
    ) -> CallRecord {
        let WindowExecution {
            limits,
            started,
            reservations,
            batch_failure,
        } = execution;
        if started.elapsed() >= limits.deadline {
            return CallRecord::unsent(window, "deadline exhausted");
        }

        let mut attempts = Vec::new();
        for retry in 0..=limits.max_retries {
            if started.elapsed() >= limits.deadline {
                break;
            }

            let (record, attempt) = match self.generation_attempt(
                query,
                window,
                execution,
                expected_prompt_tokens,
                retry > 0,
            ) {
                Ok(sent) => sent,
                Err(reason) if attempts.is_empty() => {
                    return CallRecord::unsent(window, reason);
                }
                Err(_) => break,
            };

            let (retryable, server_delay) = self.retry_policy(&record.observation);
            attempts.push(attempt);
            if !retryable || retry == limits.max_retries {
                return CallRecord { attempts, ..record };
            }

            // Check without reserving. A concurrent window may still use the remaining
            // budget during backoff, so generation_attempt reserves again before sending.
            if execution.batch_failed() {
                break;
            }
            let mut snapshot = reservations
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if snapshot.reserve(limits).is_err() {
                break;
            }

            let delay = retry_delay(retry, server_delay, rand::random_range(0..=250));
            if delay >= limits.deadline.saturating_sub(started.elapsed()) {
                break;
            }

            if let Some(attempt) = attempts.last_mut() {
                attempt.retry_wait_ms = Some(elapsed_ms(delay));
            }
            if !self.wait_for_retry(delay, limits.cancellation.as_ref(), batch_failure) {
                break;
            }
        }

        self.interrupted_generation(query, window, limits, attempts)
    }

    fn generation_attempt(
        &self,
        query: &str,
        window: &Window,
        execution: WindowExecution<'_>,
        expected_prompt_tokens: Option<u64>,
        is_retry: bool,
    ) -> Result<(CallRecord, Attempt), &'static str> {
        let WindowExecution {
            limits,
            started,
            reservations,
            ..
        } = execution;

        let permit = self
            .gate
            .acquire(started, limits.deadline, limits.cancellation.as_ref())
            .ok_or_else(|| {
                if limits
                    .cancellation
                    .as_ref()
                    .is_some_and(CancellationToken::is_cancelled)
                {
                    "request cancelled"
                } else {
                    "deadline exhausted waiting for HTTP permit"
                }
            })?;

        if is_retry && execution.batch_failed() {
            return Err("retry stopped after window failure");
        }
        reservations
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reserve(limits)?;

        let attempt_started = Instant::now();
        let mut record = self.call_completion(
            query,
            window,
            self.config.timeout.min(
                limits
                    .deadline
                    .saturating_sub(started.elapsed())
                    .max(Duration::from_nanos(1)),
            ),
            &mut None,
            limits.cancellation.as_ref(),
        );

        check_attempt_usage(&mut record, limits, expected_prompt_tokens, reservations);
        drop(permit);

        let attempt = Attempt {
            observation: record.observation.clone(),
            usage: record.usage.clone(),
            elapsed_ms: Some(elapsed_ms(attempt_started.elapsed())),
            retry_wait_ms: None,
        };

        Ok((record, attempt))
    }

    fn interrupted_generation(
        &self,
        query: &str,
        window: &Window,
        limits: &ExecutionLimits,
        attempts: Vec<Attempt>,
    ) -> CallRecord {
        let observation = if limits
            .cancellation
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            Observation::Failed("request cancelled".into())
        } else {
            attempts
                .last()
                .map(|a| a.observation.clone())
                .unwrap_or_else(|| {
                    Observation::Failed("HTTP attempt budget or deadline exhausted".into())
                })
        };

        let usage = attempts.last().and_then(|a| a.usage.clone());
        CallRecord {
            window: window.clone(),
            observation,
            usage,
            sent: Some(!attempts.is_empty()),
            preflight: None,
            request_fingerprint: (!attempts.is_empty())
                .then(|| self.request_fingerprint(query, window)),
            attempts,
        }
    }
}

fn check_attempt_usage(
    record: &mut CallRecord,
    limits: &ExecutionLimits,
    expected_prompt_tokens: Option<u64>,
    reservations: &Mutex<Reservations>,
) {
    if let (Some(budget), Some(usage)) = (&limits.reservation, &record.usage) {
        if usage
            .prompt_tokens
            .is_some_and(|v| v > budget.input_per_attempt)
            || usage
                .completion_tokens
                .is_some_and(|v| v > budget.output_per_attempt)
        {
            reservations
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .known_usage_exceeded = true;
        }
    }

    if let (Some(expected), Some(actual)) = (
        expected_prompt_tokens,
        record.usage.as_ref().and_then(|usage| usage.prompt_tokens),
    ) {
        if actual != expected {
            reservations
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .preflight_mismatch_detected = true;
            record.observation =
                Observation::Failed("reported prompt tokens differ from vLLM preflight".into());
        }
    }
}
