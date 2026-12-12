use std::sync::Mutex;
use std::time::{Duration, Instant};

use barnardia_core::{DealSchedule, RerankResult};

use super::HttpRanker;
use crate::{Execution, ExecutionLimits, Reservations};
impl HttpRanker {
    /// Rank a schedule and return the result and individual observations.
    pub fn execute(&self, query: &str, schedule: &DealSchedule) -> Execution {
        self.execute_with_limits(
            query,
            schedule,
            &ExecutionLimits {
                max_calls: usize::MAX,
                deadline: Duration::MAX,
                max_candidate_chars: usize::MAX,
                max_request_bytes: usize::MAX,
                max_http_attempts: usize::MAX,
                max_retries: 0,
                max_concurrency: 5,
                reservation: None,
                cancellation: None,
            },
        )
    }

    /// Execute within a logical-call limit and an overall deadline.
    ///
    /// Candidate length is checked before each window is sent. Each call uses
    /// the remaining deadline as its maximum HTTP timeout.
    /// Usage is provider-reported, not a token budget.
    pub fn execute_with_limits(
        &self,
        query: &str,
        schedule: &DealSchedule,
        limits: &ExecutionLimits,
    ) -> Execution {
        self.execute_deal_with_repair(query, schedule, limits, None)
    }

    /// Execute Deal with an optional final comparison window.
    pub fn execute_deal_with_repair(
        &self,
        query: &str,
        schedule: &DealSchedule,
        limits: &ExecutionLimits,
        repair_window_size: Option<usize>,
    ) -> Execution {
        let started = Instant::now();
        let reservations = Mutex::new(Reservations::for_execution(limits));
        let mut calls = self.rank_round(
            query,
            schedule.preliminary_windows(),
            limits,
            started,
            0,
            &reservations,
        );
        let observations: Vec<_> = calls.iter().map(|call| call.observation.clone()).collect();
        let final_call = match schedule.final_window(&observations) {
            Ok(Some(window)) => Some(self.rank_window(
                query,
                &window,
                limits,
                started,
                calls.len() < limits.max_calls,
                &reservations,
            )),
            Ok(None) | Err(_) => None,
        };
        let final_observation = final_call.as_ref().map(|call| &call.observation);
        let mut result = if self.config.best_effort {
            schedule.finish_best_effort(&observations, final_observation)
        } else {
            schedule.finish(&observations, final_observation)
        };
        if let Some(final_call) = final_call {
            let repair = repair_window_size
                .filter(|_| result.complete)
                .map(|size| schedule.repair_window(&observations, &final_call.observation, size));
            calls.push(final_call);
            if let Some(repair) = repair {
                match repair {
                    Ok(Some(window)) => {
                        let call = self.rank_window(
                            query,
                            &window,
                            limits,
                            started,
                            calls.len() < limits.max_calls,
                            &reservations,
                        );
                        result = schedule.finish_repair(&window, &call.observation, &result);
                        calls.push(call);
                    }
                    Ok(None) => {}
                    Err(reason) => {
                        result.complete = false;
                        result.reason = Some(reason);
                    }
                }
            }
        }
        Execution::finish(result, calls, reservations, limits, started)
    }

    pub fn rerank(&self, query: &str, schedule: &DealSchedule) -> RerankResult {
        self.execute(query, schedule).result
    }
}
