use std::sync::Mutex;
use std::time::Instant;

use barnardia_core::hierarchical::HierarchicalDealSchedule;
use barnardia_core::{Observation, Window};

use super::window::WindowExecution;
use super::{CancellationToken, HttpRanker};
use crate::{CallRecord, Execution, ExecutionLimits, Reservations};
impl HttpRanker {
    /// Execute hierarchical dealt rounds with shared budgets and cancellation.
    pub fn execute_hierarchical(
        &self,
        query: &str,
        schedule: &mut HierarchicalDealSchedule,
        limits: &ExecutionLimits,
    ) -> Execution {
        let started = Instant::now();
        let reservations = Mutex::new(Reservations::for_execution(limits));
        let mut calls = Vec::new();
        while !schedule.next_batch().is_empty() {
            let round = self.rank_round(
                query,
                schedule.next_batch(),
                limits,
                started,
                calls.len(),
                &reservations,
            );
            let observations: Vec<_> = round.iter().map(|call| call.observation.clone()).collect();
            let observed = schedule.observe_batch(&observations);
            calls.extend(round);
            if observed.is_err() {
                break;
            }
        }
        Execution::finish(schedule.result(), calls, reservations, limits, started)
    }

    pub(super) fn rank_round(
        &self,
        query: &str,
        windows: &[Window],
        limits: &ExecutionLimits,
        started: Instant,
        call_offset: usize,
        reservations: &Mutex<Reservations>,
    ) -> Vec<CallRecord> {
        let mut round = Vec::new();
        let mut stopped = false;
        for batch in windows.chunks(limits.max_concurrency.max(1)) {
            if stopped {
                round.extend(batch.iter().map(|window| {
                    CallRecord::unsent(window, "round stopped after window failure")
                }));
                continue;
            }
            let records = self.rank_batch(
                query,
                batch,
                limits,
                started,
                call_offset.saturating_add(round.len()),
                reservations,
            );
            stopped = records
                .iter()
                .any(|record| !matches!(record.observation, Observation::Complete(_)));
            round.extend(records);
        }
        round
    }

    pub(super) fn rank_batch(
        &self,
        query: &str,
        batch: &[Window],
        limits: &ExecutionLimits,
        started: Instant,
        call_offset: usize,
        reservations: &Mutex<Reservations>,
    ) -> Vec<CallRecord> {
        let batch_failure = CancellationToken::default();
        let execution = WindowExecution {
            limits,
            started,
            reservations,
            batch_failure: Some(&batch_failure),
        };
        std::thread::scope(|scope| {
            let workers: Vec<_> = batch
                .iter()
                .enumerate()
                .map(|(offset, window)| {
                    let within_call_budget = call_offset.saturating_add(offset) < limits.max_calls;
                    let batch_failure = &batch_failure;
                    std::thread::Builder::new().spawn_scoped(scope, move || {
                        let call = self.rank_window_in_execution(
                            query,
                            window,
                            within_call_budget,
                            execution,
                        );
                        if !matches!(call.observation, Observation::Complete(_)) {
                            batch_failure.cancel();
                        }
                        call
                    })
                })
                .collect();

            workers
                .into_iter()
                .zip(batch)
                .map(|(worker, window)| {
                    let (reason, sent) = match worker {
                        Ok(worker) => match worker.join() {
                            Ok(call) => return call,
                            Err(_) => ("ranking worker failed", None),
                        },
                        Err(_) => ("could not start ranking worker", Some(false)),
                    };
                    CallRecord {
                        window: window.clone(),
                        observation: Observation::Failed(reason.into()),
                        usage: None,
                        sent,
                        attempts: Vec::new(),
                        preflight: None,
                        request_fingerprint: None,
                    }
                })
                .collect()
        })
    }
}
