use std::sync::Mutex;
use std::time::Instant;

use barnardia_core::preference::{BlitzSchedule, GraphSchedule};
use barnardia_core::{Observation, SetwiseSchedule, SlidingSchedule};

use super::HttpRanker;
use crate::{Execution, ExecutionLimits, Reservations};
impl HttpRanker {
    /// Execute a sliding schedule sequentially with the same request limits.
    pub fn execute_sliding(
        &self,
        query: &str,
        schedule: &mut SlidingSchedule,
        limits: &ExecutionLimits,
    ) -> Execution {
        let started = Instant::now();
        let reservations = Mutex::new(Reservations::for_execution(limits));
        let mut calls = Vec::new();
        while let Some(window) = schedule.next_window() {
            let record = self.rank_window(
                query,
                &window,
                limits,
                started,
                calls.len() < limits.max_calls,
                &reservations,
            );
            let observed = schedule.observe(&record.observation);
            calls.push(record);
            if observed.is_err() {
                break;
            }
        }
        Execution::finish(schedule.result(), calls, reservations, limits, started)
    }

    /// Execute a winner tournament sequentially under the same limits.
    pub fn execute_setwise(
        &self,
        query: &str,
        schedule: &mut SetwiseSchedule,
        limits: &ExecutionLimits,
    ) -> Execution {
        let started = Instant::now();
        let reservations = Mutex::new(Reservations::for_execution(limits));
        let mut calls = Vec::new();
        while let Some(window) = schedule.next_window() {
            let record = self.rank_window(
                query,
                &window,
                limits,
                started,
                calls.len() < limits.max_calls,
                &reservations,
            );
            let observed = schedule.observe(&record.observation);
            calls.push(record);
            if observed.is_err() {
                break;
            }
        }
        Execution::finish(schedule.result(), calls, reservations, limits, started)
    }

    /// Execute a pairwise graph baseline sequentially under the same limits.
    pub fn execute_graph(
        &self,
        query: &str,
        schedule: &mut GraphSchedule,
        limits: &ExecutionLimits,
    ) -> Execution {
        let started = Instant::now();
        let reservations = Mutex::new(Reservations::for_execution(limits));
        let mut calls = Vec::new();
        while let Some(window) = schedule.next_window() {
            let record = self.rank_window(
                query,
                &window,
                limits,
                started,
                calls.len() < limits.max_calls,
                &reservations,
            );
            let observed = schedule.observe(&record.observation);
            calls.push(record);
            if observed.is_err() {
                break;
            }
        }
        Execution::finish(schedule.result(), calls, reservations, limits, started)
    }

    /// Execute a BlitzRank-style schedule sequentially under the same limits.
    pub fn execute_blitz(
        &self,
        query: &str,
        schedule: &mut BlitzSchedule,
        limits: &ExecutionLimits,
    ) -> Execution {
        self.execute_blitz_with_cover(query, schedule, limits, false)
    }

    /// Optionally execute independent full initial windows concurrently.
    pub fn execute_blitz_with_cover(
        &self,
        query: &str,
        schedule: &mut BlitzSchedule,
        limits: &ExecutionLimits,
        parallel_cover: bool,
    ) -> Execution {
        let started = Instant::now();
        let reservations = Mutex::new(Reservations::for_execution(limits));
        let mut calls = Vec::new();
        let mut failed = false;
        let cover = if parallel_cover {
            schedule.initial_cover()
        } else {
            Vec::new()
        };
        for batch in cover.chunks(limits.max_concurrency.max(1)) {
            let records =
                self.rank_batch(query, batch, limits, started, calls.len(), &reservations);
            for record in records {
                if !failed {
                    if schedule.next_window().as_ref() != Some(&record.window) {
                        let _ = schedule.observe(&Observation::Failed(
                            "initial cover schedule mismatch".into(),
                        ));
                        failed = true;
                    } else if schedule.observe(&record.observation).is_err() {
                        failed = true;
                    }
                }
                calls.push(record);
            }
            if failed {
                break;
            }
        }
        if !failed {
            while let Some(window) = schedule.next_window() {
                let record = self.rank_window(
                    query,
                    &window,
                    limits,
                    started,
                    calls.len() < limits.max_calls,
                    &reservations,
                );
                let observed = schedule.observe(&record.observation);
                calls.push(record);
                if observed.is_err() {
                    break;
                }
            }
        }
        Execution::finish(schedule.result(), calls, reservations, limits, started)
    }
}
