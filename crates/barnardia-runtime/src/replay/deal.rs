use barnardia_core::{DealSchedule, RerankResult};

use crate::CallRecord;
/// Replay recorded observations after validating each window against the schedule.
pub fn replay(schedule: &DealSchedule, calls: &[CallRecord]) -> Result<RerankResult, String> {
    replay_with_policy(schedule, calls, false)
}

/// Replay a deal schedule with the same partial-output policy as execution.
pub fn replay_with_policy(
    schedule: &DealSchedule,
    calls: &[CallRecord],
    best_effort: bool,
) -> Result<RerankResult, String> {
    let preliminary = schedule.preliminary_windows();
    if calls.len() < preliminary.len() {
        return Err("missing preliminary calls".into());
    }
    for (window, call) in preliminary.iter().zip(calls) {
        if window != &call.window {
            return Err("preliminary window does not match schedule".into());
        }
    }
    let observations: Vec<_> = calls[..preliminary.len()]
        .iter()
        .map(|call| call.observation.clone())
        .collect();
    match schedule.final_window(&observations) {
        Ok(Some(window)) => {
            if calls.len() != preliminary.len() + 1 || calls[preliminary.len()].window != window {
                return Err("final window does not match schedule".into());
            }
            let final_result = Some(&calls[preliminary.len()].observation);
            Ok(if best_effort {
                schedule.finish_best_effort(&observations, final_result)
            } else {
                schedule.finish(&observations, final_result)
            })
        }
        Ok(None) | Err(_) => {
            if calls.len() != preliminary.len() {
                return Err("unexpected final call".into());
            }
            Ok(if best_effort {
                schedule.finish_best_effort(&observations, None)
            } else {
                schedule.finish(&observations, None)
            })
        }
    }
}

/// Replay Deal followed by an optional repair comparison.
pub fn replay_with_repair(
    schedule: &DealSchedule,
    calls: &[CallRecord],
    best_effort: bool,
    repair_window_size: usize,
) -> Result<RerankResult, String> {
    let preliminary_count = schedule.preliminary_windows().len();
    let preliminary: Vec<_> = calls
        .iter()
        .take(preliminary_count)
        .map(|call| call.observation.clone())
        .collect();
    let has_final = schedule.final_window(&preliminary).ok().flatten().is_some();
    let base_count = preliminary_count + usize::from(has_final);
    if calls.len() < base_count {
        return Err("missing deal calls".into());
    }
    let mut result = replay_with_policy(schedule, &calls[..base_count], best_effort)?;
    if !result.complete || !has_final {
        if calls.len() != base_count {
            return Err("unexpected repair call".into());
        }
        return Ok(result);
    }
    let window = match schedule.repair_window(
        &preliminary,
        &calls[preliminary_count].observation,
        repair_window_size,
    ) {
        Ok(Some(window)) => window,
        Ok(None) => {
            if calls.len() != base_count {
                return Err("unexpected repair call".into());
            }
            return Ok(result);
        }
        Err(reason) => {
            if calls.len() != base_count {
                return Err("unexpected repair call".into());
            }
            result.complete = false;
            result.reason = Some(reason);
            return Ok(result);
        }
    };
    if calls.len() != base_count + 1 || calls[base_count].window != window {
        return Err("repair window does not match schedule".into());
    }
    Ok(schedule.finish_repair(&window, &calls[base_count].observation, &result))
}
