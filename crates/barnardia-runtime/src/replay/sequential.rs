use barnardia_core::hierarchical::HierarchicalDealSchedule;
use barnardia_core::preference::{BlitzSchedule, GraphSchedule};
use barnardia_core::{RerankResult, SetwiseSchedule, SlidingSchedule};

use crate::CallRecord;
/// Replay sliding-window observations, checking each successive window.
pub fn replay_sliding(
    schedule: &mut SlidingSchedule,
    calls: &[CallRecord],
) -> Result<RerankResult, String> {
    for call in calls {
        let window = schedule.next_window().ok_or("unexpected call")?;
        if call.window != window {
            return Err("sliding window does not match schedule".into());
        }
        let _ = schedule.observe(&call.observation);
    }
    if schedule.next_window().is_some() {
        return Err("missing sliding window call".into());
    }
    Ok(schedule.result())
}

/// Replay every comparison in a deterministic setwise tournament.
pub fn replay_setwise(
    schedule: &mut SetwiseSchedule,
    calls: &[CallRecord],
) -> Result<RerankResult, String> {
    for call in calls {
        let window = schedule.next_window().ok_or("unexpected call")?;
        if window != call.window {
            return Err("setwise window does not match schedule".into());
        }
        let _ = schedule.observe(&call.observation);
    }
    if schedule.next_window().is_some() {
        return Err("missing setwise window call".into());
    }
    Ok(schedule.result())
}

/// Replay every comparison in a deterministic pairwise graph schedule.
pub fn replay_graph(
    schedule: &mut GraphSchedule,
    calls: &[CallRecord],
) -> Result<RerankResult, String> {
    for call in calls {
        let window = schedule.next_window().ok_or("unexpected call")?;
        if window != call.window {
            return Err("graph window does not match schedule".into());
        }
        let _ = schedule.observe(&call.observation);
    }
    if schedule.next_window().is_some() {
        return Err("missing graph window call".into());
    }
    Ok(schedule.result())
}

/// Replay every comparison in a deterministic BlitzRank-style schedule.
pub fn replay_blitz(
    schedule: &mut BlitzSchedule,
    calls: &[CallRecord],
) -> Result<RerankResult, String> {
    for call in calls {
        let window = schedule.next_window().ok_or("unexpected call")?;
        if window != call.window {
            return Err("blitz window does not match schedule".into());
        }
        let _ = schedule.observe(&call.observation);
    }
    if schedule.next_window().is_some() {
        return Err("missing blitz window call".into());
    }
    Ok(schedule.result())
}

/// Replay a parallel initial cover, including calls already in flight when a
/// peer failed. `max_concurrency` must match the recorded execution.
pub fn replay_blitz_with_cover(
    schedule: &mut BlitzSchedule,
    calls: &[CallRecord],
    max_concurrency: usize,
) -> Result<RerankResult, String> {
    let cover = schedule.initial_cover();
    let mut offset = 0;
    for batch in cover.chunks(max_concurrency.max(1)) {
        let end = offset + batch.len();
        if calls.len() < end {
            return Err("missing initial cover call".into());
        }
        let mut failed = false;
        for (expected, call) in batch.iter().zip(&calls[offset..end]) {
            if expected != &call.window {
                return Err("initial cover window does not match schedule".into());
            }
            if !failed {
                if schedule.next_window().as_ref() != Some(expected) {
                    return Err("initial cover schedule mismatch".into());
                }
                failed = schedule.observe(&call.observation).is_err();
            }
        }
        offset = end;
        if failed {
            if calls.len() != end {
                return Err("unexpected call after failed cover batch".into());
            }
            return Ok(schedule.result());
        }
    }
    replay_blitz(schedule, &calls[offset..])
}

/// Replay hierarchical rounds, including unsent windows after a round failure.
pub fn replay_hierarchical(
    schedule: &mut HierarchicalDealSchedule,
    calls: &[CallRecord],
) -> Result<RerankResult, String> {
    let mut offset: usize = 0;
    while !schedule.next_batch().is_empty() {
        let windows = schedule.next_batch();
        let end = offset
            .checked_add(windows.len())
            .ok_or("round length overflow")?;
        if calls.len() < end {
            return Err("missing hierarchical round calls".into());
        }
        if windows
            .iter()
            .zip(&calls[offset..end])
            .any(|(window, call)| window != &call.window)
        {
            return Err("hierarchical window does not match schedule".into());
        }
        let observations: Vec<_> = calls[offset..end]
            .iter()
            .map(|call| call.observation.clone())
            .collect();
        let observed = schedule.observe_batch(&observations);
        offset = end;
        if observed.is_err() {
            break;
        }
    }
    if offset != calls.len() {
        return Err("unexpected hierarchical call".into());
    }
    Ok(schedule.result())
}
