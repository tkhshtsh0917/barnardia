use barnardia_core::preference::{BlitzSchedule, GraphSchedule};
use barnardia_core::{
    DealSchedule, Observation, RerankResult, SetwiseSchedule, SlidingSchedule, Window,
};

use super::plan::SchedulePlan;
use super::CliResult;

impl SchedulePlan {
    pub(super) fn run_windows(
        self,
        repair_window_size: Option<usize>,
        mut rank: impl FnMut(&Window) -> CliResult<Observation>,
    ) -> CliResult<RerankResult> {
        Ok(match self {
            Self::Deal(plan) => deal(&plan, repair_window_size, &mut rank)?,
            Self::Hierarchical(mut plan) => {
                while !plan.next_batch().is_empty() {
                    let observations: Vec<_> = plan
                        .next_batch()
                        .iter()
                        .map(&mut rank)
                        .collect::<CliResult<_>>()?;
                    plan.observe_batch(&observations)?;
                }
                plan.result()
            }
            Self::Sliding(mut plan) => {
                sequential(
                    &mut plan,
                    |p| p.next_window(),
                    SlidingSchedule::observe,
                    &mut rank,
                )?;
                plan.result()
            }
            Self::Setwise(mut plan) => {
                sequential(
                    &mut plan,
                    SetwiseSchedule::next_window,
                    SetwiseSchedule::observe,
                    &mut rank,
                )?;
                plan.result()
            }
            Self::Graph(mut plan) => {
                sequential(
                    &mut plan,
                    GraphSchedule::next_window,
                    GraphSchedule::observe,
                    &mut rank,
                )?;
                plan.result()
            }
            Self::Blitz(mut plan) => {
                sequential(
                    &mut plan,
                    BlitzSchedule::next_window,
                    BlitzSchedule::observe,
                    &mut rank,
                )?;
                plan.result()
            }
        })
    }
}

fn sequential<S>(
    plan: &mut S,
    next: impl Fn(&mut S) -> Option<Window>,
    observe: impl Fn(&mut S, &Observation) -> Result<(), String>,
    rank: &mut impl FnMut(&Window) -> CliResult<Observation>,
) -> CliResult<()> {
    while let Some(window) = next(plan) {
        observe(plan, &rank(&window)?)?;
    }
    Ok(())
}

fn deal(
    schedule: &DealSchedule,
    repair_window_size: Option<usize>,
    rank: &mut impl FnMut(&Window) -> CliResult<Observation>,
) -> CliResult<RerankResult> {
    let windows = schedule.preliminary_windows();
    let observations: Vec<Observation> =
        windows.iter().map(&mut *rank).collect::<CliResult<_>>()?;
    let final_result = match schedule.final_window(&observations) {
        Ok(Some(window)) => Some(rank(&window)?),
        Ok(None) | Err(_) => None,
    };
    let mut result = schedule.finish(&observations, final_result.as_ref());
    if let (Some(size), Some(final_result)) = (repair_window_size, final_result.as_ref()) {
        if result.complete {
            match schedule.repair_window(&observations, final_result, size) {
                Ok(Some(window)) => {
                    result = schedule.finish_repair(&window, &rank(&window)?, &result)
                }
                Ok(None) => {}
                Err(reason) => {
                    result.complete = false;
                    result.reason = Some(reason);
                }
            }
        }
    }
    Ok(result)
}
