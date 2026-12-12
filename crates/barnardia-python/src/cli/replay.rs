use barnardia_core::RerankResult;
use barnardia_runtime::{
    replay_blitz, replay_blitz_with_cover, replay_graph, replay_hierarchical, replay_setwise,
    replay_sliding, replay_with_policy, replay_with_repair,
};

use super::plan::SchedulePlan;
use super::request::Request;
use super::CliResult;

pub(crate) fn verify(request: &Request) -> CliResult<()> {
    let query = request.query("query is required for verified replay")?;
    let calls = request.calls()?;
    request
        .http_ranker(false)?
        .verify_call_fingerprints(query, calls)?;
    Ok(())
}

impl SchedulePlan {
    pub(crate) fn run_replay(self, request: &Request) -> CliResult<RerankResult> {
        let calls = request.calls()?;
        Ok(match self {
            Self::Deal(plan) => {
                let best_effort = request.best_effort.unwrap_or(false);
                match request.repair_window_size {
                    Some(size) => replay_with_repair(&plan, calls, best_effort, size),
                    None => replay_with_policy(&plan, calls, best_effort),
                }
            }
            Self::Hierarchical(mut plan) => replay_hierarchical(&mut plan, calls),
            Self::Sliding(mut plan) => replay_sliding(&mut plan, calls),
            Self::Setwise(mut plan) => replay_setwise(&mut plan, calls),
            Self::Graph(mut plan) => replay_graph(&mut plan, calls),
            Self::Blitz(mut plan) if request.parallel_cover.unwrap_or(false) => {
                replay_blitz_with_cover(&mut plan, calls, request.max_concurrency.unwrap_or(5))
            }
            Self::Blitz(mut plan) => replay_blitz(&mut plan, calls),
        }?)
    }
}
