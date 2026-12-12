use barnardia_core::hierarchical::HierarchicalDealSchedule;
use barnardia_core::preference::{BlitzSchedule, GraphSchedule};
use barnardia_core::{
    Candidate, DealSchedule, FinalOrder, Partition, SetwiseSchedule, SlidingSchedule,
};
use barnardia_runtime::Execution;

use super::request::Request;
use super::CliResult;

pub(crate) enum SchedulePlan {
    Deal(DealSchedule),
    Hierarchical(HierarchicalDealSchedule),
    Sliding(SlidingSchedule),
    Setwise(SetwiseSchedule),
    Graph(GraphSchedule),
    Blitz(BlitzSchedule),
}

impl SchedulePlan {
    pub(crate) fn new(request: &mut Request) -> CliResult<Self> {
        let name = request.schedule.as_deref().unwrap_or("deal");
        if request.repair_min_replacements.is_some() && request.repair_window_size.is_none() {
            return Err("repair_min_replacements requires repair_window_size".into());
        }
        if request.repair_window_size.is_some() && name != "deal" {
            return Err("repair_window_size is only supported by deal".into());
        }
        let candidates = std::mem::take(&mut request.candidates);
        let window_size = request.window_size;
        let top_k = request.top_k;
        Ok(match name {
            "hierarchical_deal" => Self::Hierarchical(hierarchical(candidates, request)?),
            "setwise" => Self::Setwise(SetwiseSchedule::new(candidates, window_size, top_k)?),
            "graph_pairwise" => {
                if window_size < 2 {
                    return Err("graph_pairwise requires window_size of at least two".into());
                }
                Self::Graph(GraphSchedule::new(candidates, top_k)?)
            }
            "blitz" => {
                if window_size < 2 {
                    return Err("blitz requires window_size of at least two".into());
                }
                Self::Blitz(BlitzSchedule::new(candidates, window_size, top_k)?)
            }
            "sliding" => Self::Sliding(SlidingSchedule::new(
                candidates,
                window_size,
                request.stride.ok_or("stride is required for sliding")?,
                top_k,
            )?),
            "deal" => Self::Deal(
                DealSchedule::with_partition_seed(
                    candidates,
                    window_size,
                    request.quota.ok_or("quota is required for deal")?,
                    top_k,
                    request.partition,
                    request.seed.unwrap_or(0),
                )?
                .with_final_order(request.final_order)
                .with_repair_min_replacements(request.repair_min_replacements),
            ),
            "top_window" => Self::Deal(
                DealSchedule::top_window(candidates, window_size, top_k)?
                    .with_final_order(request.final_order)
                    .with_repair_min_replacements(request.repair_min_replacements),
            ),
            _ => return Err("unknown schedule".into()),
        })
    }

    pub(crate) fn run_http(self, request: &Request) -> CliResult<Execution> {
        let query = request.query("query is required")?;
        let ranker = request.http_ranker(true)?;
        let limits = request.limits();
        Ok(match self {
            Self::Deal(plan) => {
                ranker.execute_deal_with_repair(query, &plan, &limits, request.repair_window_size)
            }
            Self::Hierarchical(mut plan) => ranker.execute_hierarchical(query, &mut plan, &limits),
            Self::Sliding(mut plan) => ranker.execute_sliding(query, &mut plan, &limits),
            Self::Setwise(mut plan) => ranker.execute_setwise(query, &mut plan, &limits),
            Self::Graph(mut plan) => ranker.execute_graph(query, &mut plan, &limits),
            Self::Blitz(mut plan) => ranker.execute_blitz_with_cover(
                query,
                &mut plan,
                &limits,
                request.parallel_cover.unwrap_or(false),
            ),
        })
    }
}

fn hierarchical(
    candidates: Vec<Candidate>,
    request: &Request,
) -> CliResult<HierarchicalDealSchedule> {
    if request.partition != Partition::Dealt {
        return Err("hierarchical_deal supports dealt partition only".into());
    }
    if request.final_order == FinalOrder::ByHand {
        return Err("hierarchical_deal final window uses retrieval order".into());
    }
    Ok(HierarchicalDealSchedule::new(
        candidates,
        request.window_size,
        request
            .quota
            .ok_or("quota is required for hierarchical_deal")?,
        request.second_quota,
        request.top_k,
    )?)
}
