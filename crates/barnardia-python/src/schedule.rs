use barnardia_core::hierarchical::HierarchicalDealSchedule;
use barnardia_core::preference::{BlitzSchedule, GraphSchedule};
use barnardia_core::{
    Candidate, DealSchedule, FinalOrder, Partition, SetwiseSchedule, SlidingSchedule,
};
use barnardia_runtime::{Execution, ExecutionLimits, HttpRanker};

use crate::request::Request;

impl Request {
    pub(super) fn execute(
        mut self,
        ranker: &HttpRanker,
        limits: &ExecutionLimits,
    ) -> Result<Execution, String> {
        let name = self.schedule.as_deref().unwrap_or("deal");
        if self.repair_min_replacements.is_some() && self.repair_window_size.is_none() {
            return Err("repair_min_replacements requires repair_window_size".into());
        }
        if self.repair_window_size.is_some() && name != "deal" {
            return Err("repair_window_size is only supported by deal".into());
        }
        let candidates = std::mem::take(&mut self.candidates);
        let query = &self.query;
        let window_size = self.window_size;
        let top_k = self.top_k;

        Ok(match name {
            "hierarchical_deal" => {
                ranker.execute_hierarchical(query, &mut self.hierarchical_plan(candidates)?, limits)
            }
            "setwise" => ranker.execute_setwise(
                query,
                &mut SetwiseSchedule::new(candidates, window_size, top_k)?,
                limits,
            ),
            "graph_pairwise" => {
                if window_size < 2 {
                    return Err("graph_pairwise requires window_size of at least two".into());
                }
                ranker.execute_graph(query, &mut GraphSchedule::new(candidates, top_k)?, limits)
            }
            "blitz" => {
                if window_size < 2 {
                    return Err("blitz requires window_size of at least two".into());
                }
                ranker.execute_blitz_with_cover(
                    query,
                    &mut BlitzSchedule::new(candidates, window_size, top_k)?,
                    limits,
                    self.parallel_cover.unwrap_or(false),
                )
            }
            "sliding" => {
                let stride = self.stride.ok_or("stride is required for sliding")?;
                let mut plan = SlidingSchedule::new(candidates, window_size, stride, top_k)?;
                ranker.execute_sliding(query, &mut plan, limits)
            }
            "deal" | "top_window" => ranker.execute_deal_with_repair(
                query,
                &self.deal_plan(name, candidates)?,
                limits,
                self.repair_window_size,
            ),
            _ => return Err("unknown schedule".into()),
        })
    }

    fn hierarchical_plan(
        &self,
        candidates: Vec<Candidate>,
    ) -> Result<HierarchicalDealSchedule, String> {
        if self.partition != Partition::Dealt {
            return Err("hierarchical_deal supports dealt partition only".into());
        }
        if self.final_order == FinalOrder::ByHand {
            return Err("hierarchical_deal final window uses retrieval order".into());
        }
        HierarchicalDealSchedule::new(
            candidates,
            self.window_size,
            self.quota
                .ok_or("quota is required for hierarchical_deal")?,
            self.second_quota,
            self.top_k,
        )
    }

    fn deal_plan(&self, name: &str, candidates: Vec<Candidate>) -> Result<DealSchedule, String> {
        let plan = if name == "top_window" {
            DealSchedule::top_window(candidates, self.window_size, self.top_k)?
        } else {
            DealSchedule::with_partition_seed(
                candidates,
                self.window_size,
                self.quota.ok_or("quota is required for deal")?,
                self.top_k,
                self.partition,
                self.seed.unwrap_or(0),
            )?
        };
        Ok(plan
            .with_final_order(self.final_order)
            .with_repair_min_replacements(self.repair_min_replacements))
    }
}
