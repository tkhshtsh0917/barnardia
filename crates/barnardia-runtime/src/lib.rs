//! OpenAI-compatible HTTP ranking, execution, and deterministic replay.

mod budget;
mod client;
mod record;
mod replay;
pub mod tokenize;

pub use budget::{ExecutionLimits, ReservationBudget, ReservationPricing, Reservations};
pub use client::{CancellationToken, HttpClient, HttpConfig, HttpRanker, RequestProfile};
pub use record::{Attempt, CallRecord, Execution, PreflightRecord, Usage, UsageSummary};
pub use replay::{
    replay, replay_blitz, replay_blitz_with_cover, replay_graph, replay_hierarchical,
    replay_setwise, replay_sliding, replay_with_policy, replay_with_repair,
};
