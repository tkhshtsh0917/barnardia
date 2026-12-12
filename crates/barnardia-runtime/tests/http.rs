//! HTTP runtime integration tests grouped by behavior.

#[path = "http/blitz.rs"]
mod blitz;
#[path = "http/budget.rs"]
mod budget;
#[path = "http/deadlines.rs"]
mod deadlines;
#[path = "http/deal.rs"]
mod deal;
#[path = "http/first_token.rs"]
mod first_token;
#[path = "http/fixtures.rs"]
mod fixtures;
#[path = "http/parallel_budget.rs"]
mod parallel_budget;
#[path = "http/preflight.rs"]
mod preflight;
#[path = "http/replay.rs"]
mod replay;
#[path = "http/responses.rs"]
mod responses;
#[path = "http/retry.rs"]
mod retry;
#[path = "http/sequential.rs"]
mod sequential;
