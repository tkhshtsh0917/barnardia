use std::time::Duration;

use barnardia_core::{truncate_candidate_texts, Candidate, FinalOrder, Partition};
use barnardia_runtime::{
    CancellationToken, ExecutionLimits, HttpClient, HttpConfig, HttpRanker, ReservationBudget,
};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    pub(super) query: String,
    pub(super) schedule: Option<String>,
    pub(super) stride: Option<usize>,
    pub(super) candidates: Vec<Candidate>,
    pub(super) window_size: usize,
    pub(super) quota: Option<usize>,
    pub(super) second_quota: Option<usize>,
    pub(super) repair_window_size: Option<usize>,
    pub(super) repair_min_replacements: Option<usize>,
    pub(super) top_k: usize,
    #[serde(default)]
    pub(super) partition: Partition,
    #[serde(default)]
    pub(super) final_order: FinalOrder,
    pub(super) seed: Option<u64>,
    max_calls: Option<usize>,
    deadline_ms: Option<u64>,
    max_candidate_chars: Option<usize>,
    truncate_candidate_chars: Option<usize>,
    max_request_bytes: Option<usize>,
    max_http_attempts: Option<usize>,
    max_retries: Option<usize>,
    max_concurrency: Option<usize>,
    pub(super) parallel_cover: Option<bool>,
    timeout_ms: Option<u64>,
    max_tokens: Option<u32>,
    max_response_bytes: Option<usize>,
    structured: Option<bool>,
    best_effort: Option<bool>,
    fallback_to_permutation: Option<bool>,
    request_profile: Option<barnardia_runtime::RequestProfile>,
    vllm_tokenize: Option<barnardia_runtime::tokenize::VllmTokenizeConfig>,
    reservation: Option<ReservationBudget>,
}

impl Request {
    pub(super) fn parse(request_json: &str) -> Result<Self, String> {
        let mut request: Self =
            serde_json::from_str(request_json).map_err(|error| error.to_string())?;
        if let Some(limit) = request.truncate_candidate_chars {
            truncate_candidate_texts(&mut request.candidates, limit);
        }
        if request.query.trim().is_empty() {
            return Err("query is required".into());
        }
        Ok(request)
    }

    pub(super) fn limits(&self, cancellation: Option<CancellationToken>) -> ExecutionLimits {
        ExecutionLimits {
            max_calls: self.max_calls.unwrap_or(usize::MAX),
            deadline: self
                .deadline_ms
                .map(Duration::from_millis)
                .unwrap_or(Duration::MAX),
            max_candidate_chars: self.max_candidate_chars.unwrap_or(usize::MAX),
            max_request_bytes: self.max_request_bytes.unwrap_or(usize::MAX),
            max_http_attempts: self.max_http_attempts.unwrap_or(usize::MAX),
            max_retries: self.max_retries.unwrap_or(0),
            max_concurrency: self.max_concurrency.unwrap_or(5),
            reservation: self.reservation.clone(),
            cancellation,
        }
    }

    pub(super) fn ranker(
        &self,
        base_url: String,
        model: String,
        api_key: Option<String>,
        client: &HttpClient,
    ) -> Result<HttpRanker, String> {
        HttpRanker::with_client(
            HttpConfig {
                base_url,
                model,
                api_key,
                timeout: Duration::from_millis(self.timeout_ms.unwrap_or(120_000)),
                max_tokens: self.max_tokens.unwrap_or(1024),
                max_response_bytes: self.max_response_bytes.unwrap_or(1_048_576),
                structured: self.structured.unwrap_or(true),
                best_effort: self.best_effort.unwrap_or(false),
            },
            client,
        )
        .and_then(|ranker| ranker.with_optional_vllm_tokenize(self.vllm_tokenize.clone()))
        .map(|ranker| {
            ranker
                .with_request_profile(self.request_profile.clone())
                .with_permutation_fallback(self.fallback_to_permutation.unwrap_or(false))
        })
    }
}
