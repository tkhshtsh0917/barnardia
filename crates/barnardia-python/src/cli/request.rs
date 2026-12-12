use std::time::Duration;

use barnardia_core::{truncate_candidate_texts, Candidate, FinalOrder, Partition};
use barnardia_runtime::{CallRecord, ExecutionLimits, HttpConfig, HttpRanker, ReservationBudget};
use serde::Deserialize;

use super::CliResult;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Request {
    #[serde(default)]
    pub(crate) query: Option<String>,
    #[serde(default)]
    pub(crate) schedule: Option<String>,
    #[serde(default)]
    pub(crate) stride: Option<usize>,
    pub(crate) candidates: Vec<Candidate>,
    pub(crate) window_size: usize,
    pub(crate) quota: Option<usize>,
    pub(crate) second_quota: Option<usize>,
    pub(crate) repair_window_size: Option<usize>,
    pub(crate) repair_min_replacements: Option<usize>,
    pub(crate) top_k: usize,
    #[serde(default)]
    pub(crate) partition: Partition,
    #[serde(default)]
    pub(crate) final_order: FinalOrder,
    pub(crate) seed: Option<u64>,
    #[serde(default)]
    pub(crate) calls: Option<Vec<CallRecord>>,
    #[serde(default)]
    pub(crate) max_calls: Option<usize>,
    #[serde(default)]
    pub(crate) deadline_ms: Option<u64>,
    #[serde(default)]
    pub(crate) max_candidate_chars: Option<usize>,
    pub(crate) truncate_candidate_chars: Option<usize>,
    pub(crate) max_request_bytes: Option<usize>,
    #[serde(default)]
    pub(crate) max_http_attempts: Option<usize>,
    #[serde(default)]
    pub(crate) max_retries: Option<usize>,
    pub(crate) max_concurrency: Option<usize>,
    pub(crate) parallel_cover: Option<bool>,
    pub(crate) verify_replay: Option<bool>,
    pub(crate) timeout_ms: Option<u64>,
    pub(crate) max_tokens: Option<u32>,
    pub(crate) max_response_bytes: Option<usize>,
    pub(crate) structured: Option<bool>,
    pub(crate) best_effort: Option<bool>,
    fallback_to_permutation: Option<bool>,
    pub(crate) request_profile: Option<barnardia_runtime::RequestProfile>,
    pub(crate) vllm_tokenize: Option<barnardia_runtime::tokenize::VllmTokenizeConfig>,
    pub(crate) reservation: Option<ReservationBudget>,
}

impl Request {
    pub(crate) fn parse(input: &str) -> CliResult<Self> {
        let mut request: Self = serde_json::from_str(input)?;

        if let Some(limit) = request.truncate_candidate_chars {
            truncate_candidate_texts(&mut request.candidates, limit);
        }

        Ok(request)
    }

    pub(crate) fn query(&self, error: &'static str) -> CliResult<&str> {
        self.query
            .as_deref()
            .filter(|q| !q.trim().is_empty())
            .ok_or(error.into())
    }

    pub(crate) fn calls(&self) -> CliResult<&[CallRecord]> {
        self.calls
            .as_deref()
            .ok_or("calls are required for replay".into())
    }

    pub(crate) fn http_ranker(&self, authenticate: bool) -> CliResult<HttpRanker> {
        let ranker = HttpRanker::new(HttpConfig {
            base_url: std::env::var("BARNARDIA_BASE_URL")?,
            model: std::env::var("BARNARDIA_MODEL")?,
            api_key: if authenticate {
                std::env::var("BARNARDIA_API_KEY").ok()
            } else {
                None
            },
            timeout: Duration::from_millis(self.timeout_ms.unwrap_or(120_000)),
            max_tokens: self.max_tokens.unwrap_or(1024),
            max_response_bytes: self.max_response_bytes.unwrap_or(1_048_576),
            structured: self.structured.unwrap_or(true),
            best_effort: self.best_effort.unwrap_or(false),
        })?
        .with_optional_vllm_tokenize(self.vllm_tokenize.clone())?
        .with_request_profile(self.request_profile.clone())
        .with_permutation_fallback(self.fallback_to_permutation.unwrap_or(false));

        Ok(ranker)
    }

    pub(crate) fn limits(&self) -> ExecutionLimits {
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
            cancellation: None,
        }
    }
}
