mod concurrency;
mod deal;
mod fingerprint;
mod generation;
mod parallel;
mod preflight;
mod request_body;
mod response;
mod retry;
mod sequential;
mod transport;
mod window;

use std::sync::Arc;
use std::time::Duration;

pub use concurrency::CancellationToken;
use concurrency::ConcurrencyGate;
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::tokenize;

/// Configuration for an OpenAI-compatible chat completions endpoint.
#[derive(Clone)]
pub struct HttpConfig {
    /// API base URL, including the version path such as `/v1`.
    pub base_url: String,
    /// Provider model identifier.
    pub model: String,
    /// Optional bearer token for the endpoint.
    pub api_key: Option<String>,
    /// Per-attempt timeout, subject to the query deadline.
    pub timeout: Duration,
    /// Maximum generation tokens requested for a permutation.
    pub max_tokens: u32,
    /// Maximum number of response body bytes read from the provider.
    pub max_response_bytes: usize,
    /// Request a JSON Schema response for permutation ranking.
    pub structured: bool,
    /// Preserve valid IDs from malformed permutations as a partial observation.
    pub best_effort: bool,
}

/// An HTTP ranker with a reusable connection pool.
#[derive(Clone)]
pub struct HttpRanker {
    client: Client,
    runtime: Arc<tokio::runtime::Runtime>,
    gate: Arc<ConcurrencyGate>,
    config: HttpConfig,
    tokenize: Option<tokenize::VllmTokenizeConfig>,
    request_profile: RequestProfile,
    fallback_to_permutation: bool,
}

/// Optional chat-completions request fields for a provider or model.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct RequestProfile {
    /// Omit temperature when the selected model does not accept it.
    pub omit_temperature: bool,
    /// Optional generation temperature, between 0 and 2 inclusive.
    pub temperature: Option<f64>,
    /// Optional reasoning effort for compatible chat-completions endpoints.
    pub reasoning_effort: Option<String>,
    /// Optional chat template thinking-mode setting for compatible endpoints.
    pub enable_thinking: Option<bool>,
    /// Omit the uniqueItems schema keyword for providers that reject it.
    pub omit_schema_unique_items: bool,
    /// Omit array length constraints where the provider does not support them.
    pub omit_schema_array_bounds: bool,
    /// Send the output bound as max_completion_tokens instead of max_tokens.
    pub max_completion_tokens: bool,
    /// Ordered output token strings for first-token ranking. The caller must
    /// verify each string is a single token at the exact model output prefix.
    pub first_tokens: Option<Vec<String>>,
    /// Optional vLLM vocabulary IDs to score, corresponding to first_tokens.
    pub first_token_ids: Option<Vec<u32>>,
    /// Number of top logprobs to request for first-token ranking, up to 20.
    pub top_logprobs: Option<u8>,
    /// Retry malformed permutation responses within the existing retry budget.
    pub retry_invalid_ranking: bool,
}

/// Reusable HTTP connection pool shared by rankers and requests.
#[derive(Clone)]
pub struct HttpClient {
    client: Client,
    runtime: Arc<tokio::runtime::Runtime>,
    gate: Arc<ConcurrencyGate>,
}

impl HttpClient {
    pub fn new() -> Result<Self, String> {
        Self::with_max_inflight(usize::MAX)
    }

    /// Limit simultaneous HTTP attempts across all rankers sharing this client.
    pub fn with_max_inflight(maximum: usize) -> Result<Self, String> {
        if maximum == 0 {
            return Err("max_inflight must be positive".into());
        }
        let client = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()
            .map_err(|_| "failed to construct HTTP client")?;
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .map_err(|_| "failed to construct HTTP runtime")?;
        Ok(Self {
            client,
            runtime: Arc::new(runtime),
            gate: Arc::new(ConcurrencyGate::new(maximum)),
        })
    }
}

impl HttpRanker {
    /// Configure optional wire-level request fields.
    pub fn with_request_profile(mut self, profile: Option<RequestProfile>) -> Self {
        self.request_profile = profile.unwrap_or_default();
        self
    }
    /// Try one permutation completion when an accepted first-token response
    /// lacks usable logprobs. Available for scheduled execution without preflight.
    pub fn with_permutation_fallback(mut self, enabled: bool) -> Self {
        self.fallback_to_permutation = enabled;
        self
    }

    /// Enable vLLM tokenization preflight on the same origin as generation.
    pub fn with_vllm_tokenize(
        mut self,
        config: tokenize::VllmTokenizeConfig,
    ) -> Result<Self, String> {
        config.validate(&self.config.base_url)?;
        self.tokenize = Some(config);
        Ok(self)
    }

    /// Enable preflight when a profile is supplied.
    pub fn with_optional_vllm_tokenize(
        self,
        config: Option<tokenize::VllmTokenizeConfig>,
    ) -> Result<Self, String> {
        match config {
            Some(config) => self.with_vllm_tokenize(config),
            None => Ok(self),
        }
    }
    /// Create a ranker. The base URL must include the API version path.
    pub fn new(config: HttpConfig) -> Result<Self, String> {
        Self::with_client(config, &HttpClient::new()?)
    }

    /// Construct a ranker using a reusable client and its connection pool.
    pub fn with_client(config: HttpConfig, client: &HttpClient) -> Result<Self, String> {
        if config.model.trim().is_empty()
            || config.max_tokens == 0
            || config.timeout.is_zero()
            || config.max_response_bytes == 0
        {
            return Err("model, timeout, max_tokens, and max_response_bytes must be set".into());
        }
        let url = reqwest::Url::parse(&config.base_url).map_err(|_| "invalid base URL")?;
        if !matches!(url.scheme(), "http" | "https")
            || url.host_str().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(
                "base URL must be an HTTP(S) URL without credentials, query or fragment".into(),
            );
        }
        Ok(Self {
            client: client.client.clone(),
            runtime: client.runtime.clone(),
            gate: client.gate.clone(),
            config,
            tokenize: None,
            request_profile: RequestProfile::default(),
            fallback_to_permutation: false,
        })
    }
}
