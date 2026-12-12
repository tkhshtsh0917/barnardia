use std::time::{Duration, Instant, SystemTime};

use barnardia_core::{Observation, Window};

use super::{CancellationToken, HttpRanker};
use crate::{CallRecord, Usage};
impl HttpRanker {
    /// Rank one window. Invalid or incomplete responses become failed observations.
    pub fn rank(&self, query: &str, window: &Window) -> Observation {
        if let Some(reason) = self.request_profile_error() {
            return Observation::Failed(reason.into());
        }
        if let Some(reason) = self.first_token_error(window) {
            return Observation::Failed(reason.into());
        }
        if self.tokenize.is_some() {
            return Observation::Failed("tokenize preflight requires a limited execution".into());
        }
        let started = Instant::now();
        let Some(_permit) = self.gate.acquire(started, self.config.timeout, None) else {
            return Observation::Failed("deadline exhausted waiting for HTTP permit".into());
        };
        let mut usage = None;
        self.call_completion(
            query,
            window,
            self.config
                .timeout
                .saturating_sub(started.elapsed())
                .max(Duration::from_nanos(1)),
            &mut usage,
            None,
        )
        .observation
    }

    pub(super) fn call_completion(
        &self,
        query: &str,
        window: &Window,
        timeout: Duration,
        usage: &mut Option<Usage>,
        cancellation: Option<&CancellationToken>,
    ) -> CallRecord {
        let result = self.runtime.block_on(async {
            let request = self.send_completion(query, window, usage, timeout);
            if let Some(token) = cancellation {
                let cancelled = token.cancelled();
                futures_util::pin_mut!(request, cancelled);
                match futures_util::future::select(request, cancelled).await {
                    futures_util::future::Either::Left((result, _)) => result,
                    futures_util::future::Either::Right(_) => Err("request cancelled".into()),
                }
            } else {
                request.await
            }
        });
        let observation = match result {
            Ok(observation) => observation,
            Err(reason) => Observation::Failed(reason),
        };
        CallRecord {
            window: window.clone(),
            observation,
            usage: usage.clone(),
            sent: Some(true),
            attempts: Vec::new(),
            preflight: None,
            request_fingerprint: Some(self.request_fingerprint(query, window)),
        }
    }

    async fn send_completion(
        &self,
        query: &str,
        window: &Window,
        usage: &mut Option<Usage>,
        timeout: Duration,
    ) -> Result<Observation, String> {
        let (local_ids, body) = self.request_body(query, window);
        let url = format!(
            "{}/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );
        let mut request = self.client.post(url).timeout(timeout).json(&body);
        if let Some(key) = &self.config.api_key {
            request = request.bearer_auth(key);
        }
        let mut response = request.send().await.map_err(|error| {
            if error.is_timeout() {
                "HTTP request timed out"
            } else {
                "HTTP request failed"
            }
            .to_string()
        })?;
        if !response.status().is_success() {
            let status = status_error(&response);
            if matches!(response.status().as_u16(), 400 | 422)
                && (self.config.structured || self.fallback_to_permutation)
            {
                if let Ok(body) = read_response(&mut response, self.config.max_response_bytes).await
                {
                    if self.fallback_to_permutation
                        && self.request_profile.first_tokens.is_some()
                        && rejects_logprobs(&body)
                    {
                        return Err("provider rejected logprobs as unsupported".into());
                    }
                    if let Some(detail) = schema_error(&body) {
                        return Err(format!("{status}; {detail}"));
                    }
                }
            }
            return Err(status);
        }
        let bytes = read_response(&mut response, self.config.max_response_bytes).await?;
        self.parse_response(&bytes, window, local_ids, usage)
    }
}

fn rejects_logprobs(body: &[u8]) -> bool {
    let Ok(body) = serde_json::from_slice::<serde_json::Value>(body) else {
        return false;
    };
    let error = &body["error"];
    error["code"].as_str() == Some("unsupported_parameter")
        && matches!(
            error["param"].as_str(),
            Some("logprobs" | "top_logprobs" | "logprob_token_ids" | "return_tokens_as_token_ids")
        )
}

// Report recognized schema errors without recording arbitrary provider text.
fn schema_error(body: &[u8]) -> Option<&'static str> {
    let body: serde_json::Value = serde_json::from_slice(body).ok()?;
    let error = &body["error"];
    match (error["code"].as_str(), error["param"].as_str()) {
        (Some("invalid_json_schema"), _) => Some("code=invalid_json_schema"),
        (Some("unsupported_parameter"), Some("response_format")) => {
            Some("code=unsupported_parameter; param=response_format")
        }
        (_, Some("response_format")) => Some("param=response_format"),
        _ => None,
    }
}

async fn read_response(response: &mut reqwest::Response, limit: usize) -> Result<Vec<u8>, String> {
    if response.content_length().is_some_and(|n| n > limit as u64) {
        return Err("response byte limit exceeded".into());
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        if error.is_timeout() {
            "HTTP request timed out"
        } else {
            "failed to read chat completion response"
        }
    })? {
        if chunk.len() > limit.saturating_sub(bytes.len()) {
            return Err("response byte limit exceeded".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

fn status_error(response: &reqwest::Response) -> String {
    let status = response.status().as_u16();
    if let Some(value) = response.headers().get(reqwest::header::RETRY_AFTER) {
        let delay = value.to_str().ok().and_then(|value| {
            value
                .parse::<u64>()
                .ok()
                .map(Duration::from_secs)
                .or_else(|| {
                    httpdate::parse_http_date(value).ok().map(|date| {
                        date.duration_since(SystemTime::now())
                            .unwrap_or(Duration::ZERO)
                    })
                })
        });
        return match delay.and_then(|delay| u64::try_from(delay.as_millis()).ok()) {
            Some(ms) => format!("HTTP status {status}; retry-after-ms={ms}"),
            None => format!("HTTP status {status}; invalid Retry-After"),
        };
    }
    format!("HTTP status {status}")
}
