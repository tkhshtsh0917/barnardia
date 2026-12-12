use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::{CancellationToken, HttpRanker};
use crate::tokenize::{TokenCount, VllmTokenizeConfig};
use crate::{ExecutionLimits, Reservations};

impl HttpRanker {
    pub(super) fn run_preflight(
        &self,
        body: &Value,
        limits: &ExecutionLimits,
        started: Instant,
        reservations: &Mutex<Reservations>,
        sent: &mut bool,
    ) -> Result<TokenCount, String> {
        let profile = self.tokenize.as_ref().expect("preflight is configured");
        let permit = self
            .gate
            .acquire(started, limits.deadline, limits.cancellation.as_ref())
            .ok_or("deadline or cancellation waiting for preflight permit")?;
        let mut request_body = json!({
            "model": body["model"], "messages": body["messages"],
            "add_generation_prompt": true, "add_special_tokens": false
        });
        if let Some(format) = body.get("response_format") {
            request_body["response_format"] = format.clone();
        }
        if let Some(kwargs) = body.get("chat_template_kwargs") {
            request_body["chat_template_kwargs"] = kwargs.clone();
        }
        if serde_json::to_vec(&request_body).map_or(true, |b| b.len() > limits.max_request_bytes) {
            return Err("preflight request byte limit exceeded".into());
        }
        let timeout = self
            .config
            .timeout
            .min(limits.deadline.saturating_sub(started.elapsed()));
        if timeout.is_zero()
            || limits
                .cancellation
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled)
        {
            return Err("preflight deadline or cancellation".into());
        }
        {
            let mut state = reservations.lock().unwrap_or_else(|e| e.into_inner());
            // Avoid sending candidate text when generation is already
            // known to be unaffordable. The actual send still reserves
            // again because another window may use the remaining budget.
            state.clone().reserve(limits)?;
            if state.preflight_attempts >= profile.max_preflight_attempts {
                return Err("preflight attempt budget exhausted".into());
            }
            state.preflight_attempts += 1;
        }
        *sent = true;
        let result = self
            .runtime
            .block_on(async {
                let operation = self.request_preflight(profile, &request_body, timeout, limits);
                if let Some(token) = &limits.cancellation {
                    let cancelled = token.cancelled();
                    futures_util::pin_mut!(operation, cancelled);
                    match futures_util::future::select(operation, cancelled).await {
                        futures_util::future::Either::Left((result, _)) => result,
                        futures_util::future::Either::Right(_) => Err("preflight cancelled"),
                    }
                } else {
                    operation.await
                }
            })
            .map_err(str::to_owned);
        drop(permit);
        result
    }

    async fn request_preflight(
        &self,
        profile: &VllmTokenizeConfig,
        request_body: &Value,
        timeout: Duration,
        limits: &ExecutionLimits,
    ) -> Result<TokenCount, &'static str> {
        let mut request = self
            .client
            .post(&profile.url)
            .timeout(timeout)
            .json(request_body);
        if let Some(key) = &self.config.api_key {
            request = request.bearer_auth(key);
        }
        let mut response = request
            .send()
            .await
            .map_err(|_| "preflight HTTP request failed")?;
        if !response.status().is_success() {
            return Err("preflight HTTP status error");
        }
        if response
            .content_length()
            .is_some_and(|n| n > self.config.max_response_bytes as u64)
        {
            return Err("preflight response byte limit exceeded");
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| "preflight response read failed")?
        {
            if chunk.len() > self.config.max_response_bytes.saturating_sub(bytes.len()) {
                return Err("preflight response byte limit exceeded");
            }
            bytes.extend_from_slice(&chunk);
        }
        profile.check_response(
            &bytes,
            self.requested_output_tokens(),
            limits.reservation.as_ref().map(|b| b.input_per_attempt),
        )
    }
}
