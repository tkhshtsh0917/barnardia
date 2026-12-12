use std::time::Duration;

use barnardia_core::Observation;

use super::{CancellationToken, HttpRanker};

impl HttpRanker {
    pub(super) fn retry_policy(&self, observation: &Observation) -> (bool, Option<Duration>) {
        match observation {
            Observation::Failed(reason) => {
                let (status, detail) = reason.split_once("; ").unwrap_or((reason, ""));
                let retryable_status = [
                    "HTTP status 429",
                    "HTTP status 502",
                    "HTTP status 503",
                    "HTTP status 504",
                ]
                .contains(&status)
                    && detail != "invalid Retry-After";
                let retryable_ranking = self.request_profile.retry_invalid_ranking
                    && self.request_profile.first_tokens.is_none()
                    && [
                        "invalid ranking JSON",
                        "ranking must contain every local ID exactly once",
                        "chat completion did not finish normally",
                    ]
                    .contains(&reason.as_str());
                let retryable = retryable_status || retryable_ranking;
                let delay = detail
                    .strip_prefix("retry-after-ms=")
                    .and_then(|value| value.parse::<u64>().ok())
                    .map(Duration::from_millis);
                (retryable, delay)
            }
            _ => (false, None),
        }
    }

    pub(super) fn wait_for_retry(
        &self,
        delay: Duration,
        cancellation: Option<&CancellationToken>,
        batch_failure: Option<&CancellationToken>,
    ) -> bool {
        if cancellation.is_some() || batch_failure.is_some() {
            self.runtime.block_on(async {
                let wait = tokio::time::sleep(delay);
                let user_stop = wait_for_stop(cancellation);
                let batch_stop = wait_for_stop(batch_failure);
                futures_util::pin_mut!(wait, user_stop, batch_stop);
                let stopped = futures_util::future::select(user_stop, batch_stop);
                let _ = futures_util::future::select(wait, stopped).await;
            });
            ![cancellation, batch_failure]
                .into_iter()
                .flatten()
                .any(CancellationToken::is_cancelled)
        } else {
            std::thread::sleep(delay);
            true
        }
    }
}

async fn wait_for_stop(token: Option<&CancellationToken>) {
    match token {
        Some(token) => token.cancelled().await,
        None => std::future::pending().await,
    }
}

pub(super) fn retry_delay(
    retry: usize,
    server_delay: Option<Duration>,
    jitter_ms: u64,
) -> Duration {
    Duration::from_millis(250)
        .saturating_mul(1u32 << retry.min(5))
        .max(server_delay.unwrap_or(Duration::ZERO))
        .saturating_add(Duration::from_millis(jitter_ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_delay_respects_server_minimum_and_adds_jitter() {
        assert_eq!(retry_delay(0, None, 0), Duration::from_millis(250));
        assert_eq!(
            retry_delay(1, Some(Duration::from_secs(3)), 100),
            Duration::from_millis(3100)
        );
        assert_eq!(retry_delay(usize::MAX, None, 0), Duration::from_secs(8));
    }
}
