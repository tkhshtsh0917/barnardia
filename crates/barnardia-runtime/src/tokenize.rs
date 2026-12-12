//! Validation helpers for the opt-in vLLM tokenization preflight.

use serde::{Deserialize, Serialize};

/// Limits for a vLLM tokenization endpoint on the generation endpoint's origin.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VllmTokenizeConfig {
    pub url: String,
    pub max_context_tokens: u64,
    pub max_preflight_attempts: usize,
}

#[derive(Debug, Deserialize)]
struct Response {
    count: u64,
    max_model_len: u64,
    tokens: Vec<u64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct TokenCount {
    pub count: u64,
    pub max_model_len: u64,
}

impl VllmTokenizeConfig {
    pub(crate) fn validate(&self, base_url: &str) -> Result<(), &'static str> {
        let base = reqwest::Url::parse(base_url).map_err(|_| "invalid base URL")?;
        let url = reqwest::Url::parse(&self.url).map_err(|_| "invalid tokenize URL")?;
        if !matches!(url.scheme(), "http" | "https")
            || url.host_str().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
            || url.origin() != base.origin()
        {
            return Err("tokenize URL must be an HTTP(S) URL on the generation origin without credentials, query or fragment");
        }
        if self.max_context_tokens == 0 || self.max_preflight_attempts == 0 {
            return Err("tokenize context and attempt limits must be positive");
        }
        Ok(())
    }

    pub(crate) fn check_response(
        &self,
        bytes: &[u8],
        max_output: u32,
        reserved_input: Option<u64>,
    ) -> Result<TokenCount, &'static str> {
        let response: Response =
            serde_json::from_slice(bytes).map_err(|_| "invalid tokenize response")?;
        if u64::try_from(response.tokens.len()).ok() != Some(response.count) {
            return Err("tokenize count does not match tokens");
        }
        if response
            .count
            .checked_add(u64::from(max_output))
            .is_none_or(|total| total > self.max_context_tokens.min(response.max_model_len))
        {
            return Err("tokenize context limit exceeded");
        }
        if reserved_input.is_some_and(|reserved| response.count > reserved) {
            return Err("tokenize count exceeds input reservation");
        }
        Ok(TokenCount {
            count: response.count,
            max_model_len: response.max_model_len,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> VllmTokenizeConfig {
        VllmTokenizeConfig {
            url: "http://localhost:8000/tokenize".into(),
            max_context_tokens: 5,
            max_preflight_attempts: 1,
        }
    }

    #[test]
    fn origin_and_url_are_checked() {
        let mut c = config();
        assert!(c.validate("http://localhost:8000/v1").is_ok());
        for url in [
            "http://evil:8000/tokenize",
            "http://localhost:8001/tokenize",
            "http://user@localhost:8000/tokenize",
            "http://localhost:8000/tokenize?key=x",
            "http://localhost:8000/tokenize#x",
        ] {
            c.url = url.into();
            assert!(c.validate("http://localhost:8000/v1").is_err(), "{url}");
        }
    }

    #[test]
    fn checks_count_context_and_reservation() {
        let c = config();
        let ok = br#"{"count":3,"max_model_len":5,"tokens":[1,2,3]}"#;
        assert_eq!(c.check_response(ok, 2, Some(3)).unwrap().count, 3);
        assert!(c.check_response(ok, 3, Some(3)).is_err());
        assert!(c.check_response(ok, 2, Some(2)).is_err());
        assert!(c
            .check_response(br#"{"count":2,"max_model_len":5,"tokens":[1]}"#, 1, None)
            .is_err());
        assert!(c
            .check_response(br#"{"count":-1,"max_model_len":5,"tokens":[]}"#, 1, None)
            .is_err());
        assert!(c
            .check_response(br#"{"count":0,"max_model_len":0,"tokens":[]}"#, 1, None)
            .is_err());
    }
}
