use barnardia_core::Window;

use super::HttpRanker;
use crate::CallRecord;
impl HttpRanker {
    pub(super) fn request_fingerprint(&self, query: &str, window: &Window) -> String {
        let body =
            serde_json::to_vec(&self.request_body(query, window).1).expect("JSON values serialize");
        let endpoint = self.config.base_url.trim_end_matches('/').as_bytes();
        let mut digest = ring::digest::Context::new(&ring::digest::SHA256);
        digest.update(b"barnardia-http-request-v2\0");
        if self.request_profile.retry_invalid_ranking {
            digest.update(b"retry-invalid-ranking-v1\0");
        }
        if self.fallback_to_permutation {
            if self.request_profile.first_tokens.is_some() {
                let alternate = self.permutation_ranker();
                let fallback = serde_json::to_vec(&alternate.request_body(query, window).1)
                    .expect("JSON values serialize");
                digest.update(b"fallback-to-permutation-v2\0");
                digest.update(&(fallback.len() as u64).to_be_bytes());
                digest.update(&fallback);
            } else {
                digest.update(b"fallback-to-permutation-v1\0");
                digest.update(&[u8::from(self.config.structured)]);
                digest.update(&self.config.max_tokens.to_be_bytes());
            }
        }
        if let Some(config) = &self.tokenize {
            digest.update(b"vllm-preflight-v1\0");
            digest.update(&serde_json::to_vec(config).expect("tokenize config serializes"));
        }
        digest.update(&(endpoint.len() as u64).to_be_bytes());
        digest.update(endpoint);
        digest.update(&[u8::from(self.config.best_effort)]);
        digest.update(&(self.config.max_response_bytes as u64).to_be_bytes());
        digest.update(&body);
        digest
            .finish()
            .as_ref()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    /// Verify all sent calls have matching request fingerprints. Legacy traces
    /// and records with unknown send state fail closed.
    pub fn verify_call_fingerprints(
        &self,
        query: &str,
        calls: &[CallRecord],
    ) -> Result<(), String> {
        let mut verified = 0;
        for call in calls {
            match call.sent {
                Some(false) if !call.preflight.as_ref().is_some_and(|p| p.sent) => {}
                None => return Err("cannot verify call with unknown send status".into()),
                Some(_) => {
                    let recorded = call
                        .request_fingerprint
                        .as_deref()
                        .ok_or("call fingerprint unavailable")?;
                    if recorded != self.request_fingerprint(query, &call.window) {
                        return Err("call fingerprint does not match request".into());
                    }
                    verified += 1;
                }
            }
        }
        if verified == 0 {
            return Err("no sent call fingerprints to verify".into());
        }
        Ok(())
    }
}
