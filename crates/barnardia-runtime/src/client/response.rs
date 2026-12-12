use std::collections::{HashMap, HashSet};

use barnardia_core::{Observation, Window};
use serde::Deserialize;

use super::HttpRanker;
use crate::Usage;

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct Choice {
    message: Message,
    finish_reason: Option<String>,
    logprobs: Option<ChoiceLogprobs>,
}

#[derive(Deserialize)]
struct ChoiceLogprobs {
    content: Option<Vec<TokenLogprobs>>,
}

#[derive(Deserialize)]
struct TokenLogprobs {
    top_logprobs: Vec<TokenProbability>,
}

#[derive(Deserialize)]
struct TokenProbability {
    token: String,
    logprob: f64,
}

#[derive(Deserialize)]
struct Message {
    content: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ranking {
    ranking: Vec<String>,
}

impl HttpRanker {
    pub(super) fn parse_response(
        &self,
        bytes: &[u8],
        window: &Window,
        local_ids: Vec<String>,
        usage: &mut Option<Usage>,
    ) -> Result<Observation, String> {
        let response: ChatResponse =
            serde_json::from_slice(bytes).map_err(|_| "invalid chat completion response")?;
        *usage = response.usage.clone();
        let choice = response
            .choices
            .first()
            .ok_or("chat completion has no choices")?;
        if self.request_profile.first_tokens.is_some() {
            self.parse_first_token(choice, window, local_ids)
        } else {
            self.parse_permutation(choice, window, &local_ids)
        }
    }

    fn parse_first_token(
        &self,
        choice: &Choice,
        window: &Window,
        local_ids: Vec<String>,
    ) -> Result<Observation, String> {
        if !matches!(choice.finish_reason.as_deref(), Some("stop" | "length")) {
            return Err("first-token completion did not finish normally".into());
        }
        let positions = choice
            .logprobs
            .as_ref()
            .and_then(|logprobs| logprobs.content.as_ref())
            .filter(|positions| !positions.is_empty())
            .ok_or("first-token logprobs unavailable")?;
        if positions.len() != 1 {
            return Err("expected exactly one output token position".into());
        }
        let keys: Vec<_> = if let Some(ids) = &self.request_profile.first_token_ids {
            ids.iter()
                .take(local_ids.len())
                .map(|id| format!("token_id:{id}"))
                .collect()
        } else {
            local_ids
        };
        let mut scores = HashMap::new();
        for item in &positions[0].top_logprobs {
            if !keys.contains(&item.token) {
                continue;
            }
            if !item.logprob.is_finite()
                || item.logprob > 0.0
                || item.logprob == -9999.0
                || scores.insert(item.token.as_str(), item.logprob).is_some()
            {
                return Err("invalid or duplicate token logprobs".into());
            }
        }
        let mut indices: Vec<usize> = (0..keys.len()).collect();
        if keys.iter().any(|id| !scores.contains_key(id.as_str())) {
            return Err("logprobs missing one or more candidate tokens".into());
        }
        indices.sort_by(|&a, &b| {
            scores[keys[b].as_str()]
                .total_cmp(&scores[keys[a].as_str()])
                .then(a.cmp(&b))
        });
        Ok(Observation::Complete(
            indices
                .into_iter()
                .map(|i| window.candidates[i].id.clone())
                .collect(),
        ))
    }

    fn parse_permutation(
        &self,
        choice: &Choice,
        window: &Window,
        local_ids: &[String],
    ) -> Result<Observation, String> {
        if choice.finish_reason.as_deref() != Some("stop") {
            return Err("chat completion did not finish normally".into());
        }
        let content = choice
            .message
            .content
            .as_deref()
            .ok_or("chat completion has no content")?;
        let text = content.trim();
        let text = if text.starts_with("```") && text.ends_with("```") {
            text.split_once('\n')
                .map(|(_, rest)| rest[..rest.len() - 3].trim())
                .ok_or("invalid fenced JSON")?
        } else {
            text
        };
        let ranking: Ranking = serde_json::from_str(text).map_err(|_| "invalid ranking JSON")?;
        let actual: HashSet<&str> = ranking.ranking.iter().map(String::as_str).collect();
        let expected: HashSet<&str> = local_ids.iter().map(String::as_str).collect();
        if ranking.ranking.len() != local_ids.len() || actual != expected {
            if self.config.best_effort {
                let indices: HashMap<&str, usize> = local_ids
                    .iter()
                    .enumerate()
                    .map(|(index, id)| (id.as_str(), index))
                    .collect();
                let mut seen = HashSet::new();
                let ids: Vec<String> = ranking
                    .ranking
                    .iter()
                    .filter_map(|id| {
                        let index = *indices.get(id.as_str())?;
                        if !seen.insert(index) {
                            return None;
                        }
                        Some(window.candidates[index].id.clone())
                    })
                    .collect();
                if !ids.is_empty() {
                    return Ok(Observation::Partial(ids));
                }
            }
            return Err("ranking must contain every local ID exactly once".into());
        }
        let indices: HashMap<&str, usize> = local_ids
            .iter()
            .enumerate()
            .map(|(index, id)| (id.as_str(), index))
            .collect();
        Ok(Observation::Complete(
            ranking
                .ranking
                .iter()
                .map(|id| window.candidates[indices[id.as_str()]].id.clone())
                .collect(),
        ))
    }
}
