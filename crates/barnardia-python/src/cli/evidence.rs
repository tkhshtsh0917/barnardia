//! Offline evidence selection over caller-supplied scores.

use barnardia_core::{metrics, selection};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Mmr {
        candidates: Vec<(String, f64)>,
        similarities: Vec<Vec<f64>>,
        k: usize,
        lambda: f64,
    },
    FacilityLocation {
        candidates: Vec<(String, f64)>,
        coverage: Vec<Vec<f64>>,
        reference_weights: Vec<f64>,
        k: usize,
        tradeoff: f64,
    },
    Xquad {
        candidates: Vec<(String, f64)>,
        coverage: Vec<Vec<f64>>,
        intent_probabilities: Vec<f64>,
        k: usize,
        lambda: f64,
    },
    RequiredCoverage {
        candidates: Vec<(String, f64)>,
        coverage: Vec<Vec<bool>>,
        token_costs: Vec<u64>,
        #[serde(default)]
        pinned_ids: Vec<String>,
        max_tokens: u64,
        k: usize,
    },
    UdcgFixed {
        utilities: Vec<(String, f64)>,
        k: usize,
        gamma: Option<f64>,
    },
}

pub fn run(input: &str) -> Result<String, Box<dyn std::error::Error>> {
    let ids = match serde_json::from_str(input)? {
        Request::Mmr {
            candidates,
            similarities,
            k,
            lambda,
        } => Some(selection::select_mmr(
            &candidates,
            &similarities,
            k,
            lambda,
        )?),
        Request::FacilityLocation {
            candidates,
            coverage,
            reference_weights,
            k,
            tradeoff,
        } => Some(selection::select_facility_location(
            &candidates,
            &coverage,
            &reference_weights,
            k,
            tradeoff,
        )?),
        Request::Xquad {
            candidates,
            coverage,
            intent_probabilities,
            k,
            lambda,
        } => Some(selection::select_xquad(
            &candidates,
            &coverage,
            &intent_probabilities,
            k,
            lambda,
        )?),
        Request::RequiredCoverage {
            candidates,
            coverage,
            token_costs,
            pinned_ids,
            max_tokens,
            k,
        } => selection::complete_required_coverage(
            &candidates,
            &coverage,
            &token_costs,
            max_tokens,
            k,
            &pinned_ids,
        )?,
        Request::UdcgFixed {
            utilities,
            k,
            gamma,
        } => Some(metrics::select_udcg_fixed(
            &utilities,
            k,
            gamma.unwrap_or(1.0 / 3.0),
        )?),
    };

    Ok(serde_json::json!({ "ids": ids }).to_string())
}
