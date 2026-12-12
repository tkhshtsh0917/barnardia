use super::fixtures::{ranker, schedule, server};
use barnardia_core::{Candidate, DealSchedule};
use std::time::Duration;

#[test]
fn request_fingerprints_detect_query_window_and_profile_changes() {
    let url = server(
        r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D2\",\"D1\"]}"},"finish_reason":"stop"}]}"#,
        "200 OK",
    );
    let client = ranker(url.clone());

    let execution = client.execute("question", &schedule());

    assert!(execution.result.complete);
    assert!(client
        .verify_call_fingerprints("question", &execution.calls)
        .is_ok());
    assert!(client
        .verify_call_fingerprints("different question", &execution.calls)
        .is_err());
    let mut changed = execution.calls.clone();
    changed[0].window.candidates[0].text = "changed".into();
    assert!(client
        .verify_call_fingerprints("question", &changed)
        .is_err());
    let mut missing = execution.calls.clone();
    missing[0].request_fingerprint = None;
    assert!(client
        .verify_call_fingerprints("question", &missing)
        .is_err());
    let mut unknown = execution.calls.clone();
    unknown[0].sent = None;
    assert!(client
        .verify_call_fingerprints("question", &unknown)
        .is_err());
    let changed_profile =
        ranker(url.clone()).with_request_profile(Some(barnardia_runtime::RequestProfile {
            reasoning_effort: Some("none".into()),
            omit_temperature: false,
            temperature: None,
            enable_thinking: None,
            omit_schema_unique_items: false,
            omit_schema_array_bounds: false,
            max_completion_tokens: true,
            first_tokens: None,
            first_token_ids: None,
            top_logprobs: None,
            retry_invalid_ranking: false,
        }));
    assert!(changed_profile
        .verify_call_fingerprints("question", &execution.calls)
        .is_err());
    let retry_profile = ranker(url).with_request_profile(Some(barnardia_runtime::RequestProfile {
        retry_invalid_ranking: true,
        ..Default::default()
    }));
    assert!(retry_profile
        .verify_call_fingerprints("question", &execution.calls)
        .is_err());
    let other = ranker("http://127.0.0.1:1234/v1".into());
    assert!(other
        .verify_call_fingerprints("question", &execution.calls)
        .is_err());
}

#[test]
fn recorded_observations_replay_and_reject_modified_windows() {
    use barnardia_core::Observation;
    use barnardia_runtime::{replay, CallRecord};

    let plan = schedule();
    let window = plan.preliminary_windows()[0].clone();
    let record = CallRecord {
        window,
        observation: Observation::Complete(vec!["external-b".into(), "external-a".into()]),
        usage: None,
        sent: Some(false),
        attempts: Vec::new(),
        preflight: None,
        request_fingerprint: None,
    };
    let result = replay(&plan, std::slice::from_ref(&record)).unwrap();

    assert_eq!(result.ids, ["external-b", "external-a"]);
    assert!(result.complete);

    let mut altered = record;
    altered.window.candidates[0].text = "changed".into();
    assert!(replay(&plan, &[altered]).is_err());
}

#[test]
fn legacy_deal_final_order_replays_only_with_matching_policy() {
    use barnardia_core::{FinalOrder, Observation};
    use barnardia_runtime::{replay, CallRecord};
    let candidates: Vec<Candidate> = (0..8)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let legacy = DealSchedule::new(candidates.clone(), 4, 2, 4)
        .unwrap()
        .with_final_order(FinalOrder::ByHand);
    let mut calls: Vec<CallRecord> = legacy
        .preliminary_windows()
        .iter()
        .map(|window| CallRecord {
            window: window.clone(),
            observation: Observation::Complete(
                window
                    .candidates
                    .iter()
                    .rev()
                    .map(|c| c.id.clone())
                    .collect(),
            ),
            usage: None,
            sent: Some(false),
            attempts: vec![],
            preflight: None,
            request_fingerprint: None,
        })
        .collect();
    let observations: Vec<Observation> =
        calls.iter().map(|call| call.observation.clone()).collect();
    let window = legacy.final_window(&observations).unwrap().unwrap();
    calls.push(CallRecord {
        observation: Observation::Complete(
            window.candidates.iter().map(|c| c.id.clone()).collect(),
        ),
        window,
        usage: None,
        sent: Some(false),
        attempts: vec![],
        preflight: None,
        request_fingerprint: None,
    });

    assert!(replay(&legacy, &calls).unwrap().complete);
    let current = DealSchedule::new(candidates, 4, 2, 4).unwrap();
    assert!(replay(&current, &calls).is_err());
}

#[test]
fn replay_preserves_failure_and_rejects_extra_calls() {
    use barnardia_core::Observation;
    use barnardia_runtime::{replay, CallRecord};

    let plan = schedule();
    let record = CallRecord {
        window: plan.preliminary_windows()[0].clone(),
        observation: Observation::Failed("timeout".into()),
        usage: None,
        sent: Some(false),
        attempts: Vec::new(),
        preflight: None,
        request_fingerprint: None,
    };
    let result = replay(&plan, std::slice::from_ref(&record)).unwrap();

    assert!(!result.complete);
    assert!(result.reason.unwrap().contains("timeout"));
    assert!(replay(&plan, &[record.clone(), record]).is_err());
}

#[test]
fn exhausted_limits_produce_replayable_fallback_without_network() {
    use barnardia_runtime::{replay, ExecutionLimits};

    let plan = schedule();
    let client = ranker("http://127.0.0.1:1/v1".into());
    for limits in [
        ExecutionLimits {
            max_calls: 1,
            deadline: Duration::from_secs(1),
            max_candidate_chars: 100,
            max_request_bytes: usize::MAX,
            max_http_attempts: 1,
            max_retries: 0,
            max_concurrency: 0,
            reservation: None,
            cancellation: None,
        },
        ExecutionLimits {
            max_calls: 0,
            deadline: Duration::from_secs(1),
            max_candidate_chars: 100,
            max_request_bytes: usize::MAX,
            max_http_attempts: 1,
            max_retries: 0,
            max_concurrency: 5,
            reservation: None,
            cancellation: None,
        },
        ExecutionLimits {
            max_calls: 1,
            deadline: Duration::ZERO,
            max_candidate_chars: 100,
            max_request_bytes: usize::MAX,
            max_http_attempts: 1,
            max_retries: 0,
            max_concurrency: 5,
            reservation: None,
            cancellation: None,
        },
        ExecutionLimits {
            max_calls: 1,
            deadline: Duration::from_secs(1),
            max_candidate_chars: 0,
            max_request_bytes: usize::MAX,
            max_http_attempts: 1,
            max_retries: 0,
            max_concurrency: 5,
            reservation: None,
            cancellation: None,
        },
    ] {
        let execution = client.execute_with_limits("question", &plan, &limits);
        assert!(!execution.result.complete);
        assert_eq!(execution.result.ids, ["external-a", "external-b"]);
        let replayed = replay(&plan, &execution.calls).unwrap();
        assert_eq!(replayed, execution.result);
    }
}
