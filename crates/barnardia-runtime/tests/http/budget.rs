use super::fixtures::{ranker, schedule, server};
use barnardia_core::Candidate;
use std::time::Duration;

#[test]
fn usage_summary_counts_attempts_and_unknowns_without_double_counting() {
    use barnardia_core::Observation;
    use barnardia_runtime::{Attempt, CallRecord, Usage, UsageSummary};

    let window = schedule().preliminary_windows()[0].clone();
    let observation = Observation::Failed("failure".into());
    let known = Usage {
        prompt_tokens: Some(10),
        completion_tokens: None,
        total_tokens: Some(12),
    };
    let calls = vec![
        CallRecord {
            window: window.clone(),
            observation: observation.clone(),
            usage: Some(known.clone()),
            sent: Some(true),
            preflight: None,
            request_fingerprint: None,
            attempts: vec![
                Attempt {
                    observation: observation.clone(),
                    usage: None,
                    elapsed_ms: None,
                    retry_wait_ms: None,
                },
                Attempt {
                    observation: observation.clone(),
                    usage: Some(known.clone()),
                    elapsed_ms: None,
                    retry_wait_ms: None,
                },
            ],
        },
        CallRecord {
            window: window.clone(),
            observation: observation.clone(),
            usage: None,
            sent: Some(false),
            attempts: vec![],
            preflight: None,
            request_fingerprint: None,
        },
        CallRecord {
            window: window.clone(),
            observation: observation.clone(),
            usage: None,
            sent: None,
            attempts: vec![],
            preflight: None,
            request_fingerprint: None,
        },
        CallRecord {
            window,
            observation,
            usage: Some(known),
            sent: Some(true),
            attempts: vec![],
            preflight: None,
            request_fingerprint: None,
        },
    ];
    let summary = UsageSummary::from_calls(&calls);

    assert_eq!(summary.known_prompt_tokens, 20);
    assert_eq!(summary.known_total_tokens, 24);
    assert_eq!(summary.unknown_prompt_attempts, 1);
    assert_eq!(summary.unknown_completion_attempts, 3);
    assert_eq!(summary.unknown_total_attempts, 1);
    assert_eq!(summary.unknown_send_calls, 1);
    assert!(!summary.overflowed);

    let mut overflow_calls = calls.clone();
    overflow_calls[0].attempts[1]
        .usage
        .as_mut()
        .unwrap()
        .prompt_tokens = Some(u64::MAX);
    let overflow = UsageSummary::from_calls(&overflow_calls);
    assert_eq!(overflow.known_prompt_tokens, u64::MAX);
    assert!(overflow.overflowed);

    let legacy: barnardia_runtime::Execution = serde_json::from_value(serde_json::json!({
        "result": schedule().finish(&[Observation::Failed("x".into())], None),
        "calls": []
    }))
    .unwrap();
    assert!(!legacy.usage_summary.available);
}

#[test]
fn failed_sent_attempt_keeps_its_token_reservation() {
    use barnardia_runtime::{ExecutionLimits, ReservationBudget};
    let url = server("{}", "503 Service Unavailable");
    let limits = ExecutionLimits {
        max_calls: 1,
        deadline: Duration::from_secs(2),
        max_candidate_chars: 100,
        max_request_bytes: usize::MAX,
        max_http_attempts: 2,
        max_retries: 1,
        max_concurrency: 5,
        reservation: Some(ReservationBudget {
            input_per_attempt: 100,
            output_per_attempt: 128,
            max_input: 100,
            max_output: 128,
            pricing: None,
        }),
        cancellation: None,
    };

    let execution = ranker(url).execute_with_limits("question", &schedule(), &limits);

    assert!(!execution.result.complete);
    assert_eq!(execution.calls[0].attempts.len(), 1);
    assert_eq!(execution.reservations.attempts, 1);
    assert_eq!(execution.reservations.input_tokens, 100);
    assert_eq!(execution.reservations.output_tokens, 128);
    assert_eq!(execution.usage_summary.unknown_total_attempts, 1);
}

#[test]
fn reservation_must_cover_output_limit_before_sending() {
    use barnardia_runtime::{ExecutionLimits, ReservationBudget};
    let limits = ExecutionLimits {
        max_calls: 1,
        deadline: Duration::from_secs(1),
        max_candidate_chars: 100,
        max_request_bytes: usize::MAX,
        max_http_attempts: 1,
        max_retries: 0,
        max_concurrency: 5,
        reservation: Some(ReservationBudget {
            input_per_attempt: 100,
            output_per_attempt: 127,
            max_input: 100,
            max_output: 127,
            pricing: None,
        }),
        cancellation: None,
    };

    let execution = ranker("http://127.0.0.1:1/v1".into()).execute_with_limits(
        "question",
        &schedule(),
        &limits,
    );

    assert_eq!(execution.calls[0].sent, Some(false));
    assert_eq!(execution.reservations.attempts, 0);
    assert!(execution
        .result
        .reason
        .unwrap()
        .contains("invalid per-attempt token reservation"));
}

#[test]
fn reported_overrun_blocks_later_sliding_window() {
    use barnardia_core::SlidingSchedule;
    use barnardia_runtime::{ExecutionLimits, ReservationBudget};
    let body = r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D1\",\"D2\"]}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":101,"completion_tokens":4,"total_tokens":105}}"#;
    let url = server(body, "200 OK");
    let candidates = (0..3)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let mut plan = SlidingSchedule::new(candidates, 2, 1, 2).unwrap();
    let limits = ExecutionLimits {
        max_calls: 3,
        deadline: Duration::from_secs(2),
        max_candidate_chars: 100,
        max_request_bytes: usize::MAX,
        max_http_attempts: 3,
        max_retries: 0,
        max_concurrency: 5,
        reservation: Some(ReservationBudget {
            input_per_attempt: 100,
            output_per_attempt: 128,
            max_input: 300,
            max_output: 384,
            pricing: None,
        }),
        cancellation: None,
    };

    let execution = ranker(url).execute_sliding("question", &mut plan, &limits);

    assert!(!execution.result.complete);
    assert!(execution.reservations.known_usage_exceeded);
    assert_eq!(execution.reservations.attempts, 1);
    assert_eq!(execution.calls.len(), 2);
    assert_eq!(execution.calls[1].sent, Some(false));
    assert!(execution
        .result
        .reason
        .unwrap()
        .contains("reported usage exceeded"));
}
