use super::fixtures::{ranker, schedule, server};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

#[test]
fn first_token_ranking_requires_all_candidate_logprobs() {
    use barnardia_runtime::RequestProfile;
    for (response, complete) in [
        (
            r#"{"choices":[{"message":{"content":"B"},"finish_reason":"length","logprobs":{"content":[{"top_logprobs":[{"token":"A","logprob":-1.2},{"token":"B","logprob":-0.4}]}]}}]}"#,
            true,
        ),
        (
            r#"{"choices":[{"message":{"content":"B"},"finish_reason":"length","logprobs":{"content":[{"top_logprobs":[{"token":"B","logprob":-0.4}]}]}}]}"#,
            false,
        ),
        (
            r#"{"choices":[{"message":{"content":"B"},"finish_reason":"length","logprobs":{"content":[{"top_logprobs":[{"token":"A","logprob":-1.0},{"token":"A","logprob":-2.0},{"token":"B","logprob":-0.4}]}]}}]}"#,
            false,
        ),
    ] {
        let client =
            ranker(server(response, "200 OK")).with_request_profile(Some(RequestProfile {
                first_tokens: Some(vec!["A".into(), "B".into()]),
                ..RequestProfile::default()
            }));
        let execution = client.execute("question", &schedule());
        assert_eq!(execution.result.complete, complete);
        assert_eq!(execution.calls[0].sent, Some(true));
        if complete {
            assert_eq!(execution.result.ids, ["external-b", "external-a"]);
        }
        assert!(client
            .verify_call_fingerprints("question", &execution.calls)
            .is_ok());
    }
    let client =
        ranker("http://127.0.0.1:1/v1".into()).with_request_profile(Some(RequestProfile {
            first_tokens: Some(vec!["A".into(), "A".into()]),
            ..RequestProfile::default()
        }));

    let execution = client.execute("question", &schedule());

    assert_eq!(execution.calls[0].sent, Some(false));
    let client =
        ranker("http://127.0.0.1:1/v1".into()).with_request_profile(Some(RequestProfile {
            first_tokens: Some(vec!["A".into(), "B".into()]),
            top_logprobs: Some(1),
            ..RequestProfile::default()
        }));
    let execution = client.execute("question", &schedule());
    assert_eq!(execution.calls[0].sent, Some(false));
}

#[test]
fn first_token_reservation_uses_one_requested_output_token() {
    use barnardia_runtime::{ExecutionLimits, RequestProfile, ReservationBudget};
    let response = r#"{"choices":[{"message":{"content":"A"},"finish_reason":"length","logprobs":{"content":[{"top_logprobs":[{"token":"A","logprob":-0.4},{"token":"B","logprob":-1.2}]}]}}]}"#;
    let client = ranker(server(response, "200 OK")).with_request_profile(Some(RequestProfile {
        first_tokens: Some(vec!["A".into(), "B".into()]),
        ..RequestProfile::default()
    }));
    let limits = ExecutionLimits {
        max_calls: 1,
        deadline: Duration::from_secs(2),
        max_candidate_chars: 100,
        max_request_bytes: usize::MAX,
        max_http_attempts: 1,
        max_retries: 0,
        max_concurrency: 1,
        reservation: Some(ReservationBudget {
            input_per_attempt: 1000,
            output_per_attempt: 1,
            max_input: 1000,
            max_output: 1,
            pricing: None,
        }),
        cancellation: None,
    };

    let execution = client.execute_with_limits("question", &schedule(), &limits);

    assert!(execution.result.complete);
    assert_eq!(execution.reservations.output_tokens, 1);
}

#[test]
fn first_token_preflight_uses_one_output_token() {
    use barnardia_runtime::{tokenize::VllmTokenizeConfig, RequestProfile};
    for reported_prompt_tokens in [3, 4] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let worker = thread::spawn(move || {
            let completion = serde_json::json!({
                "choices": [{"message": {"content": "A"}, "finish_reason": "length",
                    "logprobs": {"content": [{"top_logprobs": [
                        {"token": "A", "logprob": -0.4}, {"token": "B", "logprob": -1.2}
                    ]}]}}],
                "usage": {"prompt_tokens": reported_prompt_tokens, "completion_tokens": 1}
            })
            .to_string();
            for response in [
                r#"{"count":3,"max_model_len":4,"tokens":[1,2,3]}"#,
                &completion,
            ] {
                let (mut socket, _) = listener.accept().unwrap();
                let mut bytes = [0; 8192];
                assert!(socket.read(&mut bytes).unwrap() > 0);
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n{}", response.len(), response).unwrap();
            }
        });
        let client = ranker(format!("http://{addr}/v1"))
            .with_vllm_tokenize(VllmTokenizeConfig {
                url: format!("http://{addr}/tokenize"),
                max_context_tokens: 4,
                max_preflight_attempts: 1,
            })
            .unwrap()
            .with_request_profile(Some(RequestProfile {
                first_tokens: Some(vec!["A".into(), "B".into()]),
                ..RequestProfile::default()
            }));
        let execution = client.execute("question", &schedule());
        worker.join().unwrap();
        assert_eq!(execution.result.complete, reported_prompt_tokens == 3);
        assert_eq!(
            execution.reservations.preflight_mismatch_detected,
            reported_prompt_tokens != 3
        );
        assert_eq!(
            execution.usage_summary.known_prompt_tokens,
            reported_prompt_tokens
        );
        assert_eq!(
            barnardia_runtime::replay(&schedule(), &execution.calls).unwrap(),
            execution.result
        );
        assert_eq!(
            execution.calls[0]
                .preflight
                .as_ref()
                .unwrap()
                .count
                .as_ref()
                .unwrap()
                .count,
            3
        );
    }
}

#[test]
fn missing_logprobs_can_fall_back_and_account_for_both_attempts() {
    assert_logprobs_fallback(None);
}

#[test]
fn empty_logprob_positions_can_fall_back_and_account_for_both_attempts() {
    assert_logprobs_fallback(Some(serde_json::json!({"content": []})));
}

fn assert_logprobs_fallback(logprobs: Option<serde_json::Value>) {
    use barnardia_runtime::{replay, RequestProfile};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let worker = thread::spawn(move || {
        let mut first_response = serde_json::json!({
            "choices": [{"message": {"content": "A"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
        });
        if let Some(logprobs) = logprobs {
            first_response["choices"][0]["logprobs"] = logprobs;
        }
        let first_response = first_response.to_string();
        for (is_first_token, response) in [
            (true, first_response.as_str()),
            (
                false,
                r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D2\",\"D1\"]}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":5,"total_tokens":25}}"#,
            ),
        ] {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let mut request = std::io::BufReader::new(&mut socket);
            use std::io::BufRead;
            let mut length = 0;
            loop {
                let mut line = String::new();
                assert!(request.read_line(&mut line).unwrap() > 0);
                if line == "\r\n" {
                    break;
                }
                if let Some(value) = line.strip_prefix("content-length: ") {
                    length = value.trim().parse().unwrap();
                }
            }
            let mut body = vec![0; length];
            request.read_exact(&mut body).unwrap();
            let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body["logprobs"].as_bool(), is_first_token.then_some(true));
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}",
                response.len()
            )
            .unwrap();
        }
    });
    let schedule = schedule();
    let client = ranker(url.clone())
        .with_request_profile(Some(RequestProfile {
            first_tokens: Some(vec!["A".into(), "B".into()]),
            ..Default::default()
        }))
        .with_permutation_fallback(true);

    let execution = client.execute("question", &schedule);
    assert_eq!(execution.result.ids, ["external-b", "external-a"]);
    assert!(execution.result.complete);
    assert_eq!(execution.calls[0].attempts.len(), 2);
    assert_eq!(execution.usage_summary.known_total_tokens, 36);
    assert_eq!(
        replay(&schedule, &execution.calls).unwrap(),
        execution.result
    );
    client
        .verify_call_fingerprints("question", &execution.calls)
        .unwrap();
    let changed = ranker(url)
        .with_request_profile(Some(RequestProfile {
            first_tokens: Some(vec!["A".into(), "B".into()]),
            omit_schema_unique_items: true,
            ..Default::default()
        }))
        .with_permutation_fallback(true);
    assert_eq!(
        changed.verify_call_fingerprints("question", &execution.calls),
        Err("call fingerprint does not match request".into())
    );
    worker.join().unwrap();
}
