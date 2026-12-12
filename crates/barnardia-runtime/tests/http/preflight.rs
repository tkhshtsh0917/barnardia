use super::fixtures::{ranker, schedule, server};
use barnardia_runtime::{HttpConfig, HttpRanker};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

#[test]
fn vllm_preflight_checks_request_and_fails_closed() {
    use barnardia_runtime::tokenize::VllmTokenizeConfig;
    use std::sync::mpsc;

    for (token_response, expect_generation) in [
        (r#"{"count":3,"max_model_len":131,"tokens":[1,2,3]}"#, true),
        (r#"{"count":4,"max_model_len":131,"tokens":[1,2,3]}"#, false),
        (r#"{"count":3,"max_model_len":130,"tokens":[1,2,3]}"#, false),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            for _ in 0..if expect_generation { 2 } else { 1 } {
                let (mut socket, _) = listener.accept().unwrap();
                let mut raw = Vec::new();
                let mut buf = [0; 4096];
                let header_end = loop {
                    let n = socket.read(&mut buf).unwrap();
                    assert!(n > 0);
                    raw.extend_from_slice(&buf[..n]);
                    if let Some(i) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        break i + 4;
                    }
                };
                let headers = String::from_utf8_lossy(&raw[..header_end]);
                let length: usize = headers
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse().unwrap())
                    })
                    .unwrap();
                while raw.len() < header_end + length {
                    let n = socket.read(&mut buf).unwrap();
                    assert!(n > 0);
                    raw.extend_from_slice(&buf[..n]);
                }
                let body: serde_json::Value =
                    serde_json::from_slice(&raw[header_end..header_end + length]).unwrap();
                let path = String::from_utf8_lossy(&raw[..header_end])
                    .lines()
                    .next()
                    .unwrap()
                    .to_string();
                tx.send((path.clone(), body)).unwrap();
                let response = if path.contains("/tokenize ") {
                    token_response
                } else {
                    r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D2\",\"D1\"]}"},"finish_reason":"stop"}]}"#
                };
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n{}", response.len(), response).unwrap();
            }
        });
        let client = ranker(format!("http://{addr}/v1"))
            .with_vllm_tokenize(VllmTokenizeConfig {
                url: format!("http://{addr}/tokenize"),
                max_context_tokens: 131,
                max_preflight_attempts: 1,
            })
            .unwrap();
        let client = client.with_request_profile(Some(barnardia_runtime::RequestProfile {
            enable_thinking: Some(false),
            ..Default::default()
        }));
        let result = client.execute("question", &schedule());
        assert_eq!(result.result.complete, expect_generation);
        assert_eq!(result.reservations.preflight_attempts, 1);
        assert!(result.calls[0].preflight.as_ref().unwrap().sent);
        assert!(client
            .verify_call_fingerprints("question", &result.calls)
            .is_ok());
        let changed_profile = ranker(format!("http://{addr}/v1"))
            .with_vllm_tokenize(VllmTokenizeConfig {
                url: format!("http://{addr}/tokenize"),
                max_context_tokens: 130,
                max_preflight_attempts: 1,
            })
            .unwrap();
        assert!(changed_profile
            .verify_call_fingerprints("question", &result.calls)
            .is_err());
        let (path, tokenize) = rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(path.starts_with("POST /tokenize "));
        assert_eq!(tokenize["add_generation_prompt"], true);
        if expect_generation {
            let (path, generation) = rx.recv_timeout(Duration::from_secs(1)).unwrap();
            assert!(path.starts_with("POST /v1/chat/completions "));
            assert_eq!(tokenize["messages"], generation["messages"]);
            assert_eq!(
                tokenize["chat_template_kwargs"],
                generation["chat_template_kwargs"]
            );
            assert_eq!(tokenize["chat_template_kwargs"]["enable_thinking"], false);
            assert_eq!(tokenize["response_format"], generation["response_format"]);
            assert_eq!(tokenize["model"], generation["model"]);
        } else {
            assert!(result.calls[0].preflight.as_ref().unwrap().error.is_some());
            assert_eq!(result.calls[0].sent, Some(false));
        }
    }
}

#[test]
fn vllm_preflight_rejects_redirect_and_oversized_response_without_generation() {
    use barnardia_runtime::tokenize::VllmTokenizeConfig;
    for (response, status) in [
        ("", "302 Found\r\nLocation: http://example.com/tokenize"),
        (
            "{\"count\":1000000,\"max_model_len\":1000000,\"tokens\":[]}",
            "200 OK",
        ),
    ] {
        let base = server(response, status);
        let url = format!("{}/tokenize", base.trim_end_matches("/v1"));
        let client = HttpRanker::new(HttpConfig {
            base_url: base,
            model: "test".into(),
            api_key: Some("secret".into()),
            timeout: Duration::from_secs(2),
            max_tokens: 128,
            max_response_bytes: 32,
            structured: true,
            best_effort: false,
        })
        .unwrap()
        .with_vllm_tokenize(VllmTokenizeConfig {
            url,
            max_context_tokens: 1000,
            max_preflight_attempts: 1,
        })
        .unwrap();
        let result = client.execute("question", &schedule());
        assert!(!result.result.complete);
        assert_eq!(result.reservations.preflight_attempts, 1);
        assert_eq!(result.reservations.attempts, 0);
        assert_eq!(result.calls[0].sent, Some(false));
        assert!(result.calls[0].preflight.as_ref().unwrap().error.is_some());
    }
}

#[test]
fn vllm_preflight_cancellation_records_send_and_skips_generation() {
    use barnardia_runtime::{tokenize::VllmTokenizeConfig, CancellationToken, ExecutionLimits};
    use std::sync::mpsc;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let server_thread = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut bytes = [0; 4096];
        assert!(socket.read(&mut bytes).unwrap() > 0);
        entered_tx.send(()).unwrap();
        release_rx.recv().unwrap();
    });
    let client = ranker(format!("http://{addr}/v1"))
        .with_vllm_tokenize(VllmTokenizeConfig {
            url: format!("http://{addr}/tokenize"),
            max_context_tokens: 1000,
            max_preflight_attempts: 1,
        })
        .unwrap();
    let token = CancellationToken::default();
    let limits = ExecutionLimits {
        max_calls: 1,
        deadline: Duration::from_secs(2),
        max_candidate_chars: 100,
        max_request_bytes: usize::MAX,
        max_http_attempts: 1,
        max_retries: 0,
        max_concurrency: 1,
        reservation: None,
        cancellation: Some(token.clone()),
    };
    let worker =
        thread::spawn(move || client.execute_with_limits("question", &schedule(), &limits));
    entered_rx.recv_timeout(Duration::from_secs(1)).unwrap();
    token.cancel();
    let result = worker.join().unwrap();
    release_tx.send(()).unwrap();
    server_thread.join().unwrap();

    assert!(!result.result.complete);
    assert_eq!(result.reservations.preflight_attempts, 1);
    assert_eq!(result.reservations.attempts, 0);
    assert_eq!(result.calls[0].sent, Some(false));
    let preflight = result.calls[0].preflight.as_ref().unwrap();
    assert!(preflight.sent);
    assert_eq!(preflight.error.as_deref(), Some("preflight cancelled"));
}

#[test]
fn vllm_preflight_timeout_is_replayable_without_generation() {
    use barnardia_runtime::{replay_with_policy, tokenize::VllmTokenizeConfig};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let worker = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut bytes = [0; 4096];
        assert!(socket.read(&mut bytes).unwrap() > 0);
        thread::sleep(Duration::from_millis(200));
    });
    let client = HttpRanker::new(HttpConfig {
        base_url: format!("http://{addr}/v1"),
        model: "test".into(),
        api_key: None,
        timeout: Duration::from_millis(50),
        max_tokens: 128,
        max_response_bytes: 1024,
        structured: true,
        best_effort: false,
    })
    .unwrap()
    .with_vllm_tokenize(VllmTokenizeConfig {
        url: format!("http://{addr}/tokenize"),
        max_context_tokens: 1000,
        max_preflight_attempts: 1,
    })
    .unwrap();
    let plan = schedule();
    let result = client.execute("question", &plan);
    worker.join().unwrap();

    assert!(!result.result.complete);
    assert_eq!(result.reservations.attempts, 0);
    assert!(result.calls[0].preflight.as_ref().unwrap().sent);
    assert_eq!(
        replay_with_policy(&plan, &result.calls, false).unwrap(),
        result.result
    );
    assert!(client
        .verify_call_fingerprints("question", &result.calls)
        .is_ok());
}

#[test]
fn preflight_does_not_send_when_generation_cannot_be_reserved() {
    use barnardia_runtime::{tokenize::VllmTokenizeConfig, ExecutionLimits, ReservationBudget};

    let client = ranker("http://127.0.0.1:1/v1".into())
        .with_vllm_tokenize(VllmTokenizeConfig {
            url: "http://127.0.0.1:1/tokenize".into(),
            max_context_tokens: 1024,
            max_preflight_attempts: 1,
        })
        .unwrap();
    let limits = ExecutionLimits {
        max_calls: 1,
        deadline: Duration::from_secs(2),
        max_candidate_chars: 100,
        max_request_bytes: usize::MAX,
        max_http_attempts: 1,
        max_retries: 0,
        max_concurrency: 1,
        reservation: Some(ReservationBudget {
            input_per_attempt: 100,
            output_per_attempt: 128,
            max_input: 99,
            max_output: 128,
            pricing: None,
        }),
        cancellation: None,
    };
    let result = client.execute_with_limits("question", &schedule(), &limits);

    assert!(!result.result.complete);
    assert_eq!(result.reservations.preflight_attempts, 0);
    assert!(!result.calls[0].preflight.as_ref().unwrap().sent);
    assert!(result
        .result
        .reason
        .unwrap()
        .contains("token reservation budget exhausted"));
}
