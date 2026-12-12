use super::fixtures::{ranker, schedule};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

#[test]
fn retryable_error_retries_within_attempt_budget_and_records_both() {
    use barnardia_runtime::ExecutionLimits;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        for (status, body) in [
            ("503 Service Unavailable", "{}"),
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D2\",\"D1\"]}"},"finish_reason":"stop"}]}"#,
            ),
        ] {
            let (mut socket, _) = listener.accept().unwrap();
            let mut bytes = [0; 8192];
            let _ = socket.read(&mut bytes);
            write!(socket, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n{body}", body.len()).unwrap();
        }
    });
    let limits = ExecutionLimits {
        max_calls: 1,
        deadline: Duration::from_secs(2),
        max_candidate_chars: 100,
        max_request_bytes: usize::MAX,
        max_http_attempts: 2,
        max_retries: 1,
        max_concurrency: 5,
        reservation: None,
        cancellation: None,
    };

    let execution = ranker(url).execute_with_limits("question", &schedule(), &limits);

    assert!(execution.result.complete);
    assert_eq!(execution.result.ids, ["external-b", "external-a"]);
    assert_eq!(execution.calls[0].attempts.len(), 2);
    let first = &execution.calls[0].attempts[0];
    assert!(first.elapsed_ms.is_some());
    assert!((250..=500).contains(&first.retry_wait_ms.unwrap()));
    assert_eq!(execution.calls[0].attempts[1].retry_wait_ms, None);
    assert!(execution.elapsed_ms.unwrap() >= first.retry_wait_ms.unwrap());
    assert!(matches!(
        execution.calls[0].attempts[0].observation,
        barnardia_core::Observation::Failed(_)
    ));
    server.join().unwrap();
}

#[test]
fn exhausted_budget_skips_retry_after() {
    use barnardia_runtime::{ExecutionLimits, ReservationBudget};

    let reservation = ReservationBudget {
        input_per_attempt: 100,
        output_per_attempt: 128,
        max_input: 100,
        max_output: 128,
        pricing: None,
    };
    for (max_http_attempts, reservation) in [(1, None), (2, Some(reservation))] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let worker = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut bytes = [0; 8192];
            assert!(socket.read(&mut bytes).unwrap() > 0);
            socket
                .write_all(b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 2\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .unwrap();
        });
        let limits = ExecutionLimits {
            max_calls: 1,
            deadline: Duration::from_secs(5),
            max_candidate_chars: 100,
            max_request_bytes: usize::MAX,
            max_http_attempts,
            max_retries: 1,
            max_concurrency: 1,
            reservation,
            cancellation: None,
        };
        let execution = ranker(format!("http://{addr}/v1")).execute_with_limits(
            "question",
            &schedule(),
            &limits,
        );
        worker.join().unwrap();
        assert!(!execution.result.complete);
        assert_eq!(execution.reservations.attempts, 1);
        let attempts = &execution.calls[0].attempts;
        assert_eq!(attempts.len(), 1);
        assert_eq!(attempts[0].retry_wait_ms, None);
        assert!(execution
            .result
            .reason
            .unwrap()
            .contains("retry-after-ms=2000"));
    }
}

#[test]
fn retry_after_longer_than_deadline_stops_without_second_attempt() {
    use barnardia_runtime::ExecutionLimits;

    for (retry_after, expected) in [
        (3, "retry-after-ms=3000"),
        (u64::MAX, "invalid Retry-After"),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut bytes = [0; 8192];
            let _ = socket.read(&mut bytes);
            write!(socket, "HTTP/1.1 429 Too Many Requests\r\nRetry-After: {retry_after}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}").unwrap();
        });
        let limits = ExecutionLimits {
            max_calls: 1,
            deadline: Duration::from_secs(1),
            max_candidate_chars: 100,
            max_request_bytes: usize::MAX,
            max_http_attempts: 2,
            max_retries: 1,
            max_concurrency: 5,
            reservation: None,
            cancellation: None,
        };
        let execution = ranker(url).execute_with_limits("question", &schedule(), &limits);
        assert!(!execution.result.complete);
        assert_eq!(execution.calls[0].attempts.len(), 1);
        assert!(execution.result.reason.unwrap().contains(expected));
        server.join().unwrap();
    }
}

#[test]
fn invalid_ranking_retry_is_opt_in_and_respects_attempt_budget() {
    use barnardia_runtime::{ExecutionLimits, RequestProfile, ReservationBudget};
    for (retry_invalid, max_attempts, sends, complete) in [
        (false, 2, 1, false),
        (true, 1, 1, false),
        (true, 2, 2, true),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let worker = thread::spawn(move || {
            for i in 0..sends {
                let (mut socket, _) = listener.accept().unwrap();
                let mut bytes = [0; 8192];
                assert!(socket.read(&mut bytes).unwrap() > 0);
                let ranking = if i == 0 {
                    r#"[\"D1\",\"D1\"]"#
                } else {
                    r#"[\"D2\",\"D1\"]"#
                };
                let body = format!(
                    r#"{{"choices":[{{"message":{{"content":"{{\"ranking\":{ranking}}}"}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}}}"#
                );
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n{}", body.len(), body).unwrap();
            }
        });
        let client =
            ranker(format!("http://{addr}/v1")).with_request_profile(Some(RequestProfile {
                retry_invalid_ranking: retry_invalid,
                ..RequestProfile::default()
            }));
        let limits = ExecutionLimits {
            max_calls: 1,
            deadline: Duration::from_secs(3),
            max_candidate_chars: 100,
            max_request_bytes: usize::MAX,
            max_http_attempts: max_attempts,
            max_retries: 1,
            max_concurrency: 1,
            reservation: Some(ReservationBudget {
                input_per_attempt: 100,
                output_per_attempt: 128,
                max_input: 200,
                max_output: 256,
                pricing: None,
            }),
            cancellation: None,
        };
        let execution = client.execute_with_limits("question", &schedule(), &limits);
        worker.join().unwrap();
        assert_eq!(execution.result.complete, complete);
        assert_eq!(execution.calls[0].attempts.len(), sends);
        assert_eq!(execution.reservations.attempts, sends);
        assert_eq!(
            execution.usage_summary.known_total_tokens,
            (sends * 12) as u64
        );
        if complete {
            assert_eq!(execution.result.ids, ["external-b", "external-a"]);
        }
    }
}

#[test]
fn failed_parallel_window_stops_peer_retry_wait() {
    use barnardia_core::{Candidate, DealSchedule};
    use barnardia_runtime::ExecutionLimits;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let worker = thread::spawn(move || {
        let (mut first, _) = listener.accept().unwrap();
        let mut bytes = [0; 8192];
        assert!(first.read(&mut bytes).unwrap() > 0);
        let (mut second, _) = listener.accept().unwrap();
        assert!(second.read(&mut bytes).unwrap() > 0);
        first.write_all(b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 3\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
        thread::sleep(Duration::from_millis(150));
        second
            .write_all(
                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
    });
    let candidates = (0..4)
        .map(|id| Candidate {
            id: id.to_string(),
            text: id.to_string(),
        })
        .collect();
    let plan = DealSchedule::new(candidates, 2, 1, 2).unwrap();
    let limits = ExecutionLimits {
        max_calls: 3,
        deadline: Duration::from_secs(8),
        max_candidate_chars: 100,
        max_request_bytes: usize::MAX,
        max_http_attempts: 5,
        max_retries: 2,
        max_concurrency: 2,
        reservation: None,
        cancellation: None,
    };

    let result = ranker(url).execute_with_limits("question", &plan, &limits);
    worker.join().unwrap();

    assert!(!result.result.complete);
    assert_eq!(result.reservations.attempts, 2);
    assert!(result.calls.iter().all(|call| call.attempts.len() == 1));
    assert!(result.elapsed_ms.unwrap() < 2_000);
}
