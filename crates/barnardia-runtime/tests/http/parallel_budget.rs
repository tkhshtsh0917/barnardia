use super::fixtures::ranker;
use barnardia_core::{Candidate, DealSchedule};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

#[test]
fn parallel_windows_respect_shared_http_attempt_limit() {
    use barnardia_runtime::ExecutionLimits;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut bytes = [0; 8192];
        let _ = socket.read(&mut bytes);
        let body = r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D1\",\"D2\",\"D3\",\"D4\"]}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}"#;
        write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n{body}", body.len()).unwrap();
    });
    let candidates = (0..8)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let plan = DealSchedule::new(candidates, 4, 1, 2).unwrap();
    let limits = ExecutionLimits {
        max_calls: 10,
        deadline: Duration::from_secs(2),
        max_candidate_chars: 100,
        max_request_bytes: usize::MAX,
        max_http_attempts: 1,
        max_retries: 1,
        max_concurrency: 5,
        reservation: None,
        cancellation: None,
    };

    let execution = ranker(url).execute_with_limits("question", &plan, &limits);
    server.join().unwrap();

    assert!(!execution.result.complete);
    assert_eq!(execution.calls.len(), 2);
    assert_eq!(
        execution
            .calls
            .iter()
            .filter(|call| call.sent == Some(true))
            .count(),
        1
    );
    assert_eq!(
        execution
            .calls
            .iter()
            .map(|call| call.attempts.len())
            .sum::<usize>(),
        1
    );
    assert_eq!(execution.usage_summary.known_total_tokens, 14);
    assert_eq!(execution.usage_summary.unknown_total_attempts, 0);
}

#[test]
fn parallel_windows_respect_shared_token_reservation() {
    use barnardia_runtime::{ExecutionLimits, ReservationBudget};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut bytes = [0; 8192];
        let _ = socket.read(&mut bytes);
        let body = r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D1\",\"D2\",\"D3\",\"D4\"]}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}"#;
        write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n{body}", body.len()).unwrap();
    });
    let candidates = (0..8)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let plan = DealSchedule::new(candidates, 4, 1, 2).unwrap();
    let limits = ExecutionLimits {
        max_calls: 10,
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

    let execution = ranker(url).execute_with_limits("question", &plan, &limits);
    server.join().unwrap();

    assert!(!execution.result.complete);
    assert_eq!(execution.calls.len(), 2);
    assert_eq!(
        execution
            .calls
            .iter()
            .filter(|call| call.sent == Some(true))
            .count(),
        1
    );
    assert_eq!(
        execution
            .calls
            .iter()
            .map(|call| call.attempts.len())
            .sum::<usize>(),
        1
    );
    assert_eq!(execution.usage_summary.known_total_tokens, 14);
    assert_eq!(execution.usage_summary.unknown_total_attempts, 0);
    assert_eq!(execution.reservations.input_tokens, 100);
    assert_eq!(execution.reservations.output_tokens, 128);
}

#[test]
fn parallel_windows_respect_shared_cost_reservation() {
    use barnardia_runtime::{ExecutionLimits, ReservationBudget, ReservationPricing};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut bytes = [0; 8192];
        let _ = socket.read(&mut bytes);
        let body = r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D1\",\"D2\",\"D3\",\"D4\"]}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}"#;
        write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n{body}", body.len()).unwrap();
    });
    let candidates = (0..8)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let plan = DealSchedule::new(candidates, 4, 1, 2).unwrap();
    let limits = ExecutionLimits {
        max_calls: 10,
        deadline: Duration::from_secs(2),
        max_candidate_chars: 100,
        max_request_bytes: usize::MAX,
        max_http_attempts: 2,
        max_retries: 1,
        max_concurrency: 5,
        reservation: Some(ReservationBudget {
            input_per_attempt: 100,
            output_per_attempt: 128,
            max_input: 200,
            max_output: 256,
            pricing: Some(ReservationPricing {
                input_per_million: 1_000_000,
                output_per_million: 1_000_000,
                max_cost: 228,
            }),
        }),
        cancellation: None,
    };

    let execution = ranker(url).execute_with_limits("question", &plan, &limits);
    server.join().unwrap();

    assert!(!execution.result.complete);
    assert_eq!(execution.calls.len(), 2);
    assert_eq!(
        execution
            .calls
            .iter()
            .filter(|call| call.sent == Some(true))
            .count(),
        1
    );
    assert_eq!(
        execution
            .calls
            .iter()
            .map(|call| call.attempts.len())
            .sum::<usize>(),
        1
    );
    assert_eq!(execution.usage_summary.known_total_tokens, 14);
    assert_eq!(execution.usage_summary.unknown_total_attempts, 0);
    assert_eq!(execution.reservations.input_tokens, 100);
    assert_eq!(execution.reservations.output_tokens, 128);
    assert_eq!(execution.reservations.cost_nanounits, 228);
}
