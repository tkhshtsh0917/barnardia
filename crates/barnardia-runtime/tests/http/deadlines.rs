use super::fixtures::{ranker, ranker_with_timeout, schedule};
use barnardia_core::{Candidate, DealSchedule};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

#[test]
fn deadline_bounds_in_flight_http_request() {
    use barnardia_runtime::ExecutionLimits;
    use std::sync::mpsc;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let (finished, wait_for_finish) = mpsc::channel();
    let server = thread::spawn(move || {
        let (_socket, _) = listener.accept().unwrap();
        // Closing first makes an ignored deadline a connection error. The
        // ranker's own HTTP timeout is longer than this server safety bound.
        wait_for_finish.recv_timeout(Duration::from_secs(5)).is_ok()
    });
    let limits = ExecutionLimits {
        max_calls: 1,
        deadline: Duration::from_millis(100),
        max_candidate_chars: 100,
        max_request_bytes: usize::MAX,
        max_http_attempts: 1,
        max_retries: 0,
        max_concurrency: 5,
        reservation: None,
        cancellation: None,
    };

    let execution = ranker_with_timeout(url, Duration::from_secs(20)).execute_with_limits(
        "question",
        &schedule(),
        &limits,
    );
    let _ = finished.send(());

    assert!(
        server.join().unwrap(),
        "server closed before execution returned"
    );
    assert!(!execution.result.complete);
    assert!(execution.result.reason.unwrap().contains("timed out"));
}

#[test]
fn cancellation_after_send_retains_reservation_and_replays() {
    use barnardia_runtime::{replay, CancellationToken, ExecutionLimits, ReservationBudget};
    use std::sync::mpsc;
    use std::time::Instant;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let (entered_tx, entered_rx) = mpsc::channel();
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut bytes = [0; 8192];
        let _ = socket.read(&mut bytes);
        entered_tx.send(()).unwrap();
        thread::sleep(Duration::from_millis(700));
    });
    let cancellation = CancellationToken::default();
    let cancel_for_worker = cancellation.clone();
    let worker = thread::spawn(move || {
        let limits = ExecutionLimits {
            max_calls: 1,
            deadline: Duration::from_secs(5),
            max_candidate_chars: 100,
            max_request_bytes: usize::MAX,
            max_http_attempts: 1,
            max_retries: 0,
            max_concurrency: 1,
            reservation: Some(ReservationBudget {
                input_per_attempt: 100,
                output_per_attempt: 128,
                max_input: 100,
                max_output: 128,
                pricing: None,
            }),
            cancellation: Some(cancel_for_worker),
        };
        ranker(url).execute_with_limits("question", &schedule(), &limits)
    });
    entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let started = Instant::now();
    cancellation.cancel();

    let execution = worker.join().unwrap();

    assert!(started.elapsed() < Duration::from_millis(500));
    assert!(!execution.result.complete);
    assert!(execution
        .result
        .reason
        .as_ref()
        .unwrap()
        .contains("cancelled"));
    assert_eq!(execution.calls[0].sent, Some(true));
    assert_eq!(execution.reservations.input_tokens, 100);
    assert_eq!(execution.usage_summary.unknown_total_attempts, 1);
    assert_eq!(
        replay(&schedule(), &execution.calls).unwrap(),
        execution.result
    );
    server.join().unwrap();
}

#[test]
fn cancellation_interrupts_retry_after_wait() {
    use barnardia_runtime::{CancellationToken, ExecutionLimits};
    use std::{sync::mpsc, time::Instant};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let (tx, rx) = mpsc::channel();
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut bytes = [0; 8192];
        let _ = socket.read(&mut bytes);
        write!(socket, "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 4\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}").unwrap();
        tx.send(()).unwrap();
    });
    let cancellation = CancellationToken::default();
    let worker_token = cancellation.clone();
    let worker = thread::spawn(move || {
        let limits = ExecutionLimits {
            max_calls: 1,
            deadline: Duration::from_secs(10),
            max_candidate_chars: 100,
            max_request_bytes: usize::MAX,
            max_http_attempts: 2,
            max_retries: 1,
            max_concurrency: 1,
            reservation: None,
            cancellation: Some(worker_token),
        };
        ranker(url).execute_with_limits("question", &schedule(), &limits)
    });
    rx.recv_timeout(Duration::from_secs(2)).unwrap();
    thread::sleep(Duration::from_millis(100));
    let started = Instant::now();
    cancellation.cancel();

    let execution = worker.join().unwrap();

    assert!(started.elapsed() < Duration::from_millis(500));
    assert_eq!(execution.calls[0].attempts.len(), 1);
    assert!(execution.result.reason.unwrap().contains("cancelled"));
    server.join().unwrap();
}

#[test]
fn configured_concurrency_limits_parallel_windows() {
    use barnardia_runtime::ExecutionLimits;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    for concurrency in [1, 2] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let server_active = active.clone();
        let server_peak = peak.clone();
        let server = thread::spawn(move || {
            let mut handlers = Vec::new();
            for index in 0..3 {
                let (mut socket, _) = listener.accept().unwrap();
                let active = server_active.clone();
                let peak = server_peak.clone();
                handlers.push(thread::spawn(move || {
                    let mut bytes = [0; 8192];
                    let _ = socket.read(&mut bytes);
                    let count = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(count, Ordering::SeqCst);
                    thread::sleep(Duration::from_millis(80));
                    let ranking = if index < 2 { r#"[\"D1\",\"D2\",\"D3\",\"D4\"]"# } else { r#"[\"D1\",\"D2\"]"# };
                    let body = format!(r#"{{"choices":[{{"message":{{"content":"{{\"ranking\":{ranking}}}"}},"finish_reason":"stop"}}]}}"#);
                    write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
                    active.fetch_sub(1, Ordering::SeqCst);
                }));
            }
            for handler in handlers {
                handler.join().unwrap();
            }
        });
        let candidates = (0..8)
            .map(|i| Candidate {
                id: i.to_string(),
                text: i.to_string(),
            })
            .collect();
        let plan = DealSchedule::new(candidates, 4, 1, 2).unwrap();
        let limits = ExecutionLimits {
            max_calls: 3,
            deadline: Duration::from_secs(3),
            max_candidate_chars: 100,
            max_request_bytes: usize::MAX,
            max_http_attempts: 3,
            max_retries: 0,
            max_concurrency: concurrency,
            reservation: None,
            cancellation: None,
        };
        let execution = ranker(url).execute_with_limits("question", &plan, &limits);
        server.join().unwrap();
        assert!(execution.result.complete, "{:?}", execution.result.reason);
        assert_eq!(peak.load(Ordering::SeqCst), concurrency);
    }
}
