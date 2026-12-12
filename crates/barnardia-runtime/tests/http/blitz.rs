use super::fixtures::ranker;
use barnardia_core::Candidate;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

#[test]
fn blitz_replay_checks_windows_and_failure() {
    use barnardia_core::{preference::BlitzSchedule, Observation};
    use barnardia_runtime::{replay_blitz, CallRecord};
    let candidates: Vec<Candidate> = (0..3)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let mut source = BlitzSchedule::new(candidates.clone(), 2, 1).unwrap();
    let first = CallRecord {
        window: source.next_window().unwrap(),
        observation: Observation::Complete(vec!["1".into(), "0".into()]),
        usage: None,
        sent: Some(true),
        attempts: vec![],
        preflight: None,
        request_fingerprint: None,
    };
    source.observe(&first.observation).unwrap();
    let second = CallRecord {
        window: source.next_window().unwrap(),
        observation: Observation::Failed("timeout".into()),
        usage: None,
        sent: Some(true),
        attempts: vec![],
        preflight: None,
        request_fingerprint: None,
    };
    let mut replay_plan = BlitzSchedule::new(candidates.clone(), 2, 1).unwrap();
    let result = replay_blitz(&mut replay_plan, &[first.clone(), second]).unwrap();

    assert!(!result.complete);
    assert_eq!(result.ids, ["0"]);
    let mut missing = BlitzSchedule::new(candidates, 2, 1).unwrap();
    assert!(replay_blitz(&mut missing, &[first]).is_err());
}

#[test]
fn blitz_parallel_cover_retains_inflight_calls_after_failure() {
    use barnardia_core::preference::BlitzSchedule;
    use barnardia_runtime::{replay_blitz_with_cover, ExecutionLimits};
    use std::time::Instant;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        let started = Instant::now();
        let mut sockets = Vec::new();
        while sockets.len() < 2 && started.elapsed() < Duration::from_secs(2) {
            match listener.accept() {
                Ok((socket, _)) => sockets.push(socket),
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5))
                }
                Err(error) => panic!("{error}"),
            }
        }
        assert_eq!(sockets.len(), 2, "initial calls were not concurrent");
        let body = r#"{"choices":[{"message":{"content":"{\"ranking\":[\"D1\",\"D2\"]}"},"finish_reason":"stop"}]}"#;
        for (index, mut socket) in sockets.into_iter().enumerate() {
            let mut bytes = [0; 8192];
            let _ = socket.read(&mut bytes);
            let (status, data) = if index == 0 {
                ("200 OK", body)
            } else {
                ("500 Internal Server Error", "{}")
            };
            write!(
                socket,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}",
                data.len()
            )
            .unwrap();
        }
    });
    let candidates: Vec<Candidate> = (0..4)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let limits = ExecutionLimits {
        max_calls: 10,
        deadline: Duration::from_secs(3),
        max_candidate_chars: 100,
        max_request_bytes: usize::MAX,
        max_http_attempts: 10,
        max_retries: 0,
        max_concurrency: 2,
        reservation: None,
        cancellation: None,
    };
    let mut plan = BlitzSchedule::new(candidates.clone(), 2, 1).unwrap();

    let execution = ranker(url).execute_blitz_with_cover("question", &mut plan, &limits, true);
    server.join().unwrap();

    assert!(!execution.result.complete);
    assert_eq!(execution.calls.len(), 2);
    assert!(execution.calls.iter().all(|call| call.sent == Some(true)));
    assert_eq!(execution.reservations.attempts, 2);
    let mut replay = BlitzSchedule::new(candidates.clone(), 2, 1).unwrap();
    assert_eq!(
        replay_blitz_with_cover(&mut replay, &execution.calls, 2).unwrap(),
        execution.result
    );
    let mut truncated = BlitzSchedule::new(candidates, 2, 1).unwrap();
    assert!(replay_blitz_with_cover(&mut truncated, &execution.calls[..1], 2).is_err());
}

#[test]
fn blitz_parallel_cover_replays_success_and_a_later_batch_failure() {
    use barnardia_core::{preference::BlitzSchedule, Observation};
    use barnardia_runtime::{replay_blitz_with_cover, CallRecord};
    let candidates: Vec<Candidate> = (0..6)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let mut source = BlitzSchedule::new(candidates.clone(), 2, 1).unwrap();
    let mut calls = Vec::new();
    while let Some(window) = source.next_window() {
        let observation =
            Observation::Complete(window.candidates.iter().map(|c| c.id.clone()).collect());
        source.observe(&observation).unwrap();
        calls.push(CallRecord {
            window,
            observation,
            usage: None,
            sent: Some(true),
            attempts: vec![],
            preflight: None,
            request_fingerprint: None,
        });
    }
    let mut replay = BlitzSchedule::new(candidates.clone(), 2, 1).unwrap();

    assert_eq!(
        replay_blitz_with_cover(&mut replay, &calls, 2).unwrap(),
        source.result()
    );
    let mut failed_calls = calls[..3].to_vec();
    failed_calls[2].observation = Observation::Failed("test failure".into());
    let mut failed = BlitzSchedule::new(candidates.clone(), 2, 1).unwrap();
    let result = replay_blitz_with_cover(&mut failed, &failed_calls, 2).unwrap();
    assert!(!result.complete);
    assert!(result.reason.unwrap().contains("test failure"));
    let mut missing = BlitzSchedule::new(candidates, 2, 1).unwrap();
    assert!(replay_blitz_with_cover(&mut missing, &failed_calls[..2], 2).is_err());
}
