use super::fixtures::{ranker, server};
use barnardia_core::{Candidate, DealSchedule};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

#[test]
fn hierarchical_failure_records_unstarted_windows_and_replays() {
    use barnardia_core::hierarchical::HierarchicalDealSchedule;
    use barnardia_runtime::{replay_hierarchical, ExecutionLimits};
    let candidates: Vec<Candidate> = (0..20)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let mut plan = HierarchicalDealSchedule::new(candidates.clone(), 4, 1, None, 2).unwrap();
    let limits = ExecutionLimits {
        max_calls: 10,
        deadline: Duration::from_secs(2),
        max_candidate_chars: 100,
        max_request_bytes: usize::MAX,
        max_http_attempts: 10,
        max_retries: 0,
        max_concurrency: 1,
        reservation: None,
        cancellation: None,
    };

    let execution = ranker(server("{}", "500 Internal Server Error"))
        .execute_hierarchical("question", &mut plan, &limits);

    assert!(!execution.result.complete);
    assert_eq!(execution.calls.len(), 5);
    assert_eq!(execution.calls[0].sent, Some(true));
    assert!(execution.calls[1..]
        .iter()
        .all(|call| call.sent == Some(false)));
    assert_eq!(execution.reservations.attempts, 1);
    let mut replay = HierarchicalDealSchedule::new(candidates.clone(), 4, 1, None, 2).unwrap();
    assert_eq!(
        replay_hierarchical(&mut replay, &execution.calls).unwrap(),
        execution.result
    );
    let mut missing = HierarchicalDealSchedule::new(candidates, 4, 1, None, 2).unwrap();
    assert!(replay_hierarchical(&mut missing, &execution.calls[..4]).is_err());
}

#[test]
fn hierarchical_success_replay_checks_every_round() {
    use barnardia_core::{hierarchical::HierarchicalDealSchedule, Observation};
    use barnardia_runtime::{replay_hierarchical, CallRecord};
    let candidates: Vec<Candidate> = (0..12)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let mut source = HierarchicalDealSchedule::new(candidates.clone(), 3, 1, None, 2).unwrap();
    let mut calls = Vec::new();
    while !source.next_batch().is_empty() {
        let round: Vec<CallRecord> = source
            .next_batch()
            .iter()
            .map(|window| CallRecord {
                window: window.clone(),
                observation: Observation::Complete(
                    window.candidates.iter().map(|c| c.id.clone()).collect(),
                ),
                usage: None,
                sent: Some(true),
                attempts: vec![],
                preflight: None,
                request_fingerprint: None,
            })
            .collect();
        source
            .observe_batch(
                &round
                    .iter()
                    .map(|call| call.observation.clone())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        calls.extend(round);
    }

    assert_eq!(calls.len(), 7);
    let mut replay = HierarchicalDealSchedule::new(candidates.clone(), 3, 1, None, 2).unwrap();
    assert_eq!(
        replay_hierarchical(&mut replay, &calls).unwrap(),
        source.result()
    );
    calls.last_mut().unwrap().window.candidates[0].text = "altered".into();
    let mut changed = HierarchicalDealSchedule::new(candidates, 3, 1, None, 2).unwrap();
    assert!(replay_hierarchical(&mut changed, &calls).is_err());
}

#[test]
fn deal_failure_stops_later_batches_and_replays() {
    use barnardia_runtime::{replay_with_policy, ExecutionLimits};
    let candidates = (0..12)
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
        max_http_attempts: 10,
        max_retries: 0,
        max_concurrency: 1,
        reservation: None,
        cancellation: None,
    };

    let result = ranker(server("{}", "500 Internal Server Error"))
        .execute_with_limits("question", &plan, &limits);

    assert!(!result.result.complete);
    assert_eq!(result.calls.len(), 3);
    assert_eq!(result.calls[0].sent, Some(true));
    assert!(result.calls[1..]
        .iter()
        .all(|call| call.sent == Some(false)));
    assert_eq!(result.reservations.attempts, 1);
    assert_eq!(
        replay_with_policy(&plan, &result.calls, false).unwrap(),
        result.result
    );
}

#[test]
fn deal_repair_respects_budget_and_replays() {
    use barnardia_runtime::{replay_with_repair, ExecutionLimits};
    for (budget, repair_threshold) in [(3, None), (4, None), (4, Some(2))] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let skips_repair = repair_threshold.is_some();
        let sent_calls = if skips_repair { 3 } else { budget };
        let worker = thread::spawn(move || {
            for call in 0..sent_calls {
                let (mut socket, _) = listener.accept().unwrap();
                let mut bytes = [0; 8192];
                assert!(socket.read(&mut bytes).unwrap() > 0);
                let ranking = if call == 2 {
                    r#"[\"D1\",\"D2\"]"#
                } else {
                    r#"[\"D1\",\"D2\",\"D3\",\"D4\"]"#
                };
                let response = format!(
                    r#"{{"choices":[{{"message":{{"content":"{{\"ranking\":{ranking}}}"}},"finish_reason":"stop"}}]}}"#
                );
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n{}", response.len(), response).unwrap();
            }
        });
        let candidates = (0..8)
            .map(|i| Candidate {
                id: i.to_string(),
                text: i.to_string(),
            })
            .collect();
        let plan = DealSchedule::new(candidates, 4, 1, 2)
            .unwrap()
            .with_repair_min_replacements(repair_threshold);
        let limits = ExecutionLimits {
            max_calls: budget,
            deadline: Duration::from_secs(2),
            max_candidate_chars: 100,
            max_request_bytes: usize::MAX,
            max_http_attempts: 10,
            max_retries: 0,
            max_concurrency: 1,
            reservation: None,
            cancellation: None,
        };
        let execution = ranker(format!("http://{addr}/v1")).execute_deal_with_repair(
            "question",
            &plan,
            &limits,
            Some(4),
        );
        worker.join().unwrap();
        assert_eq!(execution.calls.len(), if skips_repair { 3 } else { 4 });
        if !skips_repair {
            assert_eq!(execution.calls[3].sent, Some(budget == 4));
        }
        assert_eq!(execution.result.complete, budget == 4);
        assert_eq!(execution.result.ids, ["0", "1"]);
        assert_eq!(
            replay_with_repair(&plan, &execution.calls, false, 4).unwrap(),
            execution.result
        );
        let mut altered = execution.calls.clone();
        if skips_repair {
            altered.push(altered[2].clone());
        } else {
            altered[3].window.candidates.swap(0, 1);
            assert!(replay_with_repair(&plan, &execution.calls[..3], false, 4).is_err());
        }
        assert!(replay_with_repair(&plan, &altered, false, 4).is_err());
    }
}
