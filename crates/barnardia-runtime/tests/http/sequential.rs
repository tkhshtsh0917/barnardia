use barnardia_core::Candidate;

#[test]
fn sliding_replay_validates_success_and_failure() {
    use barnardia_core::{Observation, SlidingSchedule};
    use barnardia_runtime::{replay_sliding, CallRecord};

    let candidates = vec![
        Candidate {
            id: "a".into(),
            text: "A".into(),
        },
        Candidate {
            id: "b".into(),
            text: "B".into(),
        },
        Candidate {
            id: "c".into(),
            text: "C".into(),
        },
    ];
    let mut source = SlidingSchedule::new(candidates.clone(), 2, 1, 2).unwrap();
    let window = source.next_window().unwrap();
    let first = CallRecord {
        window: window.clone(),
        observation: Observation::Complete(vec!["c".into(), "b".into()]),
        usage: None,
        sent: Some(true),
        attempts: Vec::new(),
        preflight: None,
        request_fingerprint: None,
    };
    source.observe(&first.observation).unwrap();
    let second = CallRecord {
        window: source.next_window().unwrap(),
        observation: Observation::Failed("timeout".into()),
        usage: None,
        sent: Some(true),
        attempts: Vec::new(),
        preflight: None,
        request_fingerprint: None,
    };
    let mut replay_plan = SlidingSchedule::new(candidates.clone(), 2, 1, 2).unwrap();
    let result = replay_sliding(&mut replay_plan, &[first.clone(), second]).unwrap();

    assert!(!result.complete);
    assert_eq!(result.ids, ["a", "b"]);
    assert!(result.reason.unwrap().contains("timeout"));
    let mut incomplete = SlidingSchedule::new(candidates, 2, 1, 2).unwrap();
    assert!(replay_sliding(&mut incomplete, &[first]).is_err());
}

#[test]
fn setwise_replay_validates_windows_and_failure() {
    use barnardia_core::{Observation, SetwiseSchedule};
    use barnardia_runtime::{replay_setwise, CallRecord};
    let candidates: Vec<Candidate> = (0..3)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let mut source = SetwiseSchedule::new(candidates.clone(), 2, 1).unwrap();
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
    let mut replay_plan = SetwiseSchedule::new(candidates.clone(), 2, 1).unwrap();
    let result = replay_setwise(&mut replay_plan, &[first.clone(), second]).unwrap();

    assert!(!result.complete);
    assert_eq!(result.ids, ["0"]);
    assert!(result.reason.unwrap().contains("timeout"));
    let mut missing = SetwiseSchedule::new(candidates, 2, 1).unwrap();
    assert!(replay_setwise(&mut missing, &[first]).is_err());
}

#[test]
fn graph_replay_checks_comparisons_and_failure() {
    use barnardia_core::{preference::GraphSchedule, Observation};
    use barnardia_runtime::{replay_graph, CallRecord};
    let candidates: Vec<Candidate> = (0..3)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let mut source = GraphSchedule::new(candidates.clone(), 1).unwrap();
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
    let mut replay_plan = GraphSchedule::new(candidates.clone(), 1).unwrap();
    let result = replay_graph(&mut replay_plan, &[first.clone(), second]).unwrap();

    assert!(!result.complete);
    assert_eq!(result.ids, ["0"]);
    let mut missing = GraphSchedule::new(candidates, 1).unwrap();
    assert!(replay_graph(&mut missing, &[first]).is_err());
}
