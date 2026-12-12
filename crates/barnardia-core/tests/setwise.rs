use barnardia_core::{Candidate, Observation, Provenance, SetwiseSchedule};

fn candidates(n: usize) -> Vec<Candidate> {
    (0..n)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect()
}

#[test]
fn winner_tournament_handles_byes_and_repeated_topk() {
    let mut plan = SetwiseSchedule::new(candidates(5), 2, 2).unwrap();
    let mut windows = 0;
    while let Some(window) = plan.next_window() {
        assert_eq!(Some(window.clone()), plan.next_window());
        let mut ids: Vec<String> = window.candidates.iter().map(|c| c.id.clone()).collect();
        ids.sort_by(|a, b| b.cmp(a));
        plan.observe(&Observation::Complete(ids)).unwrap();
        windows += 1;
    }

    assert_eq!(windows, 7);
    let result = plan.result();
    assert!(result.complete);
    assert_eq!(result.ids, ["4", "3"]);
    assert_eq!(
        result.provenance,
        [Provenance::SetwiseSelection, Provenance::SetwiseSelection]
    );
}

#[test]
fn setwise_fails_safely_and_handles_edge_cases() {
    assert!(SetwiseSchedule::new(candidates(3), 1, 1).is_err());
    let mut empty = SetwiseSchedule::new(vec![], 2, 10).unwrap();
    assert!(empty.next_window().is_none());
    assert!(empty.result().complete);
    let mut one = SetwiseSchedule::new(candidates(1), 2, 2).unwrap();
    assert!(one.next_window().is_none());
    assert_eq!(one.result().ids, ["0"]);
    let mut failed = SetwiseSchedule::new(candidates(3), 2, 2).unwrap();
    let window = failed.next_window().unwrap();
    assert!(failed
        .observe(&Observation::Partial(vec![window.candidates[0].id.clone()]))
        .is_err());
    assert!(failed.next_window().is_none());
    assert!(!failed.result().complete);
    assert_eq!(failed.result().ids, ["0", "1"]);
}
