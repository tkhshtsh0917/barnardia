use barnardia_core::{hierarchical::HierarchicalDealSchedule, Candidate, Observation};

fn candidates(n: usize) -> Vec<Candidate> {
    (0..n)
        .map(|i| Candidate {
            id: i.to_string(),
            text: format!("doc {i}"),
        })
        .collect()
}

#[test]
fn one_thousand_candidates_use_fifty_five_and_one_windows() {
    let mut plan = HierarchicalDealSchedule::new(candidates(1000), 20, 2, None, 10).unwrap();
    let mut sizes = Vec::new();
    while !plan.next_batch().is_empty() {
        let windows = plan.next_batch().to_vec();
        sizes.push(windows.len());
        let observations: Vec<_> = windows
            .iter()
            .map(|window| {
                Observation::Complete(window.candidates.iter().map(|c| c.id.clone()).collect())
            })
            .collect();
        plan.observe_batch(&observations).unwrap();
    }

    assert_eq!(sizes, [50, 5, 1]);
    let result = plan.result();
    assert!(result.complete);
    assert_eq!(
        result.ids,
        (0..10).map(|i| i.to_string()).collect::<Vec<_>>()
    );
}

#[test]
fn five_hundred_candidates_use_twenty_five_four_and_one_windows() {
    let mut plan = HierarchicalDealSchedule::new(candidates(500), 20, 3, None, 10).unwrap();
    let mut rounds = Vec::new();
    while !plan.next_batch().is_empty() {
        let windows = plan.next_batch();
        rounds.push(windows.len());
        let observations: Vec<_> = windows
            .iter()
            .map(|window| {
                Observation::Complete(window.candidates.iter().map(|c| c.id.clone()).collect())
            })
            .collect();
        plan.observe_batch(&observations).unwrap();
    }

    assert_eq!(rounds, [25, 4, 1]);
    assert!(plan.result().complete);
}

#[test]
fn hierarchical_validates_quotas_and_preserves_fallback_on_failure() {
    assert!(HierarchicalDealSchedule::new(candidates(1000), 20, 2, Some(5), 10).is_err());
    assert!(HierarchicalDealSchedule::new(candidates(1000), 20, 1, Some(1), 10).is_err());
    assert!(HierarchicalDealSchedule::new(candidates(2), 1, 1, None, 1).is_err());
    let mut empty = HierarchicalDealSchedule::new(vec![], 20, 2, None, 10).unwrap();
    assert!(empty.next_batch().is_empty());
    assert!(empty.result().complete);
    assert!(empty.observe_batch(&[]).is_err());
    let mut plan = HierarchicalDealSchedule::new(candidates(40), 10, 2, None, 5).unwrap();
    let mut observations: Vec<_> = plan
        .next_batch()
        .iter()
        .map(|window| {
            Observation::Complete(window.candidates.iter().map(|c| c.id.clone()).collect())
        })
        .collect();
    observations[1] = Observation::Failed("timeout".into());
    assert!(plan.observe_batch(&observations).is_err());
    assert!(plan.next_batch().is_empty());
    assert_eq!(plan.result().ids, ["0", "1", "2", "3", "4"]);
    assert!(!plan.result().complete);
    assert!(plan.result().reason.unwrap().contains("timeout"));
}
