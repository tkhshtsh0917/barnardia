use barnardia_core::{Candidate, DealSchedule, Observation, Provenance, Window};

fn candidates(n: usize) -> Vec<Candidate> {
    (0..n)
        .map(|i| Candidate {
            id: i.to_string(),
            text: format!("Document {i}"),
        })
        .collect()
}

fn reverse(window: &Window) -> Observation {
    Observation::Complete(
        window
            .candidates
            .iter()
            .rev()
            .map(|c| c.id.clone())
            .collect(),
    )
}

#[test]
fn deals_and_merges_one_hundred_candidates() {
    let schedule = DealSchedule::new(candidates(100), 20, 4, 10).unwrap();
    let hands = schedule.preliminary_windows();

    assert_eq!(hands.len(), 5);
    assert_eq!(
        hands[0]
            .candidates
            .iter()
            .take(3)
            .map(|c| c.id.as_str())
            .collect::<Vec<_>>(),
        ["0", "5", "10"]
    );
    let observations: Vec<_> = hands.iter().map(reverse).collect();
    let final_window = schedule.final_window(&observations).unwrap().unwrap();
    assert_eq!(final_window.candidates.len(), 20);
    let result = schedule.finish(&observations, Some(&reverse(&final_window)));
    assert!(result.complete);
    assert_eq!(result.ids.len(), 10);
    assert!(result
        .provenance
        .iter()
        .all(|p| *p == Provenance::FinalWindow));
}

#[test]
fn finalists_follow_hand_place_then_retrieval_order_with_legacy_option() {
    use barnardia_core::FinalOrder;
    let plan = DealSchedule::new(candidates(8), 4, 2, 4).unwrap();
    let observations: Vec<_> = plan.preliminary_windows().iter().map(reverse).collect();
    let ids = |schedule: &DealSchedule| {
        schedule
            .final_window(&observations)
            .unwrap()
            .unwrap()
            .candidates
            .into_iter()
            .map(|c| c.id)
            .collect::<Vec<_>>()
    };

    assert_eq!(ids(&plan), ["6", "7", "4", "5"]);
    let legacy = DealSchedule::new(candidates(8), 4, 2, 4)
        .unwrap()
        .with_final_order(FinalOrder::ByHand);
    assert_eq!(ids(&legacy), ["6", "4", "7", "5"]);
}

#[test]
fn malformed_preliminary_result_cannot_enter_final() {
    let schedule = DealSchedule::new(candidates(6), 3, 1, 2).unwrap();
    let bad = vec![
        Observation::Complete(vec!["0".into(), "0".into(), "unknown".into()]),
        reverse(&schedule.preliminary_windows()[1]),
    ];

    assert!(schedule.final_window(&bad).is_err());
    let result = schedule.finish(&bad, None);
    assert_eq!(result.ids, ["0", "1"]);
    assert!(!result.complete);
    assert_eq!(
        result.provenance,
        [Provenance::RetrievalOrder, Provenance::RetrievalOrder]
    );
}

#[test]
fn handles_empty_single_window_and_invalid_plans() {
    let empty = DealSchedule::new(candidates(0), 20, 4, 10).unwrap();

    assert!(empty.finish(&[], None).complete);
    let single = DealSchedule::new(candidates(3), 20, 4, 9).unwrap();
    let window = &single.preliminary_windows()[0];
    assert_eq!(single.finish(&[reverse(window)], None).ids, ["2", "1", "0"]);
    assert!(DealSchedule::new(candidates(100), 20, 5, 10).is_err());
    assert!(DealSchedule::new(candidates(100), 20, 1, 10).is_err());
    let mut duplicate = candidates(2);
    duplicate[1].id = duplicate[0].id.clone();
    assert!(DealSchedule::new(duplicate, 20, 4, 2).is_err());
}

#[test]
fn preliminary_failure_preserves_reason_and_skips_final() {
    let schedule = DealSchedule::new(candidates(6), 3, 1, 2).unwrap();
    let observations = vec![
        reverse(&schedule.preliminary_windows()[0]),
        Observation::Failed("timeout".into()),
    ];
    let result = schedule.finish(
        &observations,
        Some(&Observation::Complete(vec!["0".into(), "1".into()])),
    );

    assert!(!result.complete);
    assert_eq!(result.ids, ["0", "1"]);
    assert_eq!(
        result.reason.as_deref(),
        Some("preliminary window 1: ranking failed: timeout")
    );
}

#[test]
fn preliminary_response_cannot_be_used_as_final() {
    let schedule = DealSchedule::new(candidates(6), 3, 1, 2).unwrap();
    let hands = schedule.preliminary_windows();
    let partial = vec![reverse(&hands[0])];
    let result = schedule.finish(&partial, Some(&reverse(&hands[0])));

    assert!(!result.complete);
    assert_eq!(result.ids, ["0", "1"]);
    let all = hands.iter().map(reverse).collect::<Vec<_>>();
    let result = schedule.finish(&all, Some(&reverse(&hands[0])));
    assert!(!result.complete);
    assert_eq!(
        result.reason.as_deref(),
        Some("ranking must be a permutation of window IDs")
    );
}

#[test]
fn invalid_or_missing_final_response_preserves_fallback() {
    let schedule = DealSchedule::new(candidates(6), 3, 1, 2).unwrap();
    let observations = schedule
        .preliminary_windows()
        .iter()
        .map(reverse)
        .collect::<Vec<_>>();
    for final_result in [
        None,
        Some(Observation::Partial(vec!["4".into()])),
        Some(Observation::Failed("deadline".into())),
    ] {
        let result = schedule.finish(&observations, final_result.as_ref());
        assert!(!result.complete);
        assert_eq!(result.ids, ["0", "1"]);
        assert!(result.reason.is_some());
    }
}

#[test]
fn contiguous_partition_is_balanced_and_completes() {
    use barnardia_core::Partition;
    let plan =
        DealSchedule::with_partition(candidates(11), 4, 1, 3, Partition::Contiguous).unwrap();
    let hands = plan.preliminary_windows();

    assert_eq!(
        hands.iter().map(|h| h.candidates.len()).collect::<Vec<_>>(),
        [4, 4, 3]
    );
    assert_eq!(
        hands[1]
            .candidates
            .iter()
            .map(|c| c.id.as_str())
            .collect::<Vec<_>>(),
        ["4", "5", "6", "7"]
    );
    let observations: Vec<_> = hands.iter().map(reverse).collect();
    let final_window = plan.final_window(&observations).unwrap().unwrap();
    let result = plan.finish(&observations, Some(&reverse(&final_window)));
    assert!(result.complete);
    assert_eq!(result.ids, ["10", "7", "3"]);
}

#[test]
fn sliding_visits_tail_then_head_and_preserves_fallback() {
    use barnardia_core::SlidingSchedule;
    let mut schedule = SlidingSchedule::new(candidates(7), 4, 2, 3).unwrap();
    let first = schedule.next_window().unwrap();

    assert_eq!(
        first
            .candidates
            .iter()
            .map(|c| c.id.as_str())
            .collect::<Vec<_>>(),
        ["3", "4", "5", "6"]
    );
    schedule.observe(&reverse(&first)).unwrap();
    let second = schedule.next_window().unwrap();
    assert_eq!(
        second
            .candidates
            .iter()
            .map(|c| c.id.as_str())
            .collect::<Vec<_>>(),
        ["1", "2", "6", "5"]
    );
    schedule
        .observe(&Observation::Failed("timeout".into()))
        .unwrap_err();
    let result = schedule.result();
    assert!(!result.complete);
    assert_eq!(result.ids, ["0", "1", "2"]);
    assert!(result.reason.unwrap().contains("timeout"));
}

#[test]
fn sliding_identity_and_edge_cases() {
    use barnardia_core::SlidingSchedule;
    let mut plan = SlidingSchedule::new(candidates(7), 4, 2, 7).unwrap();
    let mut windows = 0;
    while let Some(window) = plan.next_window() {
        let ids = window.candidates.iter().map(|c| c.id.clone()).collect();
        plan.observe(&Observation::Complete(ids)).unwrap();
        windows += 1;
    }

    assert_eq!(windows, 3);
    assert_eq!(plan.result().ids, ["0", "1", "2", "3", "4", "5", "6"]);
    assert!(plan.result().complete);
    assert!(SlidingSchedule::new(candidates(3), 4, 0, 2).is_err());
    assert!(SlidingSchedule::new(candidates(3), 4, 5, 2).is_err());
    assert!(
        SlidingSchedule::new(candidates(0), 4, 2, 2)
            .unwrap()
            .result()
            .complete
    );
}

#[test]
fn seeded_random_partition_is_balanced_reproducible_and_preserves_local_order() {
    use barnardia_core::Partition;
    let candidates: Vec<Candidate> = (0..20)
        .map(|i| Candidate {
            id: format!("{i:02}"),
            text: format!("text {i}"),
        })
        .collect();
    let build = |seed| {
        DealSchedule::with_partition_seed(candidates.clone(), 5, 1, 4, Partition::Random, seed)
            .unwrap()
    };
    let first = build(42);
    let again = build(42);
    let other = build(43);

    assert_eq!(first.preliminary_windows(), again.preliminary_windows());
    assert_ne!(first.preliminary_windows(), other.preliminary_windows());
    let mut seen = std::collections::HashSet::new();
    for hand in first.preliminary_windows() {
        assert_eq!(hand.candidates.len(), 5);
        assert!(hand
            .candidates
            .windows(2)
            .all(|pair| pair[0].id < pair[1].id));
        for candidate in &hand.candidates {
            assert!(seen.insert(candidate.id.clone()));
        }
    }
    assert_eq!(seen.len(), candidates.len());
}

#[test]
fn top_window_limits_candidates_and_validates_the_full_pool() {
    let candidates: Vec<Candidate> = (0..5)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let plan = DealSchedule::top_window(candidates.clone(), 3, 2).unwrap();

    assert_eq!(plan.preliminary_windows()[0].candidates, candidates[..3]);
    let result = plan.finish(
        &[Observation::Complete(vec![
            "2".into(),
            "1".into(),
            "0".into(),
        ])],
        None,
    );
    assert!(result.complete);
    assert_eq!(result.ids, ["2", "1"]);
    assert!(DealSchedule::top_window(candidates.clone(), 3, 4).is_err());
    let mut duplicate = candidates;
    duplicate[4].id = duplicate[0].id.clone();
    assert!(DealSchedule::top_window(duplicate, 3, 2).is_err());
    assert!(
        DealSchedule::top_window(vec![], 3, 5)
            .unwrap()
            .finish(&[], None)
            .complete
    );
}

#[test]
fn truncate_candidates_preserves_unicode_boundaries() {
    use barnardia_core::truncate_candidate_texts;
    let mut candidates = vec![
        Candidate {
            id: "a".into(),
            text: "東京駅前".into(),
        },
        Candidate {
            id: "b".into(),
            text: "東京".into(),
        },
    ];

    assert_eq!(truncate_candidate_texts(&mut candidates, 3), 1);
    assert_eq!(candidates[0].text, "東京駅");
    assert_eq!(candidates[1].text, "東京");
    assert_eq!(truncate_candidate_texts(&mut candidates, 0), 2);
    assert!(candidates.iter().all(|candidate| candidate.text.is_empty()));
}

#[test]
fn best_effort_repairs_only_valid_partial_final_observations() {
    use barnardia_core::Provenance;
    let single = DealSchedule::new(candidates(2), 2, 1, 2).unwrap();
    let partial = Observation::Partial(vec!["1".into()]);
    let result = single.finish_best_effort(std::slice::from_ref(&partial), None);

    assert_eq!(result.ids, ["1", "0"]);
    assert_eq!(
        result.provenance,
        [Provenance::PartialWindow, Provenance::RetrievalOrder]
    );
    assert!(!result.complete);
    assert_eq!(
        single.finish(std::slice::from_ref(&partial), None).ids,
        ["0", "1"]
    );
    for ids in [vec!["unknown".into()], vec!["1".into(), "1".into()], vec![]] {
        let result = single.finish_best_effort(&[Observation::Partial(ids)], None);
        assert_eq!(result.ids, ["0", "1"]);
        assert_eq!(
            result.provenance,
            [Provenance::RetrievalOrder, Provenance::RetrievalOrder]
        );
    }
    let multi = DealSchedule::new(candidates(6), 3, 1, 2).unwrap();
    let preliminary: Vec<_> = multi.preliminary_windows().iter().map(reverse).collect();
    let result =
        multi.finish_best_effort(&preliminary, Some(&Observation::Partial(vec!["5".into()])));
    assert_eq!(result.ids, ["5", "4"]);
    let invalid_preliminary = vec![
        Observation::Partial(vec!["4".into()]),
        preliminary[1].clone(),
    ];
    assert_eq!(
        multi.finish_best_effort(&invalid_preliminary, None).ids,
        ["0", "1"]
    );
}

#[test]
fn repair_can_promote_a_preliminary_runner_up() {
    use barnardia_core::Provenance;
    let candidates = (0..8)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let plan = DealSchedule::new(candidates, 4, 1, 2).unwrap();
    let preliminary: Vec<_> = plan
        .preliminary_windows()
        .iter()
        .map(|window| {
            Observation::Complete(
                window
                    .candidates
                    .iter()
                    .map(|candidate| candidate.id.clone())
                    .collect(),
            )
        })
        .collect();
    let final_window = plan.final_window(&preliminary).unwrap().unwrap();
    let final_result = Observation::Complete(
        final_window
            .candidates
            .iter()
            .map(|candidate| candidate.id.clone())
            .collect(),
    );
    let previous = plan.finish(&preliminary, Some(&final_result));
    let window = plan
        .repair_window(&preliminary, &final_result, 4)
        .unwrap()
        .unwrap();

    assert_eq!(
        window
            .candidates
            .iter()
            .map(|candidate| candidate.id.as_str())
            .collect::<Vec<_>>(),
        ["0", "1", "2", "3"]
    );
    let repaired = plan.finish_repair(
        &window,
        &Observation::Complete(vec!["2".into(), "0".into(), "1".into(), "3".into()]),
        &previous,
    );
    assert_eq!(repaired.ids, ["2", "0"]);
    assert_eq!(
        repaired.provenance,
        [Provenance::RepairWindow, Provenance::RepairWindow]
    );
    let failed = plan.finish_repair(&window, &Observation::Failed("timeout".into()), &previous);
    assert!(!failed.complete);
    assert_eq!(failed.ids, previous.ids);
    assert!(plan.repair_window(&preliminary, &final_result, 3).is_err());
}

#[test]
fn adaptive_repair_opens_only_when_final_membership_changes() {
    let schedule = DealSchedule::new(candidates(8), 4, 2, 2)
        .unwrap()
        .with_repair_min_replacements(Some(1));
    let preliminary: Vec<_> = schedule.preliminary_windows().iter().map(reverse).collect();
    let final_window = schedule.final_window(&preliminary).unwrap().unwrap();
    let identity = Observation::Complete(
        final_window
            .candidates
            .iter()
            .map(|c| c.id.clone())
            .collect(),
    );

    assert!(schedule
        .repair_window(&preliminary, &identity, 4)
        .unwrap()
        .is_none());
    assert!(schedule
        .repair_window(&preliminary, &reverse(&final_window), 4)
        .unwrap()
        .is_some());
}
