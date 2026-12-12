use barnardia_core::selection::select_mmr;

#[test]
fn mmr_balances_relevance_and_redundancy() {
    let candidates = vec![("a".into(), 0.9), ("b".into(), 0.8), ("c".into(), 0.7)];
    let similarity = vec![
        vec![1.0, 0.9, 0.1],
        vec![0.9, 1.0, 0.2],
        vec![0.1, 0.2, 1.0],
    ];

    assert_eq!(
        select_mmr(&candidates, &similarity, 3, 0.5).unwrap(),
        ["a", "c", "b"]
    );
    assert_eq!(
        select_mmr(&candidates, &similarity, 3, 1.0).unwrap(),
        ["a", "b", "c"]
    );
    assert_eq!(
        select_mmr(&candidates, &similarity, 0, 0.0).unwrap(),
        Vec::<String>::new()
    );
    assert_eq!(
        select_mmr(&candidates, &similarity, 2, 0.0).unwrap(),
        ["a", "c"]
    );
}

#[test]
fn mmr_rejects_invalid_inputs_and_preserves_ties() {
    let tied = vec![("a".into(), 0.5), ("b".into(), 0.5)];
    let matrix = vec![vec![1.0, 0.5], vec![0.5, 1.0]];

    assert_eq!(select_mmr(&tied, &matrix, 2, 0.5).unwrap(), ["a", "b"]);
    assert!(select_mmr(&tied, &matrix, 3, 0.5).is_err());
    assert!(select_mmr(&tied, &matrix, 1, f64::NAN).is_err());
    assert!(select_mmr(&tied, &[vec![1.0]], 1, 0.5).is_err());
    assert!(select_mmr(&tied, &[vec![1.0, 0.2], vec![0.3, 1.0]], 1, 0.5).is_err());
    assert!(select_mmr(&tied, &[vec![1.0, f64::NAN], vec![f64::NAN, 1.0]], 1, 0.5).is_err());
    assert!(select_mmr(&[("a".into(), 0.4), ("a".into(), 0.1)], &matrix, 1, 0.5).is_err());
    assert!(select_mmr(&[("a".into(), 1.1)], &[vec![1.0]], 1, 0.5).is_err());
}

#[test]
fn facility_location_covers_reference_items_and_checks_inputs() {
    use barnardia_core::selection::select_facility_location;
    let candidates = vec![("a".into(), 0.9), ("b".into(), 0.8), ("c".into(), 0.7)];
    let coverage = vec![vec![1.0, 0.9, 0.0], vec![0.0, 0.1, 1.0]];

    assert_eq!(
        select_facility_location(&candidates, &coverage, &[1.0, 1.0], 2, 0.0).unwrap(),
        ["a", "c"]
    );
    assert_eq!(
        select_facility_location(&candidates, &coverage, &[1.0, 1.0], 2, 1.0).unwrap(),
        ["a", "b"]
    );
    assert_eq!(
        select_facility_location(&candidates, &[], &[], 2, 0.0).unwrap(),
        ["a", "b"]
    );
    assert!(select_facility_location(&candidates, &coverage, &[1.0], 2, 0.5).is_err());
    assert!(select_facility_location(&candidates, &[vec![0.0]], &[1.0], 1, 0.5).is_err());
    assert!(select_facility_location(&candidates, &coverage, &[1.0, f64::NAN], 1, 0.5).is_err());
    assert!(select_facility_location(&candidates, &coverage, &[1.0, 1.0], 4, 0.5).is_err());
}

#[test]
fn facility_location_greedy_obeys_known_small_oracle() {
    use barnardia_core::selection::select_facility_location;
    let candidates = vec![
        ("a".into(), 0.0),
        ("b".into(), 0.0),
        ("c".into(), 0.0),
        ("d".into(), 0.0),
    ];
    let coverage = vec![
        vec![1.0, 1.0, 0.0, 0.0],
        vec![1.0, 0.0, 1.0, 0.0],
        vec![0.0, 1.0, 0.0, 1.0],
    ];
    let out = select_facility_location(&candidates, &coverage, &[1.0; 3], 2, 0.0).unwrap();

    assert_eq!(out, ["a", "b"]);
    let score = |a: usize, b: usize| {
        coverage
            .iter()
            .map(|row| f64::max(row[a], row[b]))
            .sum::<f64>()
    };
    let greedy = score(0, 1);
    let optimum = (0..4)
        .flat_map(|a| ((a + 1)..4).map(move |b| (a, b)))
        .map(|(a, b)| score(a, b))
        .fold(0.0_f64, f64::max);
    assert!(greedy >= (1.0 - (-1.0_f64).exp()) * optimum);
}

#[test]
fn xquad_selects_uncovered_intent_and_validates_probabilities() {
    use barnardia_core::selection::select_xquad;
    let docs = vec![("a".into(), 0.9), ("b".into(), 0.8), ("c".into(), 0.7)];
    let coverage = vec![vec![1.0, 1.0, 0.0], vec![0.0, 0.0, 1.0]];

    assert_eq!(
        select_xquad(&docs, &coverage, &[0.5, 0.5], 2, 1.0).unwrap(),
        ["a", "c"]
    );
    assert_eq!(
        select_xquad(&docs, &coverage, &[0.5, 0.5], 2, 0.0).unwrap(),
        ["a", "b"]
    );
    assert!(select_xquad(&docs, &coverage, &[0.2, 0.2], 2, 1.0).is_err());
    assert!(select_xquad(&docs, &[vec![1.0]], &[1.0], 2, 1.0).is_err());
}

#[test]
fn required_coverage_finds_optimum_and_distinguishes_infeasible() {
    use barnardia_core::selection::select_required_coverage;
    let docs = vec![("a".into(), 1.0), ("b".into(), 0.99), ("c".into(), 0.4)];
    let coverage = vec![vec![true, true, false], vec![false, false, true]];

    assert_eq!(
        select_required_coverage(&docs, &coverage, &[3, 1, 3], 6, 2).unwrap(),
        Some(vec!["a".into(), "c".into()])
    );
    assert_eq!(
        select_required_coverage(&docs, &coverage, &[3, 1, 3], 4, 2).unwrap(),
        Some(vec!["b".into(), "c".into()])
    );
    assert_eq!(
        select_required_coverage(&docs, &coverage, &[3, 1, 3], 3, 2).unwrap(),
        None
    );
    assert_eq!(
        select_required_coverage(&docs, &coverage, &[3, 1, 3], 10, 1).unwrap(),
        None
    );
    assert_eq!(
        select_required_coverage(&[], &[], &[], 0, 0).unwrap(),
        Some(vec![])
    );
    assert!(select_required_coverage(&docs, &[vec![true]], &[3, 1, 3], 10, 2).is_err());
    assert_eq!(
        select_required_coverage(&docs, &[], &[u64::MAX, 1, 0], u64::MAX, 2).unwrap(),
        Some(vec!["a".into(), "c".into()])
    );
}

#[test]
fn evidence_completion_keeps_existing_evidence_and_fills_missing_requirements() {
    use barnardia_core::selection::complete_required_coverage;
    let candidates = [
        ("selected".into(), 0.2),
        ("duplicate".into(), 0.9),
        ("bridge".into(), 0.1),
    ];
    let coverage = [vec![true, true, false], vec![false, false, true]];
    let pinned = ["selected".into()];

    assert_eq!(
        complete_required_coverage(&candidates, &coverage, &[2, 1, 2], 4, 2, &pinned).unwrap(),
        Some(vec!["selected".into(), "bridge".into()])
    );
    assert_eq!(
        complete_required_coverage(&candidates, &coverage, &[2, 1, 2], 3, 2, &pinned).unwrap(),
        None
    );
}
