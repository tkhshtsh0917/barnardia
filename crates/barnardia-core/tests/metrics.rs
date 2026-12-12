use barnardia_core::metrics::{ndcg_at_k, select_udcg_fixed, udcg_fixed};

#[test]
fn ndcg_uses_all_qrels_for_ideal_and_unjudged_gain_is_zero() {
    let qrels = vec![
        ("a".into(), 2.0),
        ("b".into(), 1.0),
        ("missing".into(), 3.0),
    ];
    let ranking = vec!["unknown".into(), "a".into(), "b".into()];
    let expected = (2.0 / 3.0_f64.log2()) / (3.0 + 2.0 / 3.0_f64.log2());

    assert!((ndcg_at_k(&ranking, &qrels, 2).unwrap().unwrap() - expected).abs() < 1e-12);
    assert_eq!(ndcg_at_k(&[], &[("a".into(), 0.0)], 2).unwrap(), None);
    assert!(ndcg_at_k(&["a".into(), "a".into()], &qrels, 2).is_err());
    assert!(ndcg_at_k(&[], &[("a".into(), f64::NAN)], 2).is_err());
    assert!(ndcg_at_k(&[], &qrels, 0).is_err());
}

#[test]
fn udcg_is_set_based_and_penalizes_negative_utility() {
    let ab = udcg_fixed(&[(0.9, true), (0.9, false)], 1.0 / 3.0).unwrap();
    let ba = udcg_fixed(&[(0.9, false), (0.9, true)], 1.0 / 3.0).unwrap();
    let ac = udcg_fixed(&[(0.9, true), (0.3, true)], 1.0 / 3.0).unwrap();

    assert!((ab - 1.0 / (1.0 + (-0.3_f64).exp())).abs() < 1e-12);
    assert_eq!(ab, ba);
    assert!(ac > ab);
    assert!(udcg_fixed(&[], 1.0 / 3.0).is_err());
    assert!(udcg_fixed(&[(1.1, true)], 1.0 / 3.0).is_err());
    assert!(udcg_fixed(&[(0.5, true)], f64::NAN).is_err());
}

#[test]
fn udcg_fixed_selection_matches_exhaustive_oracle() {
    let values = [
        ("a", 0.9_f64),
        ("b", -0.9),
        ("c", 0.3),
        ("d", 0.1),
        ("e", -0.1),
    ];
    let utilities: Vec<(String, f64)> = values.iter().map(|(id, u)| ((*id).into(), *u)).collect();
    let selected = select_udcg_fixed(&utilities, 2, 1.0 / 3.0).unwrap();

    assert_eq!(selected, ["a", "c"]);
    let score = |i: usize, j: usize| {
        udcg_fixed(
            &[
                (values[i].1.abs(), values[i].1 >= 0.0),
                (values[j].1.abs(), values[j].1 >= 0.0),
            ],
            1.0 / 3.0,
        )
        .unwrap()
    };
    let best = score(0, 2);
    for i in 0..values.len() {
        for j in i + 1..values.len() {
            assert!(best >= score(i, j));
        }
    }
    let ties = vec![("x".into(), -0.5), ("y".into(), 0.0), ("z".into(), -0.0)];
    assert_eq!(select_udcg_fixed(&ties, 3, 0.0).unwrap(), ["x", "y", "z"]);
    assert!(select_udcg_fixed(&utilities, 0, 0.3).is_err());
    assert!(select_udcg_fixed(&utilities, 6, 0.3).is_err());
    assert!(select_udcg_fixed(&[("a".into(), f64::NAN)], 1, 0.3).is_err());
}

#[test]
fn alpha_ndcg_accounts_for_coverage_and_ideal_method() {
    use barnardia_core::metrics::alpha_ndcg_at_k;
    let qrels = vec![
        ("a".into(), vec![true, true, false, false]),
        ("b".into(), vec![true, false, true, false]),
        ("c".into(), vec![false, true, false, true]),
    ];
    let ranking = vec!["b".into(), "c".into()];
    let exact = alpha_ndcg_at_k(&ranking, &qrels, 2, 1.0, true).unwrap();

    assert!((exact.score.unwrap() - 1.0).abs() < 1e-12);
    let greedy = alpha_ndcg_at_k(&ranking, &qrels, 2, 1.0, false).unwrap();
    assert!(!greedy.exact_ideal);
    assert!(greedy.score.unwrap() > 1.0);
    assert!(greedy.ideal_alpha_dcg < exact.ideal_alpha_dcg);
    let unknown = alpha_ndcg_at_k(&["missing".into()], &qrels, 2, 0.5, true).unwrap();
    assert_eq!(unknown.score, Some(0.0));
    let zero = alpha_ndcg_at_k(&[], &[("a".into(), vec![false])], 2, 0.5, true).unwrap();
    assert_eq!(zero.score, None);
}

#[test]
fn alpha_ndcg_validates_labels_and_exact_limit() {
    use barnardia_core::metrics::alpha_ndcg_at_k;
    let qrels = vec![("a".into(), vec![true]), ("b".into(), vec![])];

    assert!(alpha_ndcg_at_k(&[], &qrels, 2, 0.5, true).is_err());
    assert!(alpha_ndcg_at_k(&[], &[], 0, 0.5, true).is_err());
    assert!(alpha_ndcg_at_k(&[], &[], 1, f64::NAN, true).is_err());
    let many: Vec<_> = (0..17).map(|i| (i.to_string(), vec![true])).collect();
    assert!(alpha_ndcg_at_k(&[], &many, 2, 0.5, true).is_err());
    assert!(alpha_ndcg_at_k(&[], &many, 2, 0.5, false).is_ok());
    assert!(alpha_ndcg_at_k(&["a".into(), "a".into()], &[], 1, 0.5, true).is_err());
}

#[test]
fn alpha_ndcg_exact_ideal_matches_all_small_permutations() {
    use barnardia_core::metrics::alpha_ndcg_at_k;
    for seed in 0..32_u32 {
        let qrels: Vec<_> = (0..4)
            .map(|i| {
                (
                    i.to_string(),
                    (0..3)
                        .map(|j| {
                            ((seed.wrapping_mul(17) + (i * 7 + j * 13) as u32) >> (j + 1)) & 1 == 1
                        })
                        .collect(),
                )
            })
            .collect();
        let ideal = alpha_ndcg_at_k(&[], &qrels, 3, 0.5, true)
            .unwrap()
            .ideal_alpha_dcg;
        let mut best = 0.0_f64;
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    if a != b && b != c && a != c {
                        let ranking = vec![a.to_string(), b.to_string(), c.to_string()];
                        best = best.max(
                            alpha_ndcg_at_k(&ranking, &qrels, 3, 0.5, true)
                                .unwrap()
                                .alpha_dcg,
                        );
                    }
                }
            }
        }
        assert!((best - ideal).abs() < 1e-12);
    }
}
