use barnardia_core::{preference::PreferenceGraph, Candidate, Observation, Window};

fn window(ids: &[&str]) -> Window {
    Window {
        id: 0,
        candidates: ids
            .iter()
            .map(|id| Candidate {
                id: (*id).into(),
                text: String::new(),
            })
            .collect(),
    }
}

#[test]
fn cycles_and_incomparable_components_remain_distinct() {
    let mut graph =
        PreferenceGraph::new(["a", "b", "c", "d"].map(str::to_string).to_vec()).unwrap();
    graph
        .observe(
            &window(&["a", "b"]),
            &Observation::Complete(vec!["a".into(), "b".into()]),
        )
        .unwrap();
    graph
        .observe(
            &window(&["b", "c"]),
            &Observation::Complete(vec!["b".into(), "c".into()]),
        )
        .unwrap();
    let before = graph.layers();

    assert_eq!(before[0].components, vec![vec!["a"], vec!["d"]]);
    assert_eq!(before[1].components, vec![vec!["b"]]);
    assert_eq!(before[2].components, vec![vec!["c"]]);
    assert!(graph
        .observe(
            &window(&["c", "a"]),
            &Observation::Partial(vec!["c".into()])
        )
        .is_err());
    assert_eq!(graph.layers(), before);
    graph
        .observe(
            &window(&["c", "a"]),
            &Observation::Complete(vec!["c".into(), "a".into()]),
        )
        .unwrap();
    let layers = graph.layers();
    assert_eq!(layers.len(), 1);
    assert_eq!(layers[0].components, vec![vec!["a", "b", "c"], vec!["d"]]);
}

#[test]
fn unknown_and_malformed_windows_do_not_change_graph() {
    let mut graph = PreferenceGraph::new(vec!["a".into(), "b".into()]).unwrap();
    let before = graph.layers();

    assert!(graph
        .observe(
            &window(&["a", "x"]),
            &Observation::Complete(vec!["a".into(), "x".into()])
        )
        .is_err());
    assert!(graph
        .observe(
            &window(&["a", "b"]),
            &Observation::Complete(vec!["a".into(), "a".into()])
        )
        .is_err());
    assert_eq!(graph.layers(), before);
    assert!(PreferenceGraph::new(vec!["a".into(), "a".into()]).is_err());
}

#[test]
fn all_three_node_graphs_preserve_reachability_and_sccs() {
    let ids = ["a", "b", "c"];
    let edges = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)];
    for mask in 0..64 {
        let mut graph = PreferenceGraph::new(ids.map(str::to_string).to_vec()).unwrap();
        let mut reach = [[false; 3]; 3];
        for (i, row) in reach.iter_mut().enumerate() {
            row[i] = true;
        }
        for (bit, &(a, b)) in edges.iter().enumerate() {
            if mask & (1 << bit) != 0 {
                reach[a][b] = true;
                graph
                    .observe(
                        &window(&[ids[a], ids[b]]),
                        &Observation::Complete(vec![ids[a].into(), ids[b].into()]),
                    )
                    .unwrap();
            }
        }
        for k in 0..3 {
            for i in 0..3 {
                for j in 0..3 {
                    reach[i][j] |= reach[i][k] && reach[k][j];
                }
            }
        }
        let mut positions = [(0, 0); 3];
        for (layer, group) in graph.layers().iter().enumerate() {
            for (component, members) in group.components.iter().enumerate() {
                for member in members {
                    positions[ids.iter().position(|id| *id == member).unwrap()] =
                        (layer, component);
                }
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                if reach[i][j] && reach[j][i] {
                    assert_eq!(positions[i], positions[j]);
                }
                if reach[i][j] && !reach[j][i] {
                    assert!(positions[i].0 < positions[j].0);
                }
            }
        }
    }
}

#[test]
fn graph_schedule_ranks_with_a_consistent_oracle_and_falls_back_on_failure() {
    use barnardia_core::preference::GraphSchedule;
    let candidates: Vec<Candidate> = (0..5)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let mut schedule = GraphSchedule::new(candidates.clone(), 3).unwrap();
    let mut count = 0;
    while let Some(window) = schedule.next_window() {
        let mut ids: Vec<String> = window.candidates.iter().map(|c| c.id.clone()).collect();
        ids.sort_by(|a, b| b.cmp(a));
        schedule.observe(&Observation::Complete(ids)).unwrap();
        count += 1;
        assert!(count <= 10);
    }

    assert!(schedule.result().complete);
    assert_eq!(schedule.result().ids, ["4", "3", "2"]);
    let mut failed = GraphSchedule::new(candidates, 2).unwrap();
    failed.next_window().unwrap();
    assert!(failed
        .observe(&Observation::Failed("timeout".into()))
        .is_err());
    assert!(failed.next_window().is_none());
    assert_eq!(failed.result().ids, ["0", "1"]);
    assert!(!failed.result().complete);
}

#[test]
fn blitz_schedule_finds_top_three_for_a_transitive_oracle() {
    use barnardia_core::preference::BlitzSchedule;
    let candidates: Vec<Candidate> = (0..25)
        .map(|i| Candidate {
            id: format!("{i:02}"),
            text: i.to_string(),
        })
        .collect();
    let mut schedule = BlitzSchedule::new(candidates, 5, 3).unwrap();
    let mut calls = 0;
    while let Some(window) = schedule.next_window() {
        let mut ids: Vec<String> = window.candidates.iter().map(|c| c.id.clone()).collect();
        ids.sort_by(|a, b| b.cmp(a));
        schedule.observe(&Observation::Complete(ids)).unwrap();
        calls += 1;
        assert!(calls <= 40);
    }

    assert!(schedule.result().complete, "{:?}", schedule.result().reason);
    assert_eq!(schedule.result().ids, ["24", "23", "22"]);
    assert!(calls > 1);
}

#[test]
fn blitz_rejects_invalid_observations_and_small_windows() {
    use barnardia_core::preference::BlitzSchedule;
    let candidates = window(&["a", "b", "c"]).candidates;

    assert!(BlitzSchedule::new(candidates.clone(), 1, 1).is_err());
    let mut plan = BlitzSchedule::new(candidates, 2, 2).unwrap();
    let first = plan.next_window().unwrap();
    assert!(plan
        .observe(&Observation::Partial(vec![first.candidates[0].id.clone()]))
        .is_err());
    assert!(!plan.result().complete);
    assert_eq!(plan.result().ids, ["a", "b"]);
}

#[test]
fn blitz_collapses_conflicting_comparisons_and_marks_tied_results() {
    use barnardia_core::{preference::BlitzSchedule, Provenance};
    let candidates: Vec<Candidate> = (0..6)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let mut schedule = BlitzSchedule::new(candidates, 3, 2).unwrap();
    for (expected, ranking) in [
        (vec!["0", "1", "2"], vec!["2", "0", "1"]),
        (vec!["3", "4", "5"], vec!["4", "5", "3"]),
        (vec!["2", "4", "0"], vec!["0", "2", "4"]),
    ] {
        let window = schedule.next_window().unwrap();
        assert_eq!(
            window
                .candidates
                .iter()
                .map(|c| c.id.as_str())
                .collect::<Vec<_>>(),
            expected
        );
        schedule
            .observe(&Observation::Complete(
                ranking.into_iter().map(str::to_string).collect(),
            ))
            .unwrap();
    }

    assert!(schedule.next_window().is_none());
    let result = schedule.result();
    assert!(result.complete);
    assert_eq!(result.ids, ["0", "2"]);
    assert_eq!(
        result.provenance,
        [Provenance::BlitzRankTie, Provenance::BlitzRankTie]
    );
}

#[test]
fn blitz_initial_full_windows_match_sequential_schedule() {
    use barnardia_core::preference::BlitzSchedule;
    let candidates: Vec<Candidate> = (0..10)
        .map(|i| Candidate {
            id: i.to_string(),
            text: i.to_string(),
        })
        .collect();
    let mut schedule = BlitzSchedule::new(candidates, 3, 2).unwrap();
    let cover = schedule.initial_cover();

    assert_eq!(cover.len(), 3);
    for window in cover {
        assert_eq!(schedule.next_window(), Some(window.clone()));
        let ids = window
            .candidates
            .iter()
            .rev()
            .map(|c| c.id.clone())
            .collect();
        schedule.observe(&Observation::Complete(ids)).unwrap();
    }
    assert!(schedule.initial_cover().is_empty());
}

#[test]
fn reachability_crosses_multiple_bitset_words() {
    let ids: Vec<String> = (0..130).map(|i| format!("{i:03}")).collect();
    let mut graph = PreferenceGraph::new(ids.clone()).unwrap();
    for pair in ids.windows(2) {
        let input = window(&[&pair[0], &pair[1]]);
        graph
            .observe(&input, &Observation::Complete(pair.to_vec()))
            .unwrap();
    }

    assert_eq!(graph.layers().len(), 130);
    let input = window(&[&ids[128], &ids[63]]);
    graph
        .observe(
            &input,
            &Observation::Complete(vec![ids[128].clone(), ids[63].clone()]),
        )
        .unwrap();
    let layers = graph.layers();
    assert_eq!(layers.len(), 65);
    assert_eq!(layers[63].components[0], ids[63..=128]);
    assert_eq!(layers[64].components[0], ["129"]);
}
