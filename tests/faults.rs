#![allow(clippy::needless_range_loop)]
use spectral_fleet::*;
use std::f64::consts::PI;

#[test]
fn long_path_has_the_published_fiedler_value() {
    // Path graph P_n: lambda_2 = 2 - 2 cos(pi / n).
    let got = laplacian::spectrum(&FleetGraph::path(40)).fiedler_value;
    assert!(
        (got - (2.0 - 2.0 * (PI / 40.0).cos())).abs() < 1e-9,
        "{got}"
    );
}

#[test]
fn star_centre_has_betweenness_one_and_the_highest_centrality() {
    let g = FleetGraph::star(5);
    assert!((bottleneck::betweenness_centrality(&g)[0] - 1.0).abs() < 1e-12);
    // Star K_{1,4}: centre : leaf = 2 : 1, so 2/6 and 1/6.
    let c = bottleneck::spectral_centrality(&g);
    assert!(
        (c[0] - 1.0 / 3.0).abs() < 1e-9 && (c[1] - 1.0 / 6.0).abs() < 1e-9,
        "{c:?}"
    );
}

#[test]
fn diameter_suggestion_reports_the_real_change() {
    let g = FleetGraph::path(9);
    let r = reorganization::suggest_for_diameter(&g, 1);
    // Closing the path into a cycle of 9 takes the diameter from 8 to 4.
    assert_eq!(r.expected_improvement, 4.0);
}

#[test]
fn hub_and_spoke_can_be_made_more_resilient() {
    let r = reorganization::suggest_for_spectral_gap(&FleetGraph::star(5), 3);
    assert_eq!(r.add_edges.len(), 3);
}

#[test]
fn absurd_sizes_do_not_panic() {
    assert!(clustering::spectral_clustering(&FleetGraph::path(4), usize::MAX).len() <= 4);
    assert_eq!(FleetGraph::barbell(0).node_count(), 0);
    let e = embedding::spectral_embedding(&FleetGraph::path(3), 2);
    assert_eq!(embedding::render_ascii(&e, 0, 0), "");
}

#[test]
fn a_saved_graph_with_a_bad_edge_does_not_load() {
    let json = r#"{"agents":[],"edges":[{"from":0,"to":1,"bandwidth":1.0,"latency":1.0}]}"#;
    assert!(serde_json::from_str::<FleetGraph>(json).is_err());
}

#[test]
fn isolated_agent_has_a_zero_row_in_the_normalized_laplacian() {
    let g = FleetGraph::path(1);
    assert_eq!(laplacian::normalized_laplacian(&g).unwrap()[0][0], 0.0);
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

fn random_graph(r: &mut Rng) -> FleetGraph {
    let n = 1 + r.below(8) as usize;
    let mut g = FleetGraph::path(n);
    g.edges.clear();
    for i in 0..n {
        for j in (i + 1)..n {
            if r.below(3) == 0 {
                g.edges.push(CommEdge::new(i, j, 1.0, 1.0));
            }
        }
    }
    g
}

/// Components with some agents and one edge taken out, by flooding.
fn parts(g: &FleetGraph, gone: Option<usize>, cut: Option<(usize, usize)>) -> usize {
    let adj = g.undirected_adjacency();
    let n = adj.len();
    let mut label: Vec<usize> = (0..n).collect();
    for _ in 0..n {
        for i in 0..n {
            for j in 0..n {
                let dropped =
                    Some(i) == gone || Some(j) == gone || cut == Some((i.min(j), i.max(j)));
                if adj[i][j] > 0.0 && !dropped {
                    label[i] = label[i].min(label[j]);
                }
            }
        }
    }
    (0..n).filter(|&i| Some(i) != gone && label[i] == i).count()
}

/// Every simple path from `a` to `b`, the slow way.
fn walk(adj: &[Vec<f64>], path: &mut Vec<usize>, b: usize, out: &mut Vec<Vec<usize>>) {
    let at = path[path.len() - 1];
    if at == b {
        out.push(path.clone());
        return;
    }
    for v in 0..adj.len() {
        if adj[at][v] > 0.0 && !path.contains(&v) {
            path.push(v);
            walk(adj, path, b, out);
            path.pop();
        }
    }
}

#[test]
fn graph_measures_match_brute_force() {
    let mut r = Rng(7);
    for _ in 0..600 {
        let g = random_graph(&mut r);
        let n = g.node_count();
        let adj = g.undirected_adjacency();

        let whole = parts(&g, None, None);
        let cut: Vec<usize> = (0..n)
            .filter(|&v| parts(&g, Some(v), None) > whole)
            .collect();
        assert_eq!(bottleneck::find_bridge_agents(&g), cut, "{:?}", g.edges);
        let mut bridges = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                if adj[i][j] > 0.0 && parts(&g, None, Some((i, j))) > whole {
                    bridges.push((i, j));
                }
            }
        }
        assert_eq!(bottleneck::find_bridge_edges(&g), bridges);

        let mut want = vec![0.0; n];
        for a in 0..n {
            for b in (a + 1)..n {
                let mut all = Vec::new();
                walk(&adj, &mut vec![a], b, &mut all);
                let Some(short) = all.iter().map(Vec::len).min() else {
                    continue;
                };
                all.retain(|p| p.len() == short);
                for v in (0..n).filter(|&v| v != a && v != b) {
                    let through = all.iter().filter(|p| p.contains(&v)).count();
                    want[v] += through as f64 / all.len() as f64;
                }
            }
        }
        if n > 2 {
            let pairs = ((n - 1) * (n - 2) / 2) as f64;
            for (got, w) in bottleneck::betweenness_centrality(&g).iter().zip(&want) {
                assert!((got - w / pairs).abs() < 1e-9);
            }
        }

        let spec = laplacian::spectrum(&g);
        let lap = laplacian::combinatorial_laplacian(&g);
        for (value, v) in spec.eigenvalues.iter().zip(&spec.eigenvectors) {
            for i in 0..n {
                let lv: f64 = (0..n).map(|j| lap[i][j] * v[j]).sum();
                assert!((lv - value * v[i]).abs() < 1e-9);
            }
        }
        assert_eq!(laplacian::count_components_from_spectrum(&spec), whole);
    }
}

#[test]
fn a_large_weighted_graph_still_converges() {
    let mut r = Rng(11);
    let mut g = FleetGraph::complete(120);
    for e in &mut g.edges {
        e.bandwidth = r.below(1000) as f64 * 1e3;
    }
    let spec = laplacian::spectrum(&g);
    let lap = laplacian::combinatorial_laplacian(&g);
    let scale = spec.eigenvalues[119];
    for (value, v) in spec.eigenvalues.iter().zip(&spec.eigenvectors) {
        for (row, x) in lap.iter().zip(v) {
            let lv: f64 = row.iter().zip(v).map(|(a, b)| a * b).sum();
            assert!((lv - value * x).abs() < 1e-9 * scale);
        }
    }
}

#[test]
fn a_very_long_chain_has_cut_points_without_overflow() {
    std::thread::Builder::new()
        .stack_size(64 * 1024)
        .spawn(|| {
            assert_eq!(
                bottleneck::find_bridge_agents(&FleetGraph::path(2000)).len(),
                1998
            )
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn two_teams_are_found_at_the_smallest_limit() {
    let spec = laplacian::spectrum(&FleetGraph::barbell(5));
    assert_eq!(clustering::optimal_k(&spec.eigenvalues, 2), 2);
}

#[test]
fn balance_suggestions_report_the_computed_change() {
    let g = FleetGraph::cycle(9);
    let r = reorganization::suggest_for_balance(&g, 3);
    // A ring is already balanced: there is nothing to gain.
    assert!(r.add_edges.is_empty() && r.remove_edges.is_empty());
    assert_eq!(r.expected_improvement, 0.0);
}

#[test]
fn a_bad_edge_is_an_error_not_a_panic() {
    let mut d = dynamics::FleetDynamics::new(FleetGraph::path(3));
    assert!(d.add_edge(0, 9, 1.0, 1.0).is_err());
    assert!(d.add_edge(0, 2, f64::NAN, 1.0).is_err());
    assert_eq!(d.history.len(), 1);
    assert!(FleetGraph::from_github_org(vec![], vec![("a".into(), "b".into(), 1.0)]).is_err());
    let e = embedding::tsne_embedding(&FleetGraph::path(3), f64::NAN, usize::MAX);
    assert!(e.coordinates.is_empty());
}
