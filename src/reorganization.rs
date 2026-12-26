//! Fleet reorganization suggestions.
//!
//! Suggests adding/removing edges to optimize the fleet graph:
//! - Maximize spectral gap (improve resilience)
//! - Minimize diameter (reduce latency)
//! - Balance load (equalize degree distribution)

use crate::fleet_graph::{CommEdge, FleetGraph};
use crate::laplacian::spectrum;

/// A suggested fleet reorganization.
#[derive(Debug, Clone)]
pub struct Reorganization {
    /// Edges to add.
    pub add_edges: Vec<(usize, usize)>,
    /// Edges to remove.
    pub remove_edges: Vec<(usize, usize)>,
    /// Expected improvement in spectral gap.
    /// The change computed on the graph with the suggestions applied. Each
    /// function says of what.
    pub expected_improvement: f64,
}

impl Reorganization {
    pub fn new(
        add_edges: Vec<(usize, usize)>,
        remove_edges: Vec<(usize, usize)>,
        expected_improvement: f64,
    ) -> Self {
        Self {
            add_edges,
            remove_edges,
            expected_improvement,
        }
    }
}

/// Compute graph diameter (longest shortest path) using BFS.
pub fn diameter(graph: &FleetGraph) -> f64 {
    let n = graph.node_count();
    if n <= 1 {
        return 0.0;
    }
    let adj = graph.undirected_adjacency();
    let mut max_dist = 0.0_f64;

    for s in 0..n {
        let mut dist = vec![f64::INFINITY; n];
        dist[s] = 0.0;
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(s);

        while let Some(u) = queue.pop_front() {
            for v in 0..n {
                if adj[u][v] > 0.0 && dist[v] == f64::INFINITY {
                    dist[v] = dist[u] + 1.0;
                    max_dist = max_dist.max(dist[v]);
                    queue.push_back(v);
                }
            }
        }
    }
    max_dist
}

/// Compute degree balance: ratio of min degree to max degree (1.0 = perfect balance).
pub fn degree_balance(graph: &FleetGraph) -> f64 {
    let n = graph.node_count();
    if n == 0 {
        return 1.0;
    }
    let adj = graph.undirected_adjacency();
    let mut degrees: Vec<f64> = Vec::with_capacity(n);
    for i in 0..n {
        degrees.push((0..n).map(|j| adj[i][j]).sum());
    }
    let max_deg = degrees.iter().cloned().fold(0.0_f64, f64::max);
    let min_deg = degrees.iter().cloned().fold(f64::INFINITY, f64::min);
    if max_deg == 0.0 {
        1.0
    } else {
        min_deg / max_deg
    }
}

/// Compute average shortest path length.
pub fn avg_shortest_path(graph: &FleetGraph) -> f64 {
    let n = graph.node_count();
    if n <= 1 {
        return 0.0;
    }
    let adj = graph.undirected_adjacency();
    let mut total = 0.0;
    let mut count = 0;

    for s in 0..n {
        let mut dist = vec![f64::INFINITY; n];
        dist[s] = 0.0;
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(s);

        while let Some(u) = queue.pop_front() {
            for v in 0..n {
                if adj[u][v] > 0.0 && dist[v] == f64::INFINITY {
                    dist[v] = dist[u] + 1.0;
                    total += dist[v];
                    count += 1;
                    queue.push_back(v);
                }
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        total / count as f64
    }
}

/// Edges to add to raise the Fiedler value (λ₂), chosen one at a time: each
/// round takes the edge whose spectrum is largest, comparing λ₂ first, then λ₃
/// and so on. So a first edge that only removes one of several equal λ₂ can
/// still be chosen. `expected_improvement` is the rise in λ₂ with all the
/// edges added; if there is none, nothing is suggested.
///
/// At most one edge per agent is suggested. The search is slow beyond a few
/// dozen agents.
pub fn suggest_for_spectral_gap(graph: &FleetGraph, max_suggestions: usize) -> Reorganization {
    let n = graph.node_count();
    let none = Reorganization::new(vec![], vec![], 0.0);
    if n < 2 {
        return none;
    }

    let baseline = spectrum(graph).fiedler_value;
    let mut current = graph.clone();
    let mut add_edges = Vec::new();
    for _ in 0..max_suggestions.min(n) {
        let adj = current.undirected_adjacency();
        let mut best: Option<((usize, usize), Vec<f64>)> = None;
        for i in 0..n {
            for j in (i + 1)..n {
                if adj[i][j] != 0.0 {
                    continue;
                }
                let mut modified = current.clone();
                modified.edges.push(CommEdge::new(i, j, 1.0, 1.0));
                let values = spectrum(&modified).eigenvalues;
                if values.iter().any(|x| x.is_nan()) {
                    return none;
                }
                let better = best
                    .as_ref()
                    .is_none_or(|(_, b)| larger(&values, b));
                if better {
                    best = Some(((i, j), values));
                }
            }
        }
        let Some(((i, j), _)) = best else { break };
        current.edges.push(CommEdge::new(i, j, 1.0, 1.0));
        add_edges.push((i, j));
    }

    let gain = spectrum(&current).fiedler_value - baseline;
    if gain > 1e-9 {
        Reorganization::new(add_edges, vec![], gain)
    } else {
        none
    }
}

fn larger(a: &[f64], b: &[f64]) -> bool {
    for (x, y) in a.iter().zip(b).skip(1) {
        if (x - y).abs() > 1e-9 {
            return x > y;
        }
    }
    false
}

/// Suggest reorganization to minimize diameter.
/// Add edges between far-apart nodes.
pub fn suggest_for_diameter(graph: &FleetGraph, max_suggestions: usize) -> Reorganization {
    let n = graph.node_count();
    if n < 2 {
        return Reorganization::new(vec![], vec![], 0.0);
    }

    let adj = graph.undirected_adjacency();
    let baseline_diameter = diameter(graph);

    // BFS from all nodes to find far pairs
    let mut all_dists = vec![vec![f64::INFINITY; n]; n];
    for s in 0..n {
        all_dists[s][s] = 0.0;
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(s);
        while let Some(u) = queue.pop_front() {
            for v in 0..n {
                if adj[u][v] > 0.0 && all_dists[s][v] == f64::INFINITY {
                    all_dists[s][v] = all_dists[s][u] + 1.0;
                    queue.push_back(v);
                }
            }
        }
    }

    // Find far-apart pairs that are not connected
    let mut candidates = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            if adj[i][j] == 0.0 && all_dists[i][j] < f64::INFINITY {
                candidates.push(((i, j), all_dists[i][j]));
            }
        }
    }

    // Sort by distance (add edges between farthest pairs first)
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    candidates.truncate(max_suggestions);

    let add_edges: Vec<(usize, usize)> = candidates.into_iter().map(|(e, _)| e).collect();
    // How much shorter the longest shortest path really gets.
    let improvement = baseline_diameter - diameter(&apply(graph, &add_edges, &[]));

    Reorganization::new(add_edges, vec![], improvement)
}

/// Suggest reorganization to balance load.
/// Add edges to low-degree nodes, remove edges from high-degree nodes.
pub fn suggest_for_balance(graph: &FleetGraph, max_suggestions: usize) -> Reorganization {
    let n = graph.node_count();
    if n < 2 {
        return Reorganization::new(vec![], vec![], 0.0);
    }

    let adj = graph.undirected_adjacency();
    let mut degrees: Vec<(usize, f64)> = (0..n)
        .map(|i| {
            let deg: f64 = (0..n).map(|j| adj[i][j]).sum();
            (i, deg)
        })
        .collect();

    degrees.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut add_edges = Vec::new();
    let mut remove_edges = Vec::new();

    // Connect low-degree nodes to each other
    let low_count = (n / 3).max(1);
    for i in 0..low_count.min(degrees.len()) {
        for j in (i + 1)..low_count.min(degrees.len()) {
            let (a, _) = degrees[i];
            let (b, _) = degrees[j];
            if adj[a][b] == 0.0 {
                add_edges.push((a, b));
                if add_edges.len() >= max_suggestions {
                    break;
                }
            }
        }
        if add_edges.len() >= max_suggestions {
            break;
        }
    }

    // Find redundant edges from high-degree nodes
    let high_start = n.saturating_sub(n / 3);
    for i in high_start..degrees.len() {
        let (a, deg_a) = degrees[i];
        if deg_a > (n - 1) as f64 / 2.0 {
            for j in 0..n {
                if a != j && adj[a][j] > 0.0 {
                    let deg_j: f64 = (0..n).map(|k| adj[j][k]).sum();
                    if deg_j > (n - 1) as f64 / 2.0 {
                        remove_edges.push((a.min(j), a.max(j)));
                    }
                }
            }
        }
    }
    remove_edges.sort_unstable();
    remove_edges.dedup();
    // Never suggest a cut that splits the fleet further.
    let parts = graph.connected_components().len();
    let mut kept: Vec<(usize, usize)> = Vec::new();
    for edge in remove_edges {
        if kept.len() >= max_suggestions {
            break;
        }
        kept.push(edge);
        if apply(graph, &add_edges, &kept).connected_components().len() > parts {
            kept.pop();
        }
    }
    let remove_edges = kept;

    let expected_improvement =
        degree_balance(&apply(graph, &add_edges, &remove_edges)) - degree_balance(graph);
    if expected_improvement.is_nan() || expected_improvement <= 0.0 {
        return Reorganization::new(vec![], vec![], 0.0);
    }

    Reorganization::new(add_edges, remove_edges, expected_improvement)
}

/// The suggestions of the three functions above together: additions for λ₂,
/// then diameter, then balance. `expected_improvement` is the change in λ₂ with
/// them all applied, and can be negative.
pub fn suggest_reorganization(graph: &FleetGraph, max_suggestions: usize) -> Reorganization {
    let gap = suggest_for_spectral_gap(graph, max_suggestions);
    let diam = suggest_for_diameter(graph, max_suggestions);
    let balance = suggest_for_balance(graph, max_suggestions);

    let mut adds: Vec<(usize, usize)> = Vec::new();
    for edge in gap
        .add_edges
        .into_iter()
        .chain(diam.add_edges)
        .chain(balance.add_edges)
    {
        let edge = (edge.0.min(edge.1), edge.0.max(edge.1));
        if adds.len() < max_suggestions && !adds.contains(&edge) {
            adds.push(edge);
        }
    }

    let parts = graph.connected_components().len();
    let mut removes: Vec<(usize, usize)> = Vec::new();
    for edge in balance.remove_edges {
        removes.push(edge);
        if apply(graph, &adds, &removes).connected_components().len() > parts {
            removes.pop();
        }
    }

    let improvement =
        spectrum(&apply(graph, &adds, &removes)).fiedler_value - spectrum(graph).fiedler_value;
    Reorganization::new(adds, removes, improvement)
}

/// The graph with edges added and removed in both directions.
fn apply(graph: &FleetGraph, add: &[(usize, usize)], remove: &[(usize, usize)]) -> FleetGraph {
    let mut out = graph.clone();
    out.edges
        .retain(|e| !remove.contains(&(e.from.min(e.to), e.from.max(e.to))));
    out.edges
        .extend(add.iter().map(|&(a, b)| CommEdge::new(a, b, 1.0, 1.0)));
    out
}
