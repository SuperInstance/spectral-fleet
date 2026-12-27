//! Bottleneck detection in fleet communication graphs.
//!
//! Identifies agents that are critical communication hubs using:
//! - Betweenness centrality (shortest-path based)
//! - Spectral centrality (eigenvector-based importance)
//! - Bridge detection (edges whose removal disconnects the graph)
//!
//! Suggests replication of bottleneck agents or bypass edges.

use crate::fleet_graph::{CommEdge, FleetGraph};
use crate::laplacian::eigen_decompose;

/// A detected bottleneck agent.
#[derive(Debug, Clone)]
pub struct Bottleneck {
    /// Index of the bottleneck agent.
    pub agent: usize,
    /// Betweenness centrality score [0, 1].
    pub betweenness: f64,
    /// Spectral centrality score.
    pub spectral_centrality: f64,
    /// Whether this agent is a bridge (its removal would disconnect the graph).
    pub is_bridge: bool,
}

impl Bottleneck {
    pub fn new(agent: usize, betweenness: f64, spectral_centrality: f64, is_bridge: bool) -> Self {
        Self {
            agent,
            betweenness,
            spectral_centrality,
            is_bridge,
        }
    }
}

/// A suggested bypass edge to reduce bottleneck impact.
#[derive(Debug, Clone)]
pub struct BypassSuggestion {
    pub from: usize,
    pub to: usize,
    pub reason: String,
    /// The drop in the bottleneck agent's betweenness if this edge is added.
    pub estimated_improvement: f64,
}

/// Count shortest paths through each node using BFS from source.
/// Returns (number_of_shortest_paths_to_each_node, dependency of each node).
fn brandes_bfs(graph: &FleetGraph, source: usize) -> (Vec<f64>, Vec<f64>) {
    let n = graph.node_count();
    let adj = graph.undirected_adjacency();

    let mut sigma = vec![0.0_f64; n]; // number of shortest paths
    let mut dist = vec![-1.0_f64; n];
    let mut pred: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut stack = Vec::new();

    sigma[source] = 1.0;
    dist[source] = 0.0;
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(source);

    while let Some(v) = queue.pop_front() {
        stack.push(v);
        for w in 0..n {
            if adj[v][w] > 0.0 {
                // w is a neighbor of v
                if dist[w] < 0.0 {
                    // w found for the first time
                    dist[w] = dist[v] + 1.0;
                    queue.push_back(w);
                }
                if (dist[w] - dist[v] - 1.0).abs() < 1e-10 {
                    // Shortest path to w via v
                    sigma[w] += sigma[v];
                    pred[w].push(v);
                }
            }
        }
    }

    // Back-propagation
    let mut delta = vec![0.0_f64; n];
    while let Some(w) = stack.pop() {
        for &v in &pred[w] {
            delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w]);
        }
    }

    (sigma, delta)
}

/// Compute betweenness centrality for all agents.
/// Uses Brandes' algorithm for undirected, unweighted graphs.
pub fn betweenness_centrality(graph: &FleetGraph) -> Vec<f64> {
    let n = graph.node_count();
    if n == 0 {
        return vec![];
    }

    let mut cb = vec![0.0; n];

    for s in 0..n {
        let (_, delta) = brandes_bfs(graph, s);
        for w in 0..n {
            if w != s {
                cb[w] += delta[w];
            }
        }
    }

    // Normalize for undirected graph: divide by 2 and by (n-1)(n-2)
    let norm = if n > 2 {
        // Every pair was counted from both ends.
        1.0 / ((n - 1) as f64 * (n - 2) as f64)
    } else {
        1.0
    };
    for x in &mut cb {
        *x *= norm;
    }

    cb
}

/// Compute spectral centrality using the eigenvector of the largest eigenvalue
/// of the adjacency matrix.
pub fn spectral_centrality(graph: &FleetGraph) -> Vec<f64> {
    let n = graph.node_count();
    if n == 0 {
        return vec![];
    }
    let (values, vectors) = eigen_decompose(&graph.undirected_adjacency());
    let top = values[n - 1];
    if top.is_nan() {
        return vec![f64::NAN; n];
    }
    // The uniform vector projected onto the leading eigenspace. This is what
    // power iteration aims at, without oscillating on bipartite graphs.
    let mut v = vec![0.0; n];
    for (value, vector) in values.iter().zip(&vectors) {
        if top - value <= 1e-9 * top.abs() {
            let weight: f64 = vector.iter().sum();
            for (x, y) in v.iter_mut().zip(vector) {
                *x += weight * y;
            }
        }
    }
    for x in &mut v {
        *x = x.abs();
    }

    let sum: f64 = v.iter().sum();
    if sum > 1e-15 {
        for x in &mut v {
            *x /= sum;
        }
    }

    v
}

/// Detect all bottleneck agents in the fleet.
pub fn detect_bottlenecks(graph: &FleetGraph, threshold: f64) -> Vec<Bottleneck> {
    let n = graph.node_count();
    let bc = betweenness_centrality(graph);
    let sc = spectral_centrality(graph);
    let bridges = find_bridge_agents(graph);

    let mut bottlenecks = Vec::new();
    for i in 0..n {
        let is_bridge = bridges.contains(&i);
        if bc[i] >= threshold || is_bridge {
            bottlenecks.push(Bottleneck::new(
                i,
                bc[i],
                sc.get(i).copied().unwrap_or(0.0),
                is_bridge,
            ));
        }
    }

    bottlenecks.sort_by(|a, b| {
        b.betweenness
            .partial_cmp(&a.betweenness)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    bottlenecks
}

/// Articulation points and bridge edges, by Tarjan's search on a stack of its
/// own, so a long chain of agents cannot overflow the call stack.
fn cut_points_and_edges(adj: &[Vec<f64>]) -> (Vec<usize>, Vec<(usize, usize)>) {
    let n = adj.len();
    let (mut disc, mut low) = (vec![0usize; n], vec![0usize; n]);
    let mut cut = vec![false; n];
    let mut bridges = Vec::new();
    let mut time = 0;
    for root in 0..n {
        if disc[root] != 0 {
            continue;
        }
        time += 1;
        (disc[root], low[root]) = (time, time);
        let mut root_children = 0;
        // (agent, parent, next neighbour to look at)
        let mut stack = vec![(root, root, 0)];
        while let Some(&mut (u, parent, ref mut next)) = stack.last_mut() {
            if *next < n {
                let v = *next;
                *next += 1;
                if adj[u][v] <= 0.0 {
                    continue;
                }
                if disc[v] == 0 {
                    time += 1;
                    (disc[v], low[v]) = (time, time);
                    stack.push((v, u, 0));
                } else if v != parent {
                    low[u] = low[u].min(disc[v]);
                }
            } else {
                stack.pop();
                if u == root {
                    continue;
                }
                low[parent] = low[parent].min(low[u]);
                if low[u] > disc[parent] {
                    bridges.push((u.min(parent), u.max(parent)));
                }
                if parent == root {
                    root_children += 1;
                } else if low[u] >= disc[parent] {
                    cut[parent] = true;
                }
            }
        }
        cut[root] = root_children > 1;
    }
    bridges.sort_unstable();
    ((0..n).filter(|&i| cut[i]).collect(), bridges)
}

/// Agents whose removal splits their part of the fleet (articulation points).
pub fn find_bridge_agents(graph: &FleetGraph) -> Vec<usize> {
    cut_points_and_edges(&graph.undirected_adjacency()).0
}

/// Edges whose removal splits their part of the fleet.
pub fn find_bridge_edges(graph: &FleetGraph) -> Vec<(usize, usize)> {
    cut_points_and_edges(&graph.undirected_adjacency()).1
}

/// Suggest bypass edges to reduce bottleneck impact.
pub fn suggest_bypasses(graph: &FleetGraph) -> Vec<BypassSuggestion> {
    let bottlenecks = detect_bottlenecks(graph, 0.1);
    let adj = graph.undirected_adjacency();
    let mut suggestions = Vec::new();

    for bn in &bottlenecks {
        let neighbors: Vec<usize> = (0..adj.len()).filter(|&v| adj[bn.agent][v] > 0.0).collect();
        // Suggest connecting pairs of the bottleneck's neighbors directly
        for i in 0..neighbors.len() {
            for j in (i + 1)..neighbors.len() {
                let a = neighbors[i];
                let b = neighbors[j];
                if adj[a][b] == 0.0 {
                    let mut with_edge = graph.clone();
                    with_edge.edges.push(CommEdge::new(a, b, 1.0, 1.0));
                    let after = betweenness_centrality(&with_edge)[bn.agent];
                    suggestions.push(BypassSuggestion {
                        from: a,
                        to: b,
                        reason: format!(
                            "Bypass for bottleneck agent '{}' (betweenness={:.3})",
                            graph.agents[bn.agent].id, bn.betweenness
                        ),
                        estimated_improvement: bn.betweenness - after,
                    });
                }
            }
        }
    }

    suggestions
}
