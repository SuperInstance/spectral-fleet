//! Graph Laplacian computation and eigenvalue decomposition.
//!
//! The Laplacian L = D - A encodes graph connectivity in its spectrum:
//! - Number of zero eigenvalues = number of connected components
//! - Fiedler value (2nd smallest eigenvalue) = algebraic connectivity
//! - Spectral gap = λ₂ − λ₁, equal to the Fiedler value
//!
//! We implement eigenvalue decomposition using the Jacobi eigenvalue algorithm
//! for symmetric matrices, which is well-suited for Laplacians.

use crate::fleet_graph::FleetGraph;

/// The spectral decomposition of a graph Laplacian.
#[derive(Debug, Clone)]
pub struct Spectrum {
    /// Eigenvalues sorted in ascending order.
    pub eigenvalues: Vec<f64>,
    /// Corresponding eigenvectors (column-major: eigenvectors[i] is the i-th eigenvector).
    pub eigenvectors: Vec<Vec<f64>>,
    /// The Fiedler value (2nd smallest eigenvalue). Zero for disconnected graphs.
    pub fiedler_value: f64,
    /// λ₂ − λ₁ of the Laplacian, which equals the Fiedler value.
    pub spectral_gap: f64,
    /// Algebraic connectivity = Fiedler value.
    pub algebraic_connectivity: f64,
}

/// Compute the combinatorial Laplacian: L = D - A (undirected).
pub fn combinatorial_laplacian(graph: &FleetGraph) -> Vec<Vec<f64>> {
    let n = graph.node_count();
    let adj = graph.undirected_adjacency();
    let mut lap = vec![vec![0.0; n]; n];
    for i in 0..n {
        let mut degree = 0.0;
        for j in 0..n {
            if i != j {
                degree += adj[i][j];
                lap[i][j] = -adj[i][j];
            }
        }
        lap[i][i] = degree;
    }
    lap
}

/// Compute the normalized Laplacian: L_sys = I - D^{-1/2} A D^{-1/2}.
pub fn normalized_laplacian(graph: &FleetGraph) -> Option<Vec<Vec<f64>>> {
    let n = graph.node_count();
    let adj = graph.undirected_adjacency();
    let mut lap = vec![vec![0.0; n]; n];

    let mut d_inv_sqrt = vec![0.0; n];
    for i in 0..n {
        let degree: f64 = (0..n).map(|j| adj[i][j]).sum();
        d_inv_sqrt[i] = if degree > 0.0 {
            1.0 / degree.sqrt()
        } else {
            0.0
        };
    }

    for i in 0..n {
        for j in 0..n {
            if i == j {
                // An agent with no connections has a zero row (Chung).
                lap[i][j] = if d_inv_sqrt[i] > 0.0 { 1.0 } else { 0.0 };
            } else {
                lap[i][j] = -d_inv_sqrt[i] * adj[i][j] * d_inv_sqrt[j];
            }
        }
    }
    Some(lap)
}

/// Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations.
/// Eigenvalues come back ascending, with `vectors[i]` for `values[i]`. Every
/// entry is NaN ("not known") if the input holds a NaN or infinity, or if the
/// sweeps do not converge.
pub(crate) fn eigen_decompose(mat: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = mat.len();
    let unknown = || (vec![f64::NAN; n], vec![vec![f64::NAN; n]; n]);
    let mut a: Vec<Vec<f64>> = mat.to_vec();
    let scale = a.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
    if !a.iter().flatten().all(|x| x.is_finite()) {
        return unknown();
    }
    let small = scale * 1e-15;
    let mut v = vec![vec![0.0; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    let mut converged = false;
    for _sweep in 0..100 {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                if apq.abs() <= small {
                    continue;
                }
                rotated = true;
                let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for row in a.iter_mut() {
                    let (x, y) = (row[p], row[q]);
                    row[p] = c * x - s * y;
                    row[q] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (a[p][k], a[q][k]);
                    a[p][k] = c * x - s * y;
                    a[q][k] = s * x + c * y;
                }
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                // v[j] is the j-th eigenvector.
                for k in 0..n {
                    let (x, y) = (v[p][k], v[q][k]);
                    v[p][k] = c * x - s * y;
                    v[q][k] = s * x + c * y;
                }
            }
        }
        if !rotated {
            converged = true;
            break;
        }
    }
    if !converged {
        return unknown();
    }

    let mut pairs: Vec<(f64, Vec<f64>)> = v
        .into_iter()
        .enumerate()
        .map(|(i, vector)| (a[i][i], vector))
        .collect();
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
    pairs.into_iter().unzip()
}

/// Compute the spectral decomposition of a fleet graph.
pub fn spectrum(graph: &FleetGraph) -> Spectrum {
    let lap = combinatorial_laplacian(graph);
    let n = graph.node_count();

    if n == 0 {
        return Spectrum {
            eigenvalues: vec![],
            eigenvectors: vec![],
            fiedler_value: 0.0,
            spectral_gap: 0.0,
            algebraic_connectivity: 0.0,
        };
    }

    let (mut eigenvalues, eigenvectors) = eigen_decompose(&lap);
    // A Laplacian has no negative eigenvalues; rounding can leave tiny ones.
    let tiny = 1e-12 * eigenvalues.last().copied().unwrap_or(0.0).abs();
    for value in &mut eigenvalues {
        if value.abs() <= tiny {
            *value = 0.0;
        }
    }

    // Fiedler value = 2nd smallest eigenvalue
    let fiedler_value = if eigenvalues.len() > 1 {
        eigenvalues[1]
    } else {
        0.0
    };

    // λ₁ is zero, so λ₂ − λ₁ is the Fiedler value.
    let spectral_gap = fiedler_value;

    Spectrum {
        eigenvalues,
        eigenvectors,
        fiedler_value,
        spectral_gap,
        algebraic_connectivity: fiedler_value,
    }
}

/// Get the Fiedler vector (eigenvector corresponding to the 2nd smallest eigenvalue).
pub fn fiedler_vector(graph: &FleetGraph) -> Option<Vec<f64>> {
    let spec = spectrum(graph);
    if spec.eigenvectors.len() > 1 {
        Some(spec.eigenvectors[1].clone())
    } else {
        None
    }
}

/// Count connected components from the spectrum (number of zero eigenvalues).
pub fn count_components_from_spectrum(spec: &Spectrum) -> usize {
    spec.eigenvalues
        .iter()
        .filter(|&&e| e.abs() <= 1e-9 * spec.eigenvalues.last().copied().unwrap_or(0.0).abs())
        .count()
}

/// Compute the adjacency matrix eigenvalues.
pub fn adjacency_spectrum(graph: &FleetGraph) -> (Vec<f64>, Vec<Vec<f64>>) {
    let adj = graph.undirected_adjacency();
    eigen_decompose(&adj)
}
