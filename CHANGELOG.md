# Changelog

## [0.2.0]

### Fixed
- Eigenvalues did not converge beyond small fleets (a 40-agent path had a wrong Fiedler value).
- Betweenness was twice its stated scale.
- Spectral centrality gave every agent of a star the same score.
- `expected_improvement` and `estimated_improvement` were not computed from the suggested change; they now are.
- `suggest_for_spectral_gap` found nothing for a hub-and-spoke fleet.
- `optimal_k` could not return `max_k`.
- `FleetGraph::random` used a higher edge probability than asked.
- Panics on `barbell(0)`, very large `k` and zero-size ASCII canvases; stack overflow on long chains.
- A saved graph with an invalid edge loaded.
- An isolated agent had a 1 in the normalized Laplacian.

### Changed (breaking)
- `add_edge` and `FleetDynamics::add_edge` return `Result` instead of panicking.
- `from_github_org` returns `Result`: unknown or repeated names are errors, no longer dropped.
- Values that are not known are NaN.
- `suggest_for_balance` suggests nothing when balance would not improve, and no cut that splits the fleet.
- The unused `ndarray` dependency is gone.
