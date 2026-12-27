fn main() {
    use spectral_fleet::{
        bottleneck, clustering, dynamics, embedding, laplacian, reorganization, AgentNode,
        CommEdge, FleetGraph,
    };

    // Build a fleet from a GitHub organization
    let fleet = FleetGraph::from_github_org(
        vec![
            (
                "auth-service".into(),
                vec!["rust".into(), "security".into()],
            ),
            ("api-gateway".into(), vec!["go".into(), "networking".into()]),
            ("data-pipeline".into(), vec!["python".into()]),
            ("ml-service".into(), vec!["python".into(), "cuda".into()]),
        ],
        vec![
            ("api-gateway".into(), "auth-service".into(), 0.9),
            ("data-pipeline".into(), "api-gateway".into(), 0.6),
            ("ml-service".into(), "data-pipeline".into(), 0.8),
        ],
    )
    .expect("every dependency names a listed repository");

    // Analyze the fleet's spectral properties
    let spec = laplacian::spectrum(&fleet);
    println!("Fiedler value (connectivity): {:.4}", spec.fiedler_value);
    println!("Spectral gap (λ₂ − λ₁): {:.4}", spec.spectral_gap);
    println!(
        "Connected components: {}",
        laplacian::count_components_from_spectrum(&spec)
    );

    // Detect bottlenecks
    let bottlenecks = bottleneck::detect_bottlenecks(&fleet, 0.1);
    for bn in &bottlenecks {
        println!(
            "Bottleneck: agent {} (betweenness={:.3})",
            fleet.agents[bn.agent].id, bn.betweenness
        );
    }

    // Suggest reorganization
    let reorg = reorganization::suggest_reorganization(&fleet, 3);
    println!("Add {} edges for optimization", reorg.add_edges.len());
}
