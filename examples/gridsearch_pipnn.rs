mod commons;

use ann_search_rs::prelude::*;
use ann_search_rs::*;
use clap::Parser;
use commons::*;
use faer::Mat;
use std::time::Instant;
use thousands::*;

fn main() {
    let cli = Cli::parse();

    println!("-----------------------------");
    println!(
        "Generating synthetic data: {} samples, {} dimensions, {} clusters, {} dist.",
        cli.n_samples.separate_with_underscores(),
        cli.dim,
        cli.n_clusters,
        cli.distance
    );
    println!("-----------------------------");

    let (data, _): (Mat<f32>, _) = generate_data(&cli);
    let query_data = subsample_with_noise(&data, DEFAULT_N_QUERY, cli.seed + 1);
    let mut results = Vec::new();

    // Exhaustive baseline
    println!("Building exhaustive index...");
    let start = Instant::now();
    let exhaustive_idx = build_exhaustive_index(data.as_ref(), &cli.distance, Verbosity::Quiet);
    let build_time = start.elapsed().as_secs_f64() * 1000.0;

    let index_size_mb = exhaustive_idx.memory_usage_bytes() as f64 / (1024.0 * 1024.0);

    println!("Querying exhaustive index...");
    let start = Instant::now();
    let (true_neighbors, true_distances) = query_exhaustive_index(
        query_data.as_ref(),
        &exhaustive_idx,
        cli.k,
        true,
        Verbosity::Quiet,
    )
    .unwrap();
    let query_time = start.elapsed().as_secs_f64() * 1000.0;

    results.push(BenchmarkResultSize {
        method: "Exhaustive (query)".to_string(),
        build_time_ms: build_time,
        query_time_ms: query_time,
        total_time_ms: build_time + query_time,
        recall_at_k: 1.0,
        mean_dist_rat: 1.0,
        median_dist_rat: 1.0,
        index_size_mb,
    });

    println!("Self-querying exhaustive index...");
    let start = Instant::now();
    let (true_neighbors_self, true_distances_self) =
        query_exhaustive_self(&exhaustive_idx, cli.k, true, Verbosity::Quiet).unwrap();
    let self_query_time = start.elapsed().as_secs_f64() * 1000.0;

    results.push(BenchmarkResultSize {
        method: "Exhaustive (self)".to_string(),
        build_time_ms: build_time,
        query_time_ms: self_query_time,
        total_time_ms: build_time + self_query_time,
        recall_at_k: 1.0,
        mean_dist_rat: 1.0,
        median_dist_rat: 1.0,
        index_size_mb,
    });

    println!("-----------------------------");

    // (R, leaf_k, fanout per depth)
    let build_params: &[(usize, usize, &[usize])] = &[
        (32, 2, &[4, 2]),
        (32, 3, &[8, 2]),
        (32, 4, &[8, 2]),
        (64, 3, &[8, 2]),
    ];

    let ef_search_values: &[Option<usize>] = &[Some(50), None, Some(150)];

    for &(r, leaf_k, fanout) in build_params {
        let tag = format!(
            "PiPNN-R{}-k{}-f{}",
            r,
            leaf_k,
            fanout
                .iter()
                .map(|f| f.to_string())
                .collect::<Vec<_>>()
                .join("x")
        );
        println!("Building {tag}...");

        let params = PipnnParams {
            r,
            leaf_k,
            fanout: fanout.to_vec(),
            ..PipnnParams::default()
        };

        let start = Instant::now();
        let idx = build_pipnn_index(
            data.as_ref(),
            Some(params),
            &cli.distance,
            cli.seed as usize,
            Verbosity::Quiet,
        )
        .unwrap();
        let build_time = start.elapsed().as_secs_f64() * 1000.0;

        let index_size_mb = idx.memory_usage_bytes() as f64 / (1024.0 * 1024.0);

        for &ef_search in ef_search_values {
            let ef_label = ef_search
                .map(|e| e.to_string())
                .unwrap_or("auto".to_string());
            println!("Querying {tag} (ef_search={ef_label})...");

            let start = Instant::now();
            let (approx_neighbors, approx_distances) = query_pipnn_index(
                query_data.as_ref(),
                &idx,
                cli.k,
                ef_search,
                true,
                Verbosity::Quiet,
            )
            .unwrap();
            let query_time = start.elapsed().as_secs_f64() * 1000.0;

            let recall = calculate_recall(&true_neighbors, &approx_neighbors, cli.k);
            let dist_error = calculate_mean_distance_ratio(
                true_distances.as_ref().unwrap(),
                approx_distances.as_ref().unwrap(),
                cli.k,
            );
            let dist_error_median = calculate_median_distance_ratio(
                true_distances.as_ref().unwrap(),
                approx_distances.as_ref().unwrap(),
                cli.k,
            );

            results.push(BenchmarkResultSize {
                method: format!("{tag}-ef{ef_label} (query)"),
                build_time_ms: build_time,
                query_time_ms: query_time,
                total_time_ms: build_time + query_time,
                recall_at_k: recall,
                mean_dist_rat: dist_error,
                median_dist_rat: dist_error_median,
                index_size_mb,
            });
        }

        println!("Self-querying {tag}...");
        let start = Instant::now();
        let (approx_neighbors_self, approx_distances_self) =
            query_pipnn_self(&idx, cli.k, None, true, Verbosity::Quiet).unwrap();
        let self_query_time = start.elapsed().as_secs_f64() * 1000.0;

        let recall_self = calculate_recall(&true_neighbors_self, &approx_neighbors_self, cli.k);
        let dist_error_self = calculate_mean_distance_ratio(
            true_distances_self.as_ref().unwrap(),
            approx_distances_self.as_ref().unwrap(),
            cli.k,
        );
        let dist_error_self_median = calculate_median_distance_ratio(
            true_distances_self.as_ref().unwrap(),
            approx_distances_self.as_ref().unwrap(),
            cli.k,
        );

        results.push(BenchmarkResultSize {
            method: format!("{tag} (self)"),
            build_time_ms: build_time,
            query_time_ms: self_query_time,
            total_time_ms: build_time + self_query_time,
            recall_at_k: recall_self,
            mean_dist_rat: dist_error_self,
            median_dist_rat: dist_error_self_median,
            index_size_mb,
        });
    }

    print_results_size(
        &format!("{}k samples, {}D", cli.n_samples / 1000, cli.dim),
        &results,
    );
}
