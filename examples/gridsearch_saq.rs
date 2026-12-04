//! SAQ across its three indices: exhaustive, IVF and the quantised HNSW.
//!
//! `bits` is the average bits per dimension the segment plan spends. The
//! exhaustive and IVF indices keep a vector store and are shown with and
//! without a rerank; the HNSW drops the vectors and answers from the codes.

mod commons;

use ann_search_rs::prelude::*;
use ann_search_rs::*;
use clap::Parser;
use commons::*;
use faer::Mat;
use std::collections::HashSet;
use std::time::Instant;
use tempfile::TempDir;
use thousands::*;

/// Average bits per dimension swept by every index.
const BITS: [f32; 3] = [2.0, 4.0, 8.0];

/// Rerank factors; `None` returns the SAQ estimates.
const RERANK: [Option<usize>; 3] = [None, Some(10), Some(20)];

/// Exact ground truth for one result set.
struct Truth<'a> {
    neighbours: &'a [Vec<usize>],
    distances: &'a [Vec<f32>],
    queries: &'a Mat<f32>,
}

/// Score one run and add it to the table.
#[allow(clippy::too_many_arguments)]
fn record(
    results: &mut Vec<BenchmarkResultSize>,
    method: String,
    build_time_ms: f64,
    query_time_ms: f64,
    neighbours: &[Vec<usize>],
    truth: &Truth,
    data: &Mat<f32>,
    cli: &Cli,
    index_size_mb: f64,
) {
    let approx = exact_distances(data, truth.queries, neighbours, &cli.distance);
    results.push(BenchmarkResultSize {
        method,
        build_time_ms,
        query_time_ms,
        total_time_ms: build_time_ms + query_time_ms,
        recall_at_k: calculate_recall(truth.neighbours, neighbours, cli.k),
        mean_dist_rat: calculate_mean_distance_ratio(truth.distances, &approx, cli.k),
        median_dist_rat: calculate_median_distance_ratio(truth.distances, &approx, cli.k),
        index_size_mb,
    });
}

/// Label for a rerank factor, `0` for none.
fn rf_label(rf: Option<usize>) -> String {
    rf.map_or("0".to_string(), |f| f.to_string())
}

/// Seconds since `start`, in milliseconds.
fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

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
    let mb = |b: usize| b as f64 / (1024.0 * 1024.0);
    let seed = cli.seed as usize;

    // Ground truth
    println!("Building exhaustive index...");
    let start = Instant::now();
    let exhaustive_idx = build_exhaustive_index(data.as_ref(), &cli.distance, Verbosity::Quiet);
    let build_time = ms(start);
    let index_size_mb = mb(exhaustive_idx.memory_usage_bytes());

    println!("Querying exhaustive index...");
    let start = Instant::now();
    let (true_nn, true_dist) = query_exhaustive_index(
        query_data.as_ref(),
        &exhaustive_idx,
        cli.k,
        true,
        Verbosity::Quiet,
    )
    .unwrap();
    let query_time = ms(start);
    println!("Self-querying exhaustive index...");
    let start = Instant::now();
    let (true_nn_self, true_dist_self) =
        query_exhaustive_self(&exhaustive_idx, cli.k, true, Verbosity::Quiet).unwrap();
    let self_time = ms(start);
    drop(exhaustive_idx);

    for (label, t) in [("query", query_time), ("self", self_time)] {
        results.push(BenchmarkResultSize {
            method: format!("Exhaustive ({label})"),
            build_time_ms: build_time,
            query_time_ms: t,
            total_time_ms: build_time + t,
            recall_at_k: 1.0,
            mean_dist_rat: 1.0,
            median_dist_rat: 1.0,
            index_size_mb,
        });
    }

    let (true_dist, true_dist_self) = (true_dist.unwrap(), true_dist_self.unwrap());
    let truth = Truth {
        neighbours: &true_nn,
        distances: &true_dist,
        queries: &query_data,
    };
    let truth_self = Truth {
        neighbours: &true_nn_self,
        distances: &true_dist_self,
        queries: &data,
    };

    println!("-----------------------------");

    // Exhaustive SAQ
    for bits in BITS {
        let temp_dir = TempDir::new().unwrap();
        println!("Building exhaustive SAQ index (bits={bits})...");
        let start = Instant::now();
        let idx = build_exhaustive_index_saq(
            data.as_ref(),
            Some(SaqParams::new(bits, true)),
            &cli.distance,
            seed,
            true,
            Some(temp_dir.path()),
            StoreEncoding::Full,
            Verbosity::Quiet,
        )
        .unwrap();
        let build_time = ms(start);
        let size = mb(idx.memory_usage_bytes());

        for rf in RERANK {
            println!(
                "Querying exhaustive SAQ index (bits={bits}, rerank_factor={})...",
                rf_label(rf)
            );
            let start = Instant::now();
            let (nn, _) = query_exhaustive_index_saq(
                query_data.as_ref(),
                &idx,
                cli.k,
                rf,
                false,
                Verbosity::Quiet,
            )
            .unwrap();
            let method = format!("ExhaustiveSAQ-b{bits}-rf{} (query)", rf_label(rf));
            record(
                &mut results,
                method,
                build_time,
                ms(start),
                &nn,
                &truth,
                &data,
                &cli,
                size,
            );
        }

        println!("Self-querying exhaustive SAQ index (bits={bits})...");
        let start = Instant::now();
        let (nn, _) =
            query_exhaustive_index_saq_self(&idx, cli.k, Some(10), false, Verbosity::Quiet)
                .unwrap();
        let method = format!("ExhaustiveSAQ-b{bits} (self)");
        record(
            &mut results,
            method,
            build_time,
            ms(start),
            &nn,
            &truth_self,
            &data,
            &cli,
            size,
        );
    }

    println!("-----------------------------");

    // IVF-SAQ
    let nlist = (cli.n_samples as f32).sqrt() as usize;
    let mut nprobes: Vec<usize> = [
        (nlist as f32).sqrt() as usize,
        (nlist as f32 * 2.0).sqrt() as usize,
        (0.05 * nlist as f32) as usize,
    ]
    .into_iter()
    .filter(|&p| p > 0 && p <= nlist)
    .collect::<HashSet<_>>()
    .into_iter()
    .collect();
    nprobes.sort();

    for bits in BITS {
        let temp_dir = TempDir::new().unwrap();
        println!("Building IVF-SAQ index (nlist={nlist}, bits={bits})...");
        let start = Instant::now();
        let idx = build_ivf_index_saq(
            data.as_ref(),
            Some(nlist),
            None,
            Some(SaqParams::new(bits, true)),
            &cli.distance,
            seed,
            true,
            Some(temp_dir.path()),
            StoreEncoding::Full,
            Verbosity::Quiet,
        )
        .unwrap();
        let build_time = ms(start);
        let size = mb(idx.memory_usage_bytes());

        for &nprobe in &nprobes {
            for rf in RERANK {
                println!(
                    "Querying IVF-SAQ index (nlist={nlist}, bits={bits}, nprobe={nprobe}, rerank_factor={})...",
                    rf_label(rf)
                );
                let start = Instant::now();
                let (nn, _) = query_ivf_index_saq(
                    query_data.as_ref(),
                    &idx,
                    cli.k,
                    Some(nprobe),
                    rf,
                    false,
                    Verbosity::Quiet,
                )
                .unwrap();
                let method = format!(
                    "IVF-SAQ-nl{nlist}-b{bits}-np{nprobe}-rf{} (query)",
                    rf_label(rf)
                );
                record(
                    &mut results,
                    method,
                    build_time,
                    ms(start),
                    &nn,
                    &truth,
                    &data,
                    &cli,
                    size,
                );
            }
        }

        let nprobe_self = (nlist as f32 * 2.0).sqrt() as usize;
        println!("Self-querying IVF-SAQ index (bits={bits}, nprobe={nprobe_self})...");
        let start = Instant::now();
        let (nn, _) = query_ivf_index_saq_self(
            &idx,
            cli.k,
            Some(nprobe_self),
            Some(10),
            false,
            Verbosity::Quiet,
        )
        .unwrap();
        let method = format!("IVF-SAQ-nl{nlist}-b{bits} (self)");
        record(
            &mut results,
            method,
            build_time,
            ms(start),
            &nn,
            &truth_self,
            &data,
            &cli,
            size,
        );
    }

    println!("-----------------------------");

    // HNSW over SAQ codes. The graph is linked on exact distances and the
    // vectors are then dropped, so `bits` moves accuracy and size together
    // without touching the topology.
    let ef_construction = 200;
    let ef_values = [cli.k, cli.k * 2, cli.k * 4, cli.k * 8];
    let ef_self = cli.k * 4;

    for m in [16usize, 32] {
        for bits in BITS {
            println!("Building HNSW-SAQ index (m={m}, ef_c={ef_construction}, bits={bits})...");
            let start = Instant::now();
            let idx = build_hnsw_saq_index(
                data.as_ref(),
                m,
                ef_construction,
                &cli.distance,
                Some(SaqParams::new(bits, true)),
                None,
                None,
                seed,
                Verbosity::Quiet,
            )
            .unwrap();
            let build_time = ms(start);
            let size = mb(idx.memory_usage_bytes());

            for &ef in &ef_values {
                println!("Querying HNSW-SAQ index (m={m}, bits={bits}, ef={ef})...");
                let start = Instant::now();
                let (nn, _) = query_hnsw_saq_index(
                    query_data.as_ref(),
                    &idx,
                    cli.k,
                    ef,
                    false,
                    Verbosity::Quiet,
                )
                .unwrap();
                let method = format!("HnswSAQ-m{m}-b{bits}-ef{ef} (query)");
                record(
                    &mut results,
                    method,
                    build_time,
                    ms(start),
                    &nn,
                    &truth,
                    &data,
                    &cli,
                    size,
                );
            }

            println!("Self-querying HNSW-SAQ index (m={m}, bits={bits})...");
            let start = Instant::now();
            let (nn, _) =
                query_hnsw_saq_self(&idx, cli.k, ef_self, false, Verbosity::Quiet).unwrap();
            let method = format!("HnswSAQ-m{m}-b{bits} (self)");
            record(
                &mut results,
                method,
                build_time,
                ms(start),
                &nn,
                &truth_self,
                &data,
                &cli,
                size,
            );
        }
    }

    print_results_size(
        &format!(
            "{}k samples, {}D - SAQ (exhaustive, IVF and HNSW)",
            cli.n_samples / 1000,
            cli.dim
        ),
        &results,
    );
}
