//! ZoomSQ8 (cell-residual 8-bit codes, one step per cell) against the
//! global-grid 8-bit codecs it is meant to replace: IVF-ZoomSQ8 next to
//! IVF-SQ8 over the same `nprobe` grid, HNSW-ZoomSQ8 (float and `i16` query)
//! next to HNSW-SQ8U over the same `ef_search` grid. `DistRat` is computed
//! from exact distances to whatever each index returned.

mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;
use faer::Mat;
use std::time::Instant;
use thousands::*;

/// Score a neighbour list against ground truth.
#[allow(clippy::too_many_arguments)]
fn row(
    method: String,
    build_ms: f64,
    query_ms: f64,
    found: &[Vec<usize>],
    truth: &[Vec<usize>],
    truth_dist: &[Vec<f32>],
    exact: Vec<Vec<f32>>,
    k: usize,
    size_mb: f64,
) -> BenchmarkResultSize {
    BenchmarkResultSize {
        method,
        build_time_ms: build_ms,
        query_time_ms: query_ms,
        total_time_ms: build_ms + query_ms,
        recall_at_k: calculate_recall(truth, found, k),
        mean_dist_rat: calculate_mean_distance_ratio(truth_dist, &exact, k),
        median_dist_rat: calculate_median_distance_ratio(truth_dist, &exact, k),
        index_size_mb: size_mb,
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn mb(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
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
    let k = cli.k;
    let seed = cli.seed as usize;
    let mut results = Vec::new();

    println!("Building exhaustive index...");
    let exhaustive = build_exhaustive_index(data.as_ref(), &cli.distance, Verbosity::Quiet);
    let (truth, truth_dist) =
        query_exhaustive_index(query_data.as_ref(), &exhaustive, k, true, Verbosity::Quiet)
            .unwrap();
    let (truth_self, truth_dist_self) =
        query_exhaustive_self(&exhaustive, k, true, Verbosity::Quiet).unwrap();
    let (truth_dist, truth_dist_self) = (truth_dist.unwrap(), truth_dist_self.unwrap());
    let ex_q = |found: &[Vec<usize>]| exact_distances(&data, &query_data, found, &cli.distance);
    let ex_s = |found: &[Vec<usize>]| exact_distances(&data, &data, found, &cli.distance);

    // IVF: global grid vs cell grid at the same cells and probes
    let nlist = (cli.n_samples as f64).sqrt() as usize;
    let nprobes = [5, 10, 20, (nlist as f64).sqrt() as usize * 2];

    println!("Building IVF-SQ8 index (nlist={nlist})...");
    let t = Instant::now();
    let sq8 = build_ivf_sq8_index(
        data.as_ref(),
        Some(nlist),
        None,
        &cli.distance,
        seed,
        None,
        Verbosity::Quiet,
    )
    .unwrap();
    let (b_sq8, s_sq8) = (ms(t), mb(sq8.memory_usage_bytes()));

    println!("Building IVF-ZoomSQ8 index (nlist={nlist})...");
    let t = Instant::now();
    let zoom = build_ivf_zoom_sq8_index(
        data.as_ref(),
        Some(nlist),
        None,
        &cli.distance,
        seed,
        None,
        Verbosity::Quiet,
    )
    .unwrap();
    let (b_zoom, s_zoom) = (ms(t), mb(zoom.memory_usage_bytes()));
    println!(
        "  escapes: {}",
        zoom.n_escapes().separate_with_underscores()
    );

    for nprobe in nprobes {
        let t = Instant::now();
        let (found, _) = query_ivf_sq8_index(
            query_data.as_ref(),
            &sq8,
            k,
            Some(nprobe),
            false,
            Verbosity::Quiet,
        )
        .unwrap();
        let q = ms(t);
        results.push(row(
            format!("IVF-SQ8-nl{nlist}-np{nprobe} (query)"),
            b_sq8,
            q,
            &found,
            &truth,
            &truth_dist,
            ex_q(&found),
            k,
            s_sq8,
        ));

        let t = Instant::now();
        let (found, _) = query_ivf_zoom_sq8_index(
            query_data.as_ref(),
            &zoom,
            k,
            Some(nprobe),
            false,
            Verbosity::Quiet,
        )
        .unwrap();
        let q = ms(t);
        results.push(row(
            format!("IVF-ZoomSQ8-nl{nlist}-np{nprobe} (query)"),
            b_zoom,
            q,
            &found,
            &truth,
            &truth_dist,
            ex_q(&found),
            k,
            s_zoom,
        ));
    }
    let t = Instant::now();
    let (found, _) = query_ivf_sq8_self(&sq8, k, None, false, Verbosity::Quiet).unwrap();
    let q = ms(t);
    results.push(row(
        format!("IVF-SQ8-nl{nlist} (self)"),
        b_sq8,
        q,
        &found,
        &truth_self,
        &truth_dist_self,
        ex_s(&found),
        k,
        s_sq8,
    ));
    let t = Instant::now();
    let (found, _) = query_ivf_zoom_sq8_self(&zoom, k, None, false, Verbosity::Quiet).unwrap();
    let q = ms(t);
    results.push(row(
        format!("IVF-ZoomSQ8-nl{nlist} (self)"),
        b_zoom,
        q,
        &found,
        &truth_self,
        &truth_dist_self,
        ex_s(&found),
        k,
        s_zoom,
    ));

    println!("-----------------------------");

    // HNSW: same graph settings, three codecs
    let (m, ef_construction) = (16, 200);
    let ef_search_values = [50, 100, 200];

    println!("Building HNSW-SQ8U index (M={m}, ef_construction={ef_construction})...");
    let t = Instant::now();
    let sq8u = build_hnsw_sq8u_index(
        data.as_ref(),
        m,
        ef_construction,
        &cli.distance,
        seed,
        None,
        Verbosity::Quiet,
    )
    .unwrap();
    let (b, s) = (ms(t), mb(sq8u.memory_usage_bytes()));
    for ef in ef_search_values {
        let t = Instant::now();
        let (found, _) =
            query_hnsw_sq8u_index(query_data.as_ref(), &sq8u, k, ef, false, Verbosity::Quiet)
                .unwrap();
        let q = ms(t);
        results.push(row(
            format!("HNSW-SQ8U-M{m}-s{ef} (query)"),
            b,
            q,
            &found,
            &truth,
            &truth_dist,
            ex_q(&found),
            k,
            s,
        ));
    }
    let t = Instant::now();
    let (found, _) = query_hnsw_sq8u_self(&sq8u, k, 100, false, Verbosity::Quiet).unwrap();
    let q = ms(t);
    results.push(row(
        format!("HNSW-SQ8U-M{m} (self)"),
        b,
        q,
        &found,
        &truth_self,
        &truth_dist_self,
        ex_s(&found),
        k,
        s,
    ));
    drop(sq8u);

    for int_query in [false, true] {
        let tag = if int_query { "i16" } else { "f32" };
        println!("Building HNSW-ZoomSQ8 index (M={m}, ef_construction={ef_construction}, {tag} query)...");
        let t = Instant::now();
        let idx = build_hnsw_zoom_sq_index(
            data.as_ref(),
            m,
            ef_construction,
            &cli.distance,
            None,
            None,
            int_query,
            seed,
            Verbosity::Quiet,
        )
        .unwrap();
        let (b, s) = (ms(t), mb(idx.memory_usage_bytes()));
        for ef in ef_search_values {
            let t = Instant::now();
            let (found, _) =
                query_hnsw_zoom_sq_index(query_data.as_ref(), &idx, k, ef, false, Verbosity::Quiet)
                    .unwrap();
            let q = ms(t);
            results.push(row(
                format!("HNSW-ZoomSQ8-{tag}-M{m}-s{ef} (query)"),
                b,
                q,
                &found,
                &truth,
                &truth_dist,
                ex_q(&found),
                k,
                s,
            ));
        }
        let t = Instant::now();
        let (found, _) = query_hnsw_zoom_sq_self(&idx, k, 100, false, Verbosity::Quiet).unwrap();
        let q = ms(t);
        results.push(row(
            format!("HNSW-ZoomSQ8-{tag}-M{m} (self)"),
            b,
            q,
            &found,
            &truth_self,
            &truth_dist_self,
            ex_s(&found),
            k,
            s,
        ));
    }

    print_results_size(
        &format!("{}k samples, {}D", cli.n_samples / 1000, cli.dim),
        &results,
    );
}
