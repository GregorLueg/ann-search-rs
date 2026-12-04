//! IVF-ZoomSQ8 self-kNN and batched query timing on a raw f32 matrix.
//!
//! Reads a row-major little-endian f32 file (default: the Tahoe 32-PC
//! embedding), takes the first `--n` rows, builds the index, then times the
//! self-kNN graph and a batched query of `--n-query` held-out rows. Recall is
//! against exact search on a sample of rows.
//!
//! Run with:
//! cargo run --example profile_zoom_sq --release --features quantised -- \
//!   --n 500000 --nprobe 8 --threads 10

use ann_search_rs::prelude::*;
use ann_search_rs::*;
use clap::Parser;
use std::time::Instant;

/// Command line.
#[derive(Parser)]
struct Args {
    /// Raw row-major f32 file
    #[arg(
        long,
        default_value = "~/.cache/ann-search-rs/single-cell/tahoe_pca.f32"
    )]
    file: String,
    /// Columns of the file
    #[arg(long, default_value_t = 32)]
    dim: usize,
    /// Indexed rows, taken from the top of the file
    #[arg(long, default_value_t = 500_000)]
    n: usize,
    /// Held-out query rows, taken after the indexed rows
    #[arg(long, default_value_t = 10_000)]
    n_query: usize,
    /// Rows sampled for recall
    #[arg(long, default_value_t = 2_000)]
    n_truth: usize,
    /// Neighbours
    #[arg(long, default_value_t = 15)]
    k: usize,
    /// Comma-separated cells probed
    #[arg(long, default_value = "4,8,16")]
    nprobe: String,
    /// Rayon threads
    #[arg(long, default_value_t = 10)]
    threads: usize,
    /// Skip the self-kNN pass
    #[arg(long)]
    no_self: bool,
    /// Skip the held-out query pass
    #[arg(long)]
    no_query: bool,
}

/// Mean fraction of the true `k` neighbours found, over the rows in `rows`.
fn recall(truth: &[Vec<usize>], found: &[Vec<usize>], rows: &[usize], k: usize) -> f64 {
    let hits: usize = rows
        .iter()
        .zip(truth)
        .map(|(&r, t)| found[r].iter().take(k).filter(|f| t.contains(f)).count())
        .sum();
    hits as f64 / (rows.len() * k) as f64
}

fn main() {
    let args = Args::parse();
    let path = args
        .file
        .replace('~', &std::env::var("HOME").unwrap_or_default());
    let bytes = std::fs::read(&path).expect("read data file");
    let all: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    drop(bytes);
    let dim = args.dim;
    let n = args.n;
    let nq = args.n_query;
    assert!(
        (n + nq) * dim <= all.len(),
        "file too short for n + n_query"
    );
    let db = &all[..n * dim];
    let queries = &all[n * dim..(n + nq) * dim];
    let k = args.k;

    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()
        .unwrap();

    let step = (n / args.n_truth).max(1);
    let truth_rows: Vec<usize> = (0..n).step_by(step).take(args.n_truth).collect();
    let exact = build_exhaustive_index((db, n, dim), "euclidean", Verbosity::Quiet);
    let sample: Vec<f32> = truth_rows
        .iter()
        .flat_map(|&r| db[r * dim..(r + 1) * dim].iter().copied())
        .collect();
    let (self_truth, _) = query_exhaustive_index(
        (&sample[..], truth_rows.len(), dim),
        &exact,
        k,
        false,
        Verbosity::Quiet,
    )
    .unwrap();
    let q_rows: Vec<usize> = (0..nq.min(args.n_truth)).collect();
    let (q_truth, _) = query_exhaustive_index(
        (&queries[..q_rows.len() * dim], q_rows.len(), dim),
        &exact,
        k,
        false,
        Verbosity::Quiet,
    )
    .unwrap();
    drop(exact);

    let t = Instant::now();
    let index = build_ivf_zoom_sq8_index(
        (db, n, dim),
        None,
        None,
        "euclidean",
        42,
        None,
        Verbosity::Quiet,
    )
    .unwrap();
    println!(
        "n {n}, dim {dim}, threads {}, build {:.2?}, escapes {}",
        args.threads,
        t.elapsed(),
        index.n_escapes()
    );

    for np in args
        .nprobe
        .split(',')
        .map(|s| s.trim().parse::<usize>().unwrap())
    {
        if !args.no_self {
            let t = Instant::now();
            let (found, _) =
                query_ivf_zoom_sq8_self(&index, k, Some(np), false, Verbosity::Quiet).unwrap();
            let secs = t.elapsed().as_secs_f64();
            println!(
                "self   nprobe {np:>3}: {secs:>7.2} s, recall {:.4}",
                recall(&self_truth, &found, &truth_rows, k)
            );
        }
        if !args.no_query {
            let t = Instant::now();
            let (found, _) = query_ivf_zoom_sq8_index(
                (queries, nq, dim),
                &index,
                k,
                Some(np),
                false,
                Verbosity::Quiet,
            )
            .unwrap();
            let secs = t.elapsed().as_secs_f64();
            println!(
                "query  nprobe {np:>3}: {:>7.0} QPS, recall {:.4}",
                nq as f64 / secs,
                recall(&q_truth, &found, &q_rows, k)
            );
        }
    }
}
