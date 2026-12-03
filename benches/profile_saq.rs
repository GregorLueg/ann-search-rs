//! Single-threaded IVF-SAQ query loop for a sampling profiler.
//!
//! Builds one index, then queries the held-out rows round-robin for
//! `--seconds` on the calling thread and prints us/query and recall.
//!
//! Run with:
//! cargo run --example profile_saq --release --features binary -- \
//!   --data cell --dim 512 --n-samples 51000 --bits 4 --nprobe 8

#[path = "../examples/commons/mod.rs"]
mod commons;

use ann_search_rs::prelude::*;
use ann_search_rs::*;
use clap::Parser;
use commons::*;
use std::time::Instant;

/// Command line.
#[derive(Parser)]
struct Args {
    /// Synthetic data options
    #[command(flatten)]
    data: Cli,
    /// Held-out query rows
    #[arg(long, default_value_t = 1_000)]
    n_query: usize,
    /// Average bits per dimension
    #[arg(long, default_value_t = 4.0)]
    bits: f32,
    /// Plan segments (false: one segment)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    segmentation: bool,
    /// Cells probed
    #[arg(long, default_value_t = 8)]
    nprobe: usize,
    /// Seconds of querying
    #[arg(long, default_value_t = 10.0)]
    seconds: f64,
    /// Query through the batched wrapper instead of one query at a time
    #[arg(long)]
    batch: bool,
    /// Rayon threads for the query loop
    #[arg(long, default_value_t = 1)]
    threads: usize,
}

fn main() {
    let args = Args::parse();
    let cli = &args.data;
    let (all, _) = generate_data(cli);
    let n = all.nrows() - args.n_query;
    let db = all.subrows(0, n).to_owned();
    let queries = all.subrows(n, args.n_query).to_owned();
    let k = cli.k;

    let exact = build_exhaustive_index(db.as_ref(), &cli.distance, Verbosity::Quiet);
    let (truth, _) =
        query_exhaustive_index(queries.as_ref(), &exact, k, false, Verbosity::Quiet).unwrap();
    drop(exact);

    let index = build_ivf_index_saq(
        db.as_ref(),
        None,
        None,
        Some(SaqParams::new(args.bits, args.segmentation)),
        &cli.distance,
        cli.seed as usize,
        false,
        None::<&str>,
        StoreEncoding::Full,
        Verbosity::Detailed,
    )
    .unwrap();

    let rows: Vec<Vec<f32>> = (0..args.n_query)
        .map(|i| queries.row(i).iter().copied().collect())
        .collect();
    let found: Vec<Vec<usize>> = if args.batch {
        query_ivf_index_saq(
            queries.as_ref(),
            &index,
            k,
            Some(args.nprobe),
            None,
            false,
            Verbosity::Quiet,
        )
        .unwrap()
        .0
    } else {
        rows.iter()
            .map(|q| index.query(q, k, Some(args.nprobe)).unwrap().0)
            .collect()
    };
    let recall = calculate_recall(&truth, &found, k);

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build()
        .unwrap();
    println!(
        "querying for {} s, pid {}",
        args.seconds,
        std::process::id()
    );
    let start = Instant::now();
    let mut done = 0usize;
    let mut checksum = 0usize;
    pool.install(|| {
        while start.elapsed().as_secs_f64() < args.seconds {
            if args.batch {
                let (idx, _) = query_ivf_index_saq(
                    queries.as_ref(),
                    &index,
                    k,
                    Some(args.nprobe),
                    None,
                    false,
                    Verbosity::Quiet,
                )
                .unwrap();
                checksum = checksum.wrapping_add(idx.iter().map(|r| r[0]).sum::<usize>());
                done += idx.len();
            } else {
                let (idx, _) = index
                    .query(&rows[done % rows.len()], k, Some(args.nprobe))
                    .unwrap();
                checksum = checksum.wrapping_add(idx[0]);
                done += 1;
            }
        }
    });
    let us = start.elapsed().as_secs_f64() * 1e6 / done as f64;
    println!("{done} queries, {us:.1} us/query, recall {recall:.4}, checksum {checksum}");
}
