//! NN-Descent single-threaded query sweep over `epsilon` on an ann-benchmarks
//! set: recall and QPS per value. Expects `train.bin`, `test.bin` (f32) and
//! `neighbors.bin` (u32) in `--dir`, each a `[rows: u32, cols: u32]` header
//! followed by row-major data.
//!
//! cargo run --example profile_nnd_query --release -- --dir /path/to/fashion

use ann_search_rs::*;
use clap::Parser;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    dir: PathBuf,
    #[arg(long, default_value_t = 10)]
    k: usize,
    #[arg(long, default_value_t = 30)]
    graph_k: usize,
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "0.0,0.05,0.1,0.15,0.2,0.3"
    )]
    eps: Vec<f32>,
    #[arg(long)]
    n_queries: Option<usize>,
    #[arg(long, default_value_t = 2)]
    reps: usize,
}

fn read_bin(path: &Path) -> (Vec<u32>, usize, usize) {
    let bytes = std::fs::read(path).expect("readable dataset file");
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let (rows, cols) = (words[0] as usize, words[1] as usize);
    (words[2..].to_vec(), rows, cols)
}

fn main() {
    let args = Args::parse();
    let (train, n, dim) = read_bin(&args.dir.join("train.bin"));
    let (test, nq, _) = read_bin(&args.dir.join("test.bin"));
    let (truth, _, tcols) = read_bin(&args.dir.join("neighbors.bin"));
    let train: Vec<f32> = train.into_iter().map(f32::from_bits).collect();
    let test: Vec<f32> = test.into_iter().map(f32::from_bits).collect();
    let nq = args.n_queries.unwrap_or(nq).min(nq);
    println!("n = {n}, dim = {dim}, queries = {nq}, k = {}", args.k);

    let t = Instant::now();
    let index = build_nndescent_index(
        (&train[..], n, dim),
        "euclidean",
        0.001f32,
        1.0f32,
        Some(args.graph_k),
        None,
        None,
        None,
        42,
        Verbosity::Quiet,
    )
    .unwrap();
    println!("build {:.2?}", t.elapsed());

    println!("{:>6} {:>7} {:>9}", "eps", "recall", "QPS");
    for rep in 0..args.reps {
        for &eps in &args.eps {
            let mut hits = 0usize;
            let t = Instant::now();
            for i in 0..nq {
                let q = &test[i * dim..(i + 1) * dim];
                let (ids, _) = index.query(q, args.k, Some(eps)).unwrap();
                let tr = &truth[i * tcols..i * tcols + args.k];
                hits += ids.iter().filter(|&&j| tr.contains(&(j as u32))).count();
            }
            let secs = t.elapsed().as_secs_f64();
            println!(
                "{:>6} {:>7.4} {:>9.0}  r{rep}",
                eps,
                hits as f64 / (nq * args.k) as f64,
                nq as f64 / secs
            );
        }
    }
}
