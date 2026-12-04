//! NN-Descent single-threaded query sweep over `epsilon` on an ann-benchmarks
//! set: recall and QPS per value and per training row order (`original`,
//! `random`, or `bfs` over a first build's kNN graph). Expects `train.bin`, `test.bin` (f32) and
//! `neighbors.bin` (u32) in `--dir`, each a `[rows: u32, cols: u32]` header
//! followed by row-major data.
//!
//! cargo run --example profile_nnd_query --release -- --dir /path/to/fashion

use ann_search_rs::cpu::nndescent::NNDescent;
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
    #[arg(long, value_delimiter = ',', default_value = "original")]
    orders: Vec<String>,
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

/// Breadth-first order over a flat kNN graph of row stride `k`, restarting at
/// the lowest unvisited id for each component.
fn bfs_order(graph: &[(u32, f32)], n: usize, k: usize) -> Vec<u32> {
    let mut seen = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for s in 0..n {
        if seen[s] {
            continue;
        }
        seen[s] = true;
        let mut head = order.len();
        order.push(s as u32);
        while head < order.len() {
            let u = order[head] as usize;
            head += 1;
            for &(v, _) in &graph[u * k..(u + 1) * k] {
                let v = v as usize;
                if v < n && !seen[v] {
                    seen[v] = true;
                    order.push(v as u32);
                }
            }
        }
    }
    order
}

/// Fisher-Yates shuffle of `0..n` driven by splitmix64.
fn random_order(n: usize, seed: u64) -> Vec<u32> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut order: Vec<u32> = (0..n as u32).collect();
    for i in (1..n).rev() {
        order.swap(i, (next() % (i as u64 + 1)) as usize);
    }
    order
}

fn build(train: &[f32], n: usize, dim: usize, graph_k: usize) -> NNDescent<f32> {
    build_nndescent_index(
        (train, n, dim),
        "euclidean",
        0.001f32,
        1.0f32,
        Some(graph_k),
        None,
        None,
        None,
        42,
        Verbosity::Quiet,
    )
    .unwrap()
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

    // (name, index, new id -> original id)
    let mut indices: Vec<(String, NNDescent<f32>, Vec<u32>)> = Vec::new();
    let mut first: Option<NNDescent<f32>> = None;
    for name in &args.orders {
        let order: Vec<u32> = match name.as_str() {
            "original" => (0..n as u32).collect(),
            "random" => random_order(n, 7),
            "bfs" => {
                let base = first.get_or_insert_with(|| build(&train, n, dim, args.graph_k));
                bfs_order(base.graph(), n, base.k)
            }
            other => panic!("unknown order {other}"),
        };
        let permuted: Vec<f32> = order
            .iter()
            .flat_map(|&o| {
                train[o as usize * dim..(o as usize + 1) * dim]
                    .iter()
                    .copied()
            })
            .collect();
        let t = Instant::now();
        let index = build(&permuted, n, dim, args.graph_k);
        println!("build {name} {:.2?}", t.elapsed());
        indices.push((name.clone(), index, order));
    }
    drop(first);

    println!("{:>9} {:>6} {:>7} {:>9}", "order", "eps", "recall", "QPS");
    for rep in 0..args.reps {
        for (name, index, order) in &indices {
            for &eps in &args.eps {
                let mut hits = 0usize;
                let t = Instant::now();
                for i in 0..nq {
                    let q = &test[i * dim..(i + 1) * dim];
                    let (ids, _) = index.query(q, args.k, Some(eps)).unwrap();
                    let tr = &truth[i * tcols..i * tcols + args.k];
                    hits += ids.iter().filter(|&&j| tr.contains(&order[j])).count();
                }
                let secs = t.elapsed().as_secs_f64();
                println!(
                    "{:>9} {:>6} {:>7.4} {:>9.0}  r{rep}",
                    name,
                    eps,
                    hits as f64 / (nq * args.k) as f64,
                    nq as f64 / secs
                );
            }
        }
    }
}
