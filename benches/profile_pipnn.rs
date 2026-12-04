//! Time the PiPNN build stage by stage on an ann-benchmarks dataset
//! (`train.bin` in `--dir`, as for `bench_mlx_annb`).
//!
//! ```bash
//! cargo run --release --example profile_pipnn -- --dir /path/to/sift --metric euclidean
//! ```

use ann_search_rs::cpu::pipnn::{PipnnIndex, PipnnParams};
use ann_search_rs::prelude::*;
use clap::Parser;
use std::path::PathBuf;
use std::time::Instant;

/// Command line
#[derive(Parser)]
struct Args {
    /// Directory holding `train.bin`
    #[arg(long)]
    dir: PathBuf,
    /// "euclidean" or "cosine"
    #[arg(long, default_value = "euclidean")]
    metric: String,
}

fn main() {
    let a = Args::parse();
    let bytes = std::fs::read(a.dir.join("train.bin")).expect("readable train.bin");
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let (n, dim) = (words[0] as usize, words[1] as usize);
    let train: Vec<f32> = words[2..].iter().map(|&w| f32::from_bits(w)).collect();
    let metric = if a.metric == "cosine" {
        Dist::Cosine
    } else {
        Dist::SquaredEuclidean
    };
    println!("{n} x {dim}, {}", a.metric);
    let t = Instant::now();
    let idx = PipnnIndex::build(
        (&train[..], n, dim),
        metric,
        &PipnnParams::default(),
        42,
        Verbosity::Detailed,
    )
    .unwrap();
    println!("total {:.2?}, r {}", t.elapsed(), idx.r);
}
