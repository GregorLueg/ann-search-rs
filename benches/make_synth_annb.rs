//! Write a synthetic cell-embedding set in the `bench_mlx_annb` layout
//! (`train.bin`, `test.bin`, `neighbors.bin`), truth from MLX exhaustive.
//!
//! cargo run --example make_synth_annb --release --features mlx,synthetic -- OUT N DIM

use ann_search_rs::synthetic::{generate_cell_embeddings, subsample_with_noise};
use ann_search_rs::prelude::*;
use ann_search_rs::*;
use faer::Mat;
use std::io::Write;

fn write(path: std::path::PathBuf, rows: usize, cols: usize, words: impl Iterator<Item = u32>) {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    f.write_all(&(rows as u32).to_le_bytes()).unwrap();
    f.write_all(&(cols as u32).to_le_bytes()).unwrap();
    for w in words {
        f.write_all(&w.to_le_bytes()).unwrap();
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = std::path::PathBuf::from(&a[1]);
    let (n, dim): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    std::fs::create_dir_all(&out).unwrap();
    let (data, _): (Mat<f32>, _) = generate_cell_embeddings(n, dim, 30, 42);
    let q = subsample_with_noise(&data, 10_000, 43);
    let (d, _, _) = data.as_ref().into_row_major();
    let (qf, nq, _) = q.as_ref().into_row_major();
    let ex = build_exhaustive_index_mlx((&d[..], n, dim), "euclidean", Verbosity::Quiet).unwrap();
    let (nn, _) =
        query_exhaustive_index_mlx((&qf[..], nq, dim), &ex, 10, false, Verbosity::Quiet).unwrap();
    write(out.join("train.bin"), n, dim, d.iter().map(|x| x.to_bits()));
    write(out.join("test.bin"), nq, dim, qf.iter().map(|x| x.to_bits()));
    write(
        out.join("neighbors.bin"),
        nq,
        10,
        nn.iter().flatten().map(|&x| x as u32),
    );
}
