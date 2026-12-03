//! CAGRA beam search diagnostics on an ann-benchmarks dataset: the NN-Descent
//! CAGRA graph and a CPU PiPNN graph, each searched by the MLX kernel, the
//! wgpu kernel and a CPU mirror of the kernel that counts distances and
//! iterations per query. Separates graph quality (distances needed for a
//! recall) from kernel cost (time per distance).
//!
//! Expects `train.bin`, `test.bin` (f32) and `neighbors.bin` (u32) in `--dir`,
//! as for `bench_mlx_annb`.
//!
//! Run with:
//! cargo run --example bench_cagra_diag --release --features gpu,mlx -- \
//!   --dir /path/to/sift --metric euclidean

use ann_search_rs::cpu::pipnn::{PipnnIndex, PipnnParams};
use ann_search_rs::gpu::cagra_gpu_search::*;
use ann_search_rs::mlx::cagra_mlx::*;
use ann_search_rs::prelude::*;
use ann_search_rs::utils::KnnValidation;
use ann_search_rs::*;
use clap::Parser;
use cubecl::wgpu::WgpuDevice;
use cubecl_utils_rs::prelude::*;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use rayon::prelude::*;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Command line
#[derive(Parser)]
struct Args {
    /// Directory holding the three `.bin` files
    #[arg(long)]
    dir: PathBuf,
    /// "euclidean" or "cosine"
    #[arg(long, default_value = "euclidean")]
    metric: String,
    /// Neighbours per query
    #[arg(long, default_value_t = 10)]
    k: usize,
    /// Beam widths to sweep
    #[arg(long, value_delimiter = ',', default_value = "16,32,64,128,256")]
    beams: Vec<usize>,
    /// `half_vectors` for the shipped modes; unset leaves it to the budget
    #[arg(long)]
    half: Option<bool>,
    /// Skip the wgpu kernel
    #[arg(long)]
    no_wgpu: bool,
    /// Skip the NN-Descent graph
    #[arg(long)]
    no_nnd: bool,
    /// Only time the shipped MLX NN-Descent/CAGRA index (router entries)
    #[arg(long)]
    shipped: bool,
    /// Only time the shipped wgpu NN-Descent/CAGRA index
    #[arg(long)]
    shipped_wgpu: bool,
    /// Only time the shipped PiPNN indices: CPU, MLX and wgpu search
    #[arg(long)]
    shipped_pipnn: bool,
}

/// Read a `[rows, cols]`-headed binary file as raw words.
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

/// Recall@k against the first k ground-truth ids.
fn recall(truth: &[u32], cols: usize, found: &[Vec<usize>], k: usize) -> f64 {
    let hits: usize = found
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let t = &truth[i * cols..i * cols + k];
            row.iter()
                .take(k)
                .filter(|&&j| t.contains(&(j as u32)))
                .count()
        })
        .sum();
    hits as f64 / (found.len() * k) as f64
}

/// Best of three timed runs after one untimed warm-up.
fn time_best<R>(mut f: impl FnMut() -> R) -> (f64, R) {
    let mut res = f();
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let t = Instant::now();
        res = f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    (best, res)
}

/// One graph under test, rows in the order of `vectors`.
struct Graph {
    name: &'static str,
    vectors: Vec<f32>,
    graph: Vec<u32>,
    degree: usize,
    medoid: u32,
    /// Stored row to input row
    to_input: Vec<u32>,
}

/// Distance as the kernels compute it on the stored rows.
fn dist(a: &[f32], b: &[f32], cosine: bool) -> f32 {
    if cosine {
        let (mut d, mut na, mut nb) = (0.0, 0.0, 0.0);
        for (x, y) in a.iter().zip(b) {
            d += x * y;
            na += x * x;
            nb += y * y;
        }
        1.0 - d / (na * nb).sqrt()
    } else {
        a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
    }
}

/// CPU mirror of the kernel loop with an unbounded visited set: claim up to
/// `expand` unexpanded beam entries in order, score their unvisited
/// neighbours, insert each one that beats the beam's worst, stop when all
/// are expanded or after `max_iters`.
///
/// ### Returns
///
/// `(result ids, distances scored, iterations, inserts)`
#[allow(clippy::too_many_arguments)]
fn mirror(
    g: &Graph,
    dim: usize,
    q: &[f32],
    entries: &[u32],
    bw: usize,
    expand: usize,
    max_iters: usize,
    cosine: bool,
) -> (Vec<u32>, usize, usize, usize) {
    let n = g.vectors.len() / dim;
    let row = |i: u32| &g.vectors[i as usize * dim..(i as usize + 1) * dim];
    let mut seen = HashSet::new();
    let mut beam: Vec<(f32, u32, bool)> = Vec::with_capacity(bw + 1);
    let (mut ndist, mut inserts) = (0, 0);
    let insert = |beam: &mut Vec<(f32, u32, bool)>, d: f32, id: u32| -> bool {
        if beam.len() >= bw && d >= beam[bw - 1].0 {
            return false;
        }
        let pos = beam.partition_point(|e| e.0 <= d);
        beam.insert(pos, (d, id, false));
        beam.truncate(bw);
        true
    };
    for &e in entries {
        if (e as usize) < n && seen.insert(e) {
            ndist += 1;
            insert(&mut beam, dist(q, row(e), cosine), e);
        }
    }
    let mut iters = 0;
    for _ in 0..max_iters {
        let mut parents = Vec::with_capacity(expand);
        for e in beam.iter_mut() {
            if parents.len() == expand {
                break;
            }
            if !e.2 {
                e.2 = true;
                parents.push(e.1);
            }
        }
        if parents.is_empty() {
            break;
        }
        iters += 1;
        let mut cand = Vec::new();
        for p in parents {
            for &nb in &g.graph[p as usize * g.degree..(p as usize + 1) * g.degree] {
                if (nb as usize) < n && seen.insert(nb) {
                    cand.push(nb);
                }
            }
        }
        for nb in cand {
            ndist += 1;
            if insert(&mut beam, dist(q, row(nb), cosine), nb) {
                inserts += 1;
            }
        }
    }
    (beam.iter().map(|e| e.1).collect(), ndist, iters, inserts)
}

/// Medoid plus `n_entry - 1` random ids per query, as the MLX fallback picks.
fn random_entries(medoid: u32, n: usize, nq: usize, n_entry: usize) -> Vec<u32> {
    let mut rng = SmallRng::seed_from_u64(42);
    (0..nq)
        .flat_map(|_| {
            let mut v = vec![medoid];
            v.extend((1..n_entry).map(|_| rng.random_range(0..n as u32)));
            v
        })
        .collect()
}

fn main() {
    let a = Args::parse();
    let (train, n, dim) = read_bin(&a.dir.join("train.bin"));
    let (test, nq, _) = read_bin(&a.dir.join("test.bin"));
    let (truth, _, cols) = read_bin(&a.dir.join("neighbors.bin"));
    let train: Vec<f32> = train.into_iter().map(f32::from_bits).collect();
    let test: Vec<f32> = test.into_iter().map(f32::from_bits).collect();
    let k = a.k;
    let cosine = a.metric == "cosine";
    let metric = if cosine {
        Dist::Cosine
    } else {
        Dist::SquaredEuclidean
    };
    println!("{n} x {dim} train, {nq} queries, k {k}, {}", a.metric);
    if a.shipped {
        let t = Instant::now();
        let idx = build_nndescent_index_mlx(
            (&train[..], n, dim), &a.metric, None, None, None, None, None, None, None, 42,
            Verbosity::Quiet,
        )
        .unwrap();
        println!("MLX NN-Descent/CAGRA build {:.1} s", t.elapsed().as_secs_f64());
        for &bw in &a.beams {
            let p = CagraMlxSearchParams::new(Some(bw), Some(3 * bw), None, None, a.half);
            let (secs, (ids, _)) = time_best(|| {
                query_nndescent_index_mlx((&test[..], nq, dim), &idx, k, Some(p.clone()), false, Verbosity::Quiet)
                    .unwrap()
            });
            println!("shipped mlx beam {bw:>4} qps {:>9.0} recall {:.4}", nq as f64 / secs, recall(&truth, cols, &ids, k));
        }
        return;
    }
    let dev = WgpuDevice::default();
    let device: cubecl::Device = dev.clone().into();
    if a.shipped_wgpu {
        let t = Instant::now();
        let mut idx = build_nndescent_index_gpu::<f32>(
            (&train[..], n, dim), &a.metric, None, None, None, None, None, None, None, 42,
            Verbosity::Quiet, true, device.clone(),
        )
        .unwrap();
        println!("wgpu NN-Descent/CAGRA build {:.1} s", t.elapsed().as_secs_f64());
        for &bw in &a.beams {
            let p = || CagraGpuSearchParams::new(Some(bw), Some(3 * bw), None, None, a.half);
            let (secs, (ids, _)) = time_best(|| {
                query_nndescent_index_gpu((&test[..], nq, dim), &mut idx, k, Some(p()), false, Verbosity::Quiet)
                    .unwrap()
            });
            println!("shipped wgpu beam {bw:>4} qps {:>9.0} recall {:.4}", nq as f64 / secs, recall(&truth, cols, &ids, k));
        }
        return;
    }
    if a.shipped_pipnn {
        let t = Instant::now();
        let cpu = build_pipnn_index::<f32>((&train[..], n, dim), None, &a.metric, 42, Verbosity::Quiet).unwrap();
        println!("PiPNN CPU build {:.1} s", t.elapsed().as_secs_f64());
        let t = Instant::now();
        let mlx = build_pipnn_index_mlx((&train[..], n, dim), None, &a.metric, 42, Verbosity::Quiet).unwrap();
        println!("PiPNN-MLX build {:.1} s", t.elapsed().as_secs_f64());
        let t = Instant::now();
        let gpu = build_pipnn_index_gpu::<f32>((&train[..], n, dim), None, &a.metric, 42, Verbosity::Quiet, device.clone()).unwrap();
        println!("PiPNN-GPU build {:.1} s", t.elapsed().as_secs_f64());
        for &bw in &a.beams {
            let (secs, (ids, _)) = time_best(|| {
                query_pipnn_index((&test[..], nq, dim), &cpu, k, Some(bw), false, Verbosity::Quiet).unwrap()
            });
            println!("pipnn cpu  beam {bw:>4} qps {:>9.0} recall {:.4}", nq as f64 / secs, recall(&truth, cols, &ids, k));
            let p = CagraMlxSearchParams::new(Some(bw), Some(3 * bw), None, None, a.half);
            let (secs, (ids, _)) = time_best(|| {
                query_pipnn_index_mlx((&test[..], nq, dim), &mlx, k, Some(p.clone()), false, Verbosity::Quiet).unwrap()
            });
            println!("pipnn mlx  beam {bw:>4} qps {:>9.0} recall {:.4}", nq as f64 / secs, recall(&truth, cols, &ids, k));
            let p = || CagraGpuSearchParams::new(Some(bw), Some(3 * bw), None, None, a.half);
            let (secs, (ids, _)) = time_best(|| {
                query_pipnn_index_gpu((&test[..], nq, dim), &gpu, k, Some(p()), false, Verbosity::Quiet).unwrap()
            });
            println!("pipnn wgpu beam {bw:>4} qps {:>9.0} recall {:.4}", nq as f64 / secs, recall(&truth, cols, &ids, k));
        }
        return;
    }
    let client = device.client();

    let mut graphs = Vec::new();
    if !a.no_nnd {
        let t = Instant::now();
        let nnd = build_nndescent_index_gpu::<f32>(
            (&train[..], n, dim),
            &a.metric,
            Some(30),
            None,
            None,
            None,
            None,
            None,
            None,
            42,
            Verbosity::Quiet,
            false,
            dev.clone().into(),
        )
        .unwrap();
        println!(
            "NN-Descent + CAGRA (wgpu, k 30) build: {:.1} s",
            t.elapsed().as_secs_f64()
        );
        graphs.push(Graph {
            name: "cagra",
            vectors: train.clone(),
            graph: nnd.nav_graph().to_vec(),
            degree: nnd.k,
            medoid: nnd.medoid,
            to_input: (0..n as u32).collect(),
        });
    }
    let t = Instant::now();
    let pip = PipnnIndex::build(
        (&train[..], n, dim),
        metric,
        &PipnnParams::default(),
        42,
        Verbosity::Quiet,
    )
    .unwrap();
    println!("PiPNN R32 (CPU) build: {:.1} s", t.elapsed().as_secs_f64());
    let pip_ids = KnnValidation::original_ids(&pip).to_vec();
    graphs.push(Graph {
        name: "pipnn",
        vectors: pip.vectors_flat.clone(),
        graph: pip.graph.clone(),
        degree: pip.r,
        medoid: pip.entry,
        to_input: pip_ids,
    });
    drop(pip);

    let (expand, n_entry) = (3, 8);
    println!(
        "{:<6} {:<5} {:>5} {:>9} {:>8} {:>9} {:>8} {:>8} {:>8} {:>8} {:>9}",
        "graph",
        "kern",
        "beam",
        "qps",
        "recall",
        "dist/q",
        "iters",
        "ins/q",
        "deg",
        "mrecall",
        "ns/dist"
    );
    for g in &graphs {
        let mean_deg = g.graph.iter().filter(|&&x| (x as usize) < n).count() as f64 / n as f64;
        let entries = random_entries(g.medoid, n, nq, n_entry);
        let mlx =
            CagraSearchMlx::new(&g.vectors, n, dim, metric, g.graph.clone(), g.degree, g.medoid)
                .unwrap();
        let dim_padded = dim.next_multiple_of(LINE_SIZE);
        let mut vpad = vec![0.0f32; n * dim_padded];
        for i in 0..n {
            let src = &g.vectors[i * dim..(i + 1) * dim];
            let dst = &mut vpad[i * dim_padded..i * dim_padded + dim];
            dst.copy_from_slice(src);
            if cosine {
                let nr = src.iter().map(|x| x * x).sum::<f32>().sqrt();
                dst.iter_mut().for_each(|x| *x /= nr);
            }
        }
        let v_gpu = GpuTensor::<f32>::from_slice(&vpad, vec![n, dim_padded], &client).unwrap();
        drop(vpad);
        let g_gpu =
            GpuTensor::<u32>::from_slice(&g.graph, vec![n, g.degree], &client).unwrap();

        for &bw in &a.beams {
            let iters = 3 * bw;
            // CPU mirror: graph-side counts
            let stats: Vec<(Vec<u32>, usize, usize, usize)> = (0..nq)
                .into_par_iter()
                .map(|i| {
                    mirror(
                        g,
                        dim,
                        &test[i * dim..(i + 1) * dim],
                        &entries[i * n_entry..(i + 1) * n_entry],
                        bw,
                        expand,
                        iters,
                        cosine,
                    )
                })
                .collect();
            let m_found: Vec<Vec<usize>> = stats
                .iter()
                .map(|s| s.0.iter().map(|&j| g.to_input[j as usize] as usize).collect())
                .collect();
            let m_rec = recall(&truth, cols, &m_found, k);
            let d_q = stats.iter().map(|s| s.1).sum::<usize>() as f64 / nq as f64;
            let it_q = stats.iter().map(|s| s.2).sum::<usize>() as f64 / nq as f64;
            let in_q = stats.iter().map(|s| s.3).sum::<usize>() as f64 / nq as f64;

            let params = || CagraMlxSearchParams::new(Some(bw), Some(iters), Some(n_entry), Some(expand), None);
            let (secs, (ids, _)) = time_best(|| {
                mlx.search(&test, nq, k, Some(params()), Some(&entries), 42)
                    .unwrap()
            });
            let found: Vec<Vec<usize>> = ids
                .iter()
                .map(|r| r.iter().map(|&j| g.to_input[j] as usize).collect())
                .collect();
            let row = |kern: &str, secs: f64, found: &[Vec<usize>]| {
                println!(
                    "{:<6} {:<5} {:>5} {:>9.0} {:>8.4} {:>9.0} {:>8.1} {:>8.1} {:>8.1} {:>8.4} {:>9.1}",
                    g.name,
                    kern,
                    bw,
                    nq as f64 / secs,
                    recall(&truth, cols, found, k),
                    d_q,
                    it_q,
                    in_q,
                    mean_deg,
                    m_rec,
                    secs * 1e9 / (d_q * nq as f64)
                );
            };
            row("mlx", secs, &found);

            if !a.no_wgpu {
                let gp = CagraGpuSearchParams::new(Some(bw), Some(iters), Some(n_entry), Some(expand), None);
                let (secs, (ids, _)) = time_best(|| {
                    cagra_search_batch_gpu(
                        &test,
                        nq,
                        dim,
                        &v_gpu,
                        None,
                        &g_gpu,
                        n,
                        g.degree,
                        k,
                        cosine,
                        42,
                        &gp,
                        Some(&entries),
                        None,
                        &client,
                    )
                    .unwrap()
                });
                let found: Vec<Vec<usize>> = ids
                    .iter()
                    .map(|r| r.iter().map(|&j| g.to_input[j] as usize).collect())
                    .collect();
                row("wgpu", secs, &found);
            }
        }
    }
}
