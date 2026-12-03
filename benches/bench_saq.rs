//! IVF-SAQ against IVF-RaBitQ at matched bits per dimension.
//!
//! Per arm: bytes per vector (index only, store excluded), build time, then per
//! `nprobe` Recall@k and QPS on the estimate alone and with a rerank of the
//! best `rerank * k` from the vector store. Both indices share `nlist`. The last
//! `--n-query` rows are held out as queries.
//!
//! Run with:
//! cargo run --example bench_saq --release --features binary -- \
//!   --data cell --dim 512 --n-samples 101000

#[path = "../examples/commons/mod.rs"]
mod commons;

use ann_search_rs::prelude::*;
use ann_search_rs::*;
use clap::Parser;
use commons::*;
use std::time::Instant;
use tempfile::TempDir;

/// Command line.
#[derive(Parser)]
struct Args {
    /// Synthetic data options
    #[command(flatten)]
    data: Cli,
    /// Held-out query rows
    #[arg(long, default_value_t = 1_000)]
    n_query: usize,
    /// Comma-separated average bits per dimension
    #[arg(long, default_value = "1,2,4,6,8")]
    bits: String,
    /// Comma-separated nprobe values
    #[arg(long, default_value = "16,64")]
    nprobes: String,
    /// Rerank shortlist as a multiple of k
    #[arg(long, default_value_t = 10)]
    rerank: usize,
    /// Skip the RaBitQ arms
    #[arg(long)]
    saq_only: bool,
}

/// Which index an arm builds.
#[derive(Clone, Copy)]
enum Arm {
    /// IVF-RaBitQ with this many extra bits
    RaBitQ(usize),
    /// IVF-SAQ at these average bits, segmentation on or off
    Saq(f32, bool),
}

/// Runs every query at an `nprobe` and optional rerank factor.
type QueryFn = Box<dyn Fn(usize, Option<usize>) -> Vec<Vec<usize>>>;

/// Comma-separated list parser.
fn parse_list<V: std::str::FromStr>(s: &str) -> Vec<V> {
    s.split(',').filter_map(|x| x.trim().parse().ok()).collect()
}

fn main() {
    let args = Args::parse();
    let cli = &args.data;
    let (all, _) = generate_data(cli);
    let (n_all, dim) = (all.nrows(), all.ncols());
    let n = n_all - args.n_query;
    let db = all.subrows(0, n).to_owned();
    let queries = all.subrows(n, args.n_query).to_owned();
    let k = cli.k;
    println!(
        "{} db x {} dim, {} queries, k = {}, data {}, {}",
        n, dim, args.n_query, k, cli.data, cli.distance
    );

    let exact = build_exhaustive_index(db.as_ref(), &cli.distance, Verbosity::Quiet);
    let (truth, _) =
        query_exhaustive_index(queries.as_ref(), &exact, k, false, Verbosity::Quiet).unwrap();
    drop(exact);

    let bits: Vec<f32> = parse_list(&args.bits);
    let nprobes: Vec<usize> = parse_list(&args.nprobes);
    let nlist = (n as f64).sqrt() as usize;

    let mut arms = Vec::new();
    for &b in &bits {
        if !args.saq_only && b >= 1.0 && b.fract() == 0.0 {
            arms.push(Arm::RaBitQ(b as usize - 1));
        }
        arms.push(Arm::Saq(b, true));
        if b >= 1.0 && b.fract() == 0.0 {
            arms.push(Arm::Saq(b, false));
        }
    }

    println!(
        "| method | bits/dim | B/vec | build s | nprobe | recall | QPS | recall rr{} | QPS rr{} |",
        args.rerank, args.rerank
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    for arm in arms {
        let dir = TempDir::new().unwrap();
        let start = Instant::now();
        let (label, b, bytes, query): (String, f32, f64, QueryFn) = match arm {
            Arm::RaBitQ(ex) => {
                let idx = build_ivf_index_rabitq(
                    db.as_ref(),
                    Some(nlist),
                    None,
                    ex,
                    &cli.distance,
                    cli.seed as usize,
                    true,
                    Some(dir.path()),
                    StoreEncoding::Full,
                    Verbosity::Quiet,
                )
                .unwrap();
                let bytes = idx.memory_usage_bytes() as f64 / n as f64;
                let q = queries.clone();
                (
                    "IVF-RaBitQ".into(),
                    (ex + 1) as f32,
                    bytes,
                    Box::new(move |nprobe, rr| {
                        query_ivf_index_rabitq(
                            q.as_ref(),
                            &idx,
                            k,
                            Some(nprobe),
                            rr.is_some(),
                            rr,
                            false,
                            Verbosity::Quiet,
                        )
                        .unwrap()
                        .0
                    }),
                )
            }
            Arm::Saq(b, seg) => {
                let idx = build_ivf_index_saq(
                    db.as_ref(),
                    Some(nlist),
                    None,
                    Some(SaqParams::new(b, seg)),
                    &cli.distance,
                    cli.seed as usize,
                    true,
                    Some(dir.path()),
                    StoreEncoding::Full,
                    Verbosity::Quiet,
                )
                .unwrap();
                let bytes = idx.memory_usage_bytes() as f64 / n as f64;
                let plan: Vec<String> = idx
                    .plan()
                    .iter()
                    .map(|s| format!("{}x{}", s.dim, s.bits))
                    .collect();
                let q = queries.clone();
                (
                    format!(
                        "IVF-SAQ {} [{}]",
                        if seg { "seg" } else { "caq" },
                        plan.join(" ")
                    ),
                    b,
                    bytes,
                    Box::new(move |nprobe, rr| {
                        query_ivf_index_saq(
                            q.as_ref(),
                            &idx,
                            k,
                            Some(nprobe),
                            rr,
                            false,
                            Verbosity::Quiet,
                        )
                        .unwrap()
                        .0
                    }),
                )
            }
        };
        let build_s = start.elapsed().as_secs_f64();

        for &nprobe in &nprobes {
            let t = Instant::now();
            let plain = query(nprobe, None);
            let qps = args.n_query as f64 / t.elapsed().as_secs_f64();
            let t = Instant::now();
            let rr = query(nprobe, Some(args.rerank));
            let qps_rr = args.n_query as f64 / t.elapsed().as_secs_f64();
            println!(
                "| {} | {} | {:.1} | {:.2} | {} | {:.4} | {:.0} | {:.4} | {:.0} |",
                label,
                b,
                bytes,
                build_s,
                nprobe,
                calculate_recall(&truth, &plain, k),
                qps,
                calculate_recall(&truth, &rr, k),
                qps_rr
            );
        }
    }
}
