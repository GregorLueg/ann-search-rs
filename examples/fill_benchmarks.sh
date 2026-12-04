#!/usr/bin/env bash
set -euo pipefail

TEMPLATE_DIR="docs/templates"
OUTPUT_DIR="docs"
RESULTS_DIR="docs/results"

usage() {
    echo "Usage: $0 --kind <standard|gpu|mlx|binary|quantised|knn_graph|all> [--only <tag glob>] [--render-only] [--dry-run]" >&2
    echo "  --only <glob>   rerun only tags matching <glob> or <glob>:*, e.g. kmknn or 'kmknn:*:cell:*'" >&2
    echo "  --render-only   rebuild the doc from the template and cached results, run nothing" >&2
    exit 1
}

KIND=""
ONLY=""
RENDER_ONLY=false
DRY_RUN=false

while [ $# -gt 0 ]; do
    case "$1" in
        --kind)        KIND="$2"; shift 2 ;;
        --only)        ONLY="$2"; shift 2 ;;
        --render-only) RENDER_ONLY=true; shift ;;
        --dry-run)     DRY_RUN=true; shift ;;
        *)             usage ;;
    esac
done

[ -z "$KIND" ] && usage

if [ "$KIND" = "all" ]; then
    passthrough=()
    [ -n "$ONLY" ] && passthrough+=(--only "$ONLY")
    $RENDER_ONLY && passthrough+=(--render-only)
    $DRY_RUN && passthrough+=(--dry-run)
    for k in standard gpu binary quantised knn_graph; do
        echo "===== Kind: $k =====" >&2
        "$0" --kind "$k" ${passthrough[@]+"${passthrough[@]}"}
    done
    exit 0
fi

TEMPLATE="${TEMPLATE_DIR}/benchmarks_${KIND}.md.tmpl"
OUTPUT="${OUTPUT_DIR}/benchmarks_${KIND}.md"
CACHE_DIR="${RESULTS_DIR}/${KIND}"

if [ ! -f "$TEMPLATE" ]; then
    echo "Template not found: $TEMPLATE" >&2
    exit 1
fi

# Each cached table starts with this line, so a doc assembled from runs at
# different commits says so per table.
VERSION=$(grep -m1 '^version' Cargo.toml | cut -d'"' -f2)
# Dirty only when code differs; regenerated docs and results don't count.
COMMIT=$(git describe --always)
if [ -n "$(git status --porcelain -- src examples benches Cargo.toml Cargo.lock)" ]; then
    COMMIT="${COMMIT}-dirty"
fi
STAMP="ann-search-rs ${VERSION} (commit ${COMMIT}), run on $(date +%Y-%m-%d)"

# Tags contain `:`, which is awkward in file names; store them with `.`.
cache_file() {
    echo "${CACHE_DIR}/${1//:/.}.txt"
}

run_and_cache() {
    local tag="$1"
    shift
    local cmd=("$@")

    if $DRY_RUN; then
        echo "[dry-run] Would run [${tag}]: ${cmd[*]}" >&2
        return
    fi

    echo "Running [${tag}]: ${cmd[*]}" >&2
    local result_file
    result_file=$(mktemp)
    local err_file
    err_file=$(mktemp)

    # `<details>` is a CommonMark HTML block, which ends at the first blank
    # line. A blank line inside the captured table would therefore close the
    # block early and hand the rest of the output to the Markdown parser, where
    # a line of `-----` under text becomes a setext heading. Strip them: the
    # `=====` and `-----` rulers already separate the tables.
    "${cmd[@]}" 2>"$err_file" \
        | sed -n '/^=\{10,\}/,$p' \
        | sed '/^[[:space:]]*$/d' > "$result_file" || true

    # A failed run keeps the previous cached table rather than blanking it.
    if [ ! -s "$result_file" ]; then
        echo "WARNING: no table output for ${tag}, cache left as is" >&2
        if [ -s "$err_file" ]; then
            echo "--- stderr ---" >&2
            tail -5 "$err_file" >&2
            echo "--- end ---" >&2
        fi
        rm -f "$result_file" "$err_file"
        return
    fi

    rm -f "$err_file"
    mkdir -p "$CACHE_DIR"
    { echo "$STAMP"; cat "$result_file"; } > "$(cache_file "$tag")"
    rm -f "$result_file"
}

render() {
    CACHE_DIR="$CACHE_DIR" perl -pe '
        if (/<!-- BENCH:(.+?) -->/) {
            my $tag = $1;
            (my $name = $tag) =~ tr/:/./;
            if (open my $fh, "<", "$ENV{CACHE_DIR}/$name.txt") {
                local $/;
                $_ = <$fh>;
                close $fh;
            } else {
                warn "WARNING: no cached result for $tag\n";
            }
        }
        s/<!-- RUNINFO -->/*Each table starts with the ann-search-rs version and commit it was run on.*/;
    ' "$TEMPLATE" > "$OUTPUT"
}

case "$KIND" in
    standard)
        BENCHMARKS=(
            # annoy
            "annoy:euclidean:gaussian:32|cargo run --example gridsearch_annoy --release -- --distance euclidean"
            "annoy:cosine:gaussian:32|cargo run --example gridsearch_annoy --release -- --distance cosine"
            "annoy:euclidean:correlated:32|cargo run --example gridsearch_annoy --release -- --distance euclidean --data correlated"
            "annoy:euclidean:lowrank:32|cargo run --example gridsearch_annoy --release -- --distance euclidean --data lowrank"
            "annoy:euclidean:cell:128|cargo run --example gridsearch_annoy --release -- --distance euclidean --data cell --dim 128"

            # balltree
            "balltree:euclidean:gaussian:32|cargo run --example gridsearch_balltree --release -- --distance euclidean"
            "balltree:cosine:gaussian:32|cargo run --example gridsearch_balltree --release -- --distance cosine"
            "balltree:euclidean:correlated:32|cargo run --example gridsearch_balltree --release -- --distance euclidean --data correlated"
            "balltree:euclidean:lowrank:32|cargo run --example gridsearch_balltree --release -- --distance euclidean --data lowrank"
            "balltree:euclidean:cell:128|cargo run --example gridsearch_balltree --release -- --distance euclidean --data cell --dim 128"

            # hnsw
            "hnsw:euclidean:gaussian:32|cargo run --example gridsearch_hnsw --release -- --distance euclidean"
            "hnsw:cosine:gaussian:32|cargo run --example gridsearch_hnsw --release -- --distance cosine"
            "hnsw:manhattan:gaussian:32|cargo run --example gridsearch_hnsw --release -- --distance manhattan"
            "hnsw:euclidean:correlated:32|cargo run --example gridsearch_hnsw --release -- --distance euclidean --data correlated"
            "hnsw:euclidean:lowrank:32|cargo run --example gridsearch_hnsw --release -- --distance euclidean --data lowrank"
            "hnsw:euclidean:cell:128|cargo run --example gridsearch_hnsw --release -- --distance euclidean --data cell --dim 128"

            # ivf
            "ivf:euclidean:gaussian:32|cargo run --example gridsearch_ivf --release -- --distance euclidean"
            "ivf:cosine:gaussian:32|cargo run --example gridsearch_ivf --release -- --distance cosine"
            "ivf:euclidean:correlated:32|cargo run --example gridsearch_ivf --release -- --distance euclidean --data correlated"
            "ivf:euclidean:lowrank:32|cargo run --example gridsearch_ivf --release -- --distance euclidean --data lowrank"
            "ivf:euclidean:cell:128|cargo run --example gridsearch_ivf --release -- --distance euclidean --data cell --dim 128"

            # kd_forest
            "kd_forest:euclidean:gaussian:32|cargo run --example gridsearch_kd_forest --release -- --distance euclidean"
            "kd_forest:cosine:gaussian:32|cargo run --example gridsearch_kd_forest --release -- --distance cosine"
            "kd_forest:manhattan:gaussian:32|cargo run --example gridsearch_kd_forest --release -- --distance manhattan"
            "kd_forest:euclidean:correlated:32|cargo run --example gridsearch_kd_forest --release -- --distance euclidean --data correlated"
            "kd_forest:euclidean:lowrank:32|cargo run --example gridsearch_kd_forest --release -- --distance euclidean --data lowrank"
            "kd_forest:euclidean:cell:128|cargo run --example gridsearch_kd_forest --release -- --distance euclidean --data cell --dim 128"

            # kmknn
            "kmknn:euclidean:gaussian:32|cargo run --example gridsearch_kmknn --release -- --distance euclidean"
            "kmknn:cosine:gaussian:32|cargo run --example gridsearch_kmknn --release -- --distance cosine"
            "kmknn:euclidean:correlated:32|cargo run --example gridsearch_kmknn --release -- --distance euclidean --data correlated"
            "kmknn:euclidean:lowrank:32|cargo run --example gridsearch_kmknn --release -- --distance euclidean --data lowrank"
            "kmknn:euclidean:cell:128|cargo run --example gridsearch_kmknn --release -- --distance euclidean --data cell --dim 128"

            # lsh
            "lsh:euclidean:gaussian:32|cargo run --example gridsearch_lsh --release -- --distance euclidean"
            "lsh:cosine:gaussian:32|cargo run --example gridsearch_lsh --release -- --distance cosine"
            "lsh:euclidean:correlated:32|cargo run --example gridsearch_lsh --release -- --distance euclidean --data correlated"
            "lsh:euclidean:lowrank:32|cargo run --example gridsearch_lsh --release -- --distance euclidean --data lowrank"
            "lsh:euclidean:cell:128|cargo run --example gridsearch_lsh --release -- --distance euclidean --data cell --dim 128"

            # nndescent
            "nndescent:euclidean:gaussian:32|cargo run --example gridsearch_nndescent --release -- --distance euclidean"
            "nndescent:cosine:gaussian:32|cargo run --example gridsearch_nndescent --release -- --distance cosine"
            "nndescent:manhattan:gaussian:32|cargo run --example gridsearch_nndescent --release -- --distance manhattan"
            "nndescent:euclidean:correlated:32|cargo run --example gridsearch_nndescent --release -- --distance euclidean --data correlated"
            "nndescent:euclidean:lowrank:32|cargo run --example gridsearch_nndescent --release -- --distance euclidean --data lowrank"
            "nndescent:euclidean:cell:128|cargo run --example gridsearch_nndescent --release -- --distance euclidean --data cell --dim 128"

            # soar
            "soar:euclidean:gaussian:32|cargo run --example gridsearch_soar --release -- --distance euclidean"
            "soar:cosine:gaussian:32|cargo run --example gridsearch_soar --release -- --distance cosine"
            "soar:euclidean:correlated:32|cargo run --example gridsearch_soar --release -- --distance euclidean --data correlated"
            "soar:euclidean:lowrank:32|cargo run --example gridsearch_soar --release -- --distance euclidean --data lowrank"
            "soar:euclidean:cell:128|cargo run --example gridsearch_soar --release -- --distance euclidean --data cell --dim 128"
            "soar:cosine:cell:128|cargo run --example gridsearch_soar --release -- --distance cosine --data cell --dim 128"

            # nsg
            "nsg:euclidean:gaussian:32|cargo run --example gridsearch_nsg --release -- --distance euclidean"
            "nsg:cosine:gaussian:32|cargo run --example gridsearch_nsg --release -- --distance cosine"
            "nsg:manhattan:gaussian:32|cargo run --example gridsearch_nsg --release -- --distance manhattan"
            "nsg:euclidean:correlated:32|cargo run --example gridsearch_nsg --release -- --distance euclidean --data correlated"
            "nsg:euclidean:lowrank:32|cargo run --example gridsearch_nsg --release -- --distance euclidean --data lowrank"
            "nsg:euclidean:cell:128|cargo run --example gridsearch_nsg --release -- --distance euclidean --data cell --dim 128"

            # pipnn
            "pipnn:euclidean:gaussian:32|cargo run --example gridsearch_pipnn --release -- --distance euclidean"
            "pipnn:cosine:gaussian:32|cargo run --example gridsearch_pipnn --release -- --distance cosine"
            "pipnn:euclidean:correlated:32|cargo run --example gridsearch_pipnn --release -- --distance euclidean --data correlated"
            "pipnn:euclidean:lowrank:32|cargo run --example gridsearch_pipnn --release -- --distance euclidean --data lowrank"
            "pipnn:euclidean:cell:128|cargo run --example gridsearch_pipnn --release -- --distance euclidean --data cell --dim 128"

            # rnn_descent
            "rnn_descent:euclidean:gaussian:32|cargo run --example gridsearch_rnn_descent --release -- --distance euclidean"
            "rnn_descent:cosine:gaussian:32|cargo run --example gridsearch_rnn_descent --release -- --distance cosine"
            "rnn_descent:manhattan:gaussian:32|cargo run --example gridsearch_rnn_descent --release -- --distance manhattan"
            "rnn_descent:euclidean:correlated:32|cargo run --example gridsearch_rnn_descent --release -- --distance euclidean --data correlated"
            "rnn_descent:euclidean:lowrank:32|cargo run --example gridsearch_rnn_descent --release -- --distance euclidean --data lowrank"
            "rnn_descent:euclidean:cell:128|cargo run --example gridsearch_rnn_descent --release -- --distance euclidean --data cell --dim 128"

             # vamana
             "vamana:euclidean:gaussian:32|cargo run --example gridsearch_vamana --release -- --distance euclidean"
             "vamana:cosine:gaussian:32|cargo run --example gridsearch_vamana --release -- --distance cosine"
             "vamana:manhattan:gaussian:32|cargo run --example gridsearch_vamana --release -- --distance manhattan"
             "vamana:euclidean:correlated:32|cargo run --example gridsearch_vamana --release -- --distance euclidean --data correlated"
             "vamana:euclidean:lowrank:32|cargo run --example gridsearch_vamana --release -- --distance euclidean --data lowrank"
             "vamana:euclidean:cell:128|cargo run --example gridsearch_vamana --release -- --distance euclidean --data cell --dim 128"
        )
        ;;
    gpu)
        BENCHMARKS=(
            # standard patterns
            "gpu:euclidean:gaussian:32|cargo run --example gridsearch_gpu --release --features gpu -- --distance euclidean"
            "gpu:cosine:gaussian:32|cargo run --example gridsearch_gpu --release --features gpu -- --distance cosine"
            "gpu:euclidean:correlated:32|cargo run --example gridsearch_gpu --release --features gpu -- --distance euclidean --data correlated"
            "gpu:euclidean:lowrank:32|cargo run --example gridsearch_gpu --release --features gpu -- --distance euclidean --data lowrank"
            "gpu:euclidean:cell:128|cargo run --example gridsearch_gpu --release --features gpu -- --distance euclidean --data cell --dim 128"

            # CPU IVF baselines at larger sizes
            "ivf:euclidean:cell:64:250000|cargo run --example gridsearch_ivf --release -- --distance euclidean --data cell --n-samples 250000 --dim 64"
            "ivf:euclidean:cell:128:250000|cargo run --example gridsearch_ivf --release -- --distance euclidean --data cell --n-samples 250000 --dim 128"
            "ivf:euclidean:cell:64:500000|cargo run --example gridsearch_ivf --release -- --distance euclidean --data cell --n-samples 500000 --dim 64"
            "ivf:euclidean:cell:128:500000|cargo run --example gridsearch_ivf --release -- --distance euclidean --data cell --n-samples 500000 --dim 128"

            # GPU IVF at larger sizes
            "gpu:euclidean:cell:64:250000|cargo run --example gridsearch_gpu --release --features gpu -- --distance euclidean --data cell --n-samples 250000 --dim 64"
            "gpu:euclidean:cell:128:250000|cargo run --example gridsearch_gpu --release --features gpu -- --distance euclidean --data cell --n-samples 250000 --dim 128"
            "gpu:euclidean:cell:64:500000|cargo run --example gridsearch_gpu --release --features gpu -- --distance euclidean --data cell --n-samples 500000 --dim 64"
            "gpu:euclidean:cell:128:500000|cargo run --example gridsearch_gpu --release --features gpu -- --distance euclidean --data cell --n-samples 500000 --dim 128"

            # CAGRA

            # standard patterns
            "cagra:euclidean:gaussian:32|cargo run --example gridsearch_cagra --release --features gpu -- --distance euclidean"
            "cagra:cosine:gaussian:32|cargo run --example gridsearch_cagra --release --features gpu -- --distance cosine"
            "cagra:euclidean:correlated:32|cargo run --example gridsearch_cagra --release --features gpu -- --distance euclidean --data correlated"
            "cagra:euclidean:lowrank:32|cargo run --example gridsearch_cagra --release --features gpu -- --distance euclidean --data lowrank"
            "cagra:euclidean:cell:128|cargo run --example gridsearch_cagra --release --features gpu -- --distance euclidean --data cell --dim 128"

            # CAGRA at larger sizes
            "cagra:euclidean:cell:64:250000|cargo run --example gridsearch_cagra --release --features gpu -- --distance euclidean --data cell --n-samples 250000 --dim 64"
            "cagra:euclidean:cell:128:250000|cargo run --example gridsearch_cagra --release --features gpu -- --distance euclidean --data cell --n-samples 250000 --dim 128"
            "cagra:euclidean:cell:64:500000|cargo run --example gridsearch_cagra --release --features gpu -- --distance euclidean --data cell --n-samples 500000 --dim 64"
            "cagra:euclidean:cell:128:500000|cargo run --example gridsearch_cagra --release --features gpu -- --distance euclidean --data cell --n-samples 500000 --dim 128"

            # NSG CPU/GPU
            "nsg_cpu:euclidean:cell:128:250000|cargo run --example gridsearch_nsg --release -- --distance euclidean --data cell --n-samples 250000 --dim 128"
            "nsg_gpu:euclidean:cell:128:250000|cargo run --example gridsearch_nsg_gpu --features gpu --release -- --distance euclidean --data cell --n-samples 250000 --dim 128"
            "nsg_cpu:euclidean:cell:128:500000|cargo run --example gridsearch_nsg --release -- --distance euclidean --data cell --n-samples 500000 --dim 128"
            "nsg_gpu:euclidean:cell:128:500000|cargo run --example gridsearch_nsg_gpu --features gpu --release -- --distance euclidean --data cell --n-samples 500000 --dim 128"

        )
        ;;
    mlx)
        # Needs mlx-c installed; not part of --kind all.
        BENCHMARKS=(
            "mlx:euclidean:gaussian:32|cargo run --example gridsearch_mlx --release --features mlx -- --distance euclidean"
            "mlx:cosine:gaussian:32|cargo run --example gridsearch_mlx --release --features mlx -- --distance cosine"
            "mlx:euclidean:correlated:32|cargo run --example gridsearch_mlx --release --features mlx -- --distance euclidean --data correlated"
            "mlx:euclidean:lowrank:32|cargo run --example gridsearch_mlx --release --features mlx -- --distance euclidean --data lowrank"
            "mlx:euclidean:cell:128|cargo run --example gridsearch_mlx --release --features mlx -- --distance euclidean --data cell --dim 128"
            "mlx:euclidean:cell:64:250000|cargo run --example gridsearch_mlx --release --features mlx -- --distance euclidean --data cell --n-samples 250000 --dim 64"
            "mlx:euclidean:cell:128:250000|cargo run --example gridsearch_mlx --release --features mlx -- --distance euclidean --data cell --n-samples 250000 --dim 128"
            "mlx:euclidean:cell:64:500000|cargo run --example gridsearch_mlx --release --features mlx -- --distance euclidean --data cell --n-samples 500000 --dim 64"
            "mlx:euclidean:cell:128:500000|cargo run --example gridsearch_mlx --release --features mlx -- --distance euclidean --data cell --n-samples 500000 --dim 128"
            "cagra_mlx:euclidean:gaussian:32|cargo run --example gridsearch_cagra_mlx --release --features mlx -- --distance euclidean"
            "cagra_mlx:cosine:gaussian:32|cargo run --example gridsearch_cagra_mlx --release --features mlx -- --distance cosine"
            "cagra_mlx:euclidean:correlated:32|cargo run --example gridsearch_cagra_mlx --release --features mlx -- --distance euclidean --data correlated"
            "cagra_mlx:euclidean:lowrank:32|cargo run --example gridsearch_cagra_mlx --release --features mlx -- --distance euclidean --data lowrank"
            "cagra_mlx:euclidean:cell:128|cargo run --example gridsearch_cagra_mlx --release --features mlx -- --distance euclidean --data cell --dim 128"
            "cagra_mlx:euclidean:cell:64:250000|cargo run --example gridsearch_cagra_mlx --release --features mlx -- --distance euclidean --data cell --n-samples 250000 --dim 64"
            "cagra_mlx:euclidean:cell:128:250000|cargo run --example gridsearch_cagra_mlx --release --features mlx -- --distance euclidean --data cell --n-samples 250000 --dim 128"
            "cagra_mlx:euclidean:cell:64:500000|cargo run --example gridsearch_cagra_mlx --release --features mlx -- --distance euclidean --data cell --n-samples 500000 --dim 64"
            "cagra_mlx:euclidean:cell:128:500000|cargo run --example gridsearch_cagra_mlx --release --features mlx -- --distance euclidean --data cell --n-samples 500000 --dim 128"
            "mlx_knn:euclidean:lowrank:32:250000|cargo run --example bench_mlx_nndescent --release --features gpu,mlx -- --distance euclidean --data lowrank --n-samples 250000 --dim 32"
            "mlx_knn:euclidean:lowrank:64:250000|cargo run --example bench_mlx_nndescent --release --features gpu,mlx -- --distance euclidean --data lowrank --n-samples 250000 --dim 64"
            "mlx_knn:euclidean:lowrank:32:500000|cargo run --example bench_mlx_nndescent --release --features gpu,mlx -- --distance euclidean --data lowrank --n-samples 500000 --dim 32"
            "mlx_knn:euclidean:lowrank:64:500000|cargo run --example bench_mlx_nndescent --release --features gpu,mlx -- --distance euclidean --data lowrank --n-samples 500000 --dim 64"
            "mlx_knn:euclidean:lowrank:32:1000000|cargo run --example bench_mlx_nndescent --release --features gpu,mlx -- --distance euclidean --data lowrank --n-samples 1000000 --dim 32"
            "mlx_knn:euclidean:lowrank:64:1000000|cargo run --example bench_mlx_nndescent --release --features gpu,mlx -- --distance euclidean --data lowrank --n-samples 1000000 --dim 64"
        )
        ;;
    binary)
        BENCHMARKS=(
            "binary:euclidean:correlated:256:50000|cargo run --example gridsearch_binary --release --features binary -- --data correlated --n-samples 50000 --dim 256"
            "binary:euclidean:lowrank:256:50000|cargo run --example gridsearch_binary --release --features binary -- --data lowrank --n-samples 50000 --dim 256 --intrinsic-dim 32"
            "binary:euclidean:embedding:256:50000|cargo run --example gridsearch_binary --release --features binary -- --data embedding --n-samples 50000 --dim 256"

            "binary:euclidean:correlated:512:50000|cargo run --example gridsearch_binary --release --features binary -- --data correlated --n-samples 50000 --dim 512"
            "binary:euclidean:lowrank:512:50000|cargo run --example gridsearch_binary --release --features binary -- --data lowrank --n-samples 50000 --dim 512 --intrinsic-dim 64"
            "binary:euclidean:embedding:512:50000|cargo run --example gridsearch_binary --release --features binary -- --data embedding --n-samples 50000 --dim 512"

            "binary:euclidean:correlated:768:50000|cargo run --example gridsearch_binary --release --features binary -- --data correlated --n-samples 50000 --dim 768"
            "binary:euclidean:lowrank:768:50000|cargo run --example gridsearch_binary --release --features binary -- --data lowrank --n-samples 50000 --dim 768 --intrinsic-dim 128"
            "binary:euclidean:embedding:768:50000|cargo run --example gridsearch_binary --release --features binary -- --data embedding --n-samples 50000 --dim 768"

            "rabitq:euclidean:correlated:256:50000|cargo run --example gridsearch_rabitq --release --features binary -- --data correlated --n-samples 50000 --dim 256"
            "rabitq:euclidean:lowrank:256:50000|cargo run --example gridsearch_rabitq --release --features binary -- --data lowrank --n-samples 50000 --dim 256 --intrinsic-dim 32"
            "rabitq:euclidean:embedding:256:50000|cargo run --example gridsearch_rabitq --release --features binary -- --data embedding --n-samples 50000 --dim 256"

            "rabitq:euclidean:correlated:512:50000|cargo run --example gridsearch_rabitq --release --features binary -- --data correlated --n-samples 50000 --dim 512"
            "rabitq:euclidean:lowrank:512:50000|cargo run --example gridsearch_rabitq --release --features binary -- --data lowrank --n-samples 50000 --dim 512 --intrinsic-dim 64"
            "rabitq:euclidean:embedding:512:50000|cargo run --example gridsearch_rabitq --release --features binary -- --data embedding --n-samples 50000 --dim 512"

            "rabitq:euclidean:correlated:768:50000|cargo run --example gridsearch_rabitq --release --features binary -- --data correlated --n-samples 50000 --dim 768"
            "rabitq:euclidean:lowrank:768:50000|cargo run --example gridsearch_rabitq --release --features binary -- --data lowrank --n-samples 50000 --dim 768 --intrinsic-dim 128"
            "rabitq:euclidean:embedding:768:50000|cargo run --example gridsearch_rabitq --release --features binary -- --data embedding --n-samples 50000 --dim 768"

            "rabitq_graphs:euclidean:correlated:256:50000|cargo run --example gridsearch_rabitq_graphs --release --features binary,quantised -- --data correlated --n-samples 50000 --dim 256"
            "rabitq_graphs:euclidean:lowrank:256:50000|cargo run --example gridsearch_rabitq_graphs --release --features binary,quantised -- --data lowrank --n-samples 50000 --dim 256 --intrinsic-dim 32"
            "rabitq_graphs:euclidean:embedding:256:50000|cargo run --example gridsearch_rabitq_graphs --release --features binary,quantised -- --data embedding --n-samples 50000 --dim 256"

            "rabitq_graphs:euclidean:correlated:512:50000|cargo run --example gridsearch_rabitq_graphs --release --features binary,quantised -- --data correlated --n-samples 50000 --dim 512"
            "rabitq_graphs:euclidean:lowrank:512:50000|cargo run --example gridsearch_rabitq_graphs --release --features binary,quantised -- --data lowrank --n-samples 50000 --dim 512 --intrinsic-dim 64"
            "rabitq_graphs:euclidean:embedding:512:50000|cargo run --example gridsearch_rabitq_graphs --release --features binary,quantised -- --data embedding --n-samples 50000 --dim 512"

            "rabitq_graphs:euclidean:correlated:768:50000|cargo run --example gridsearch_rabitq_graphs --release --features binary,quantised -- --data correlated --n-samples 50000 --dim 768"
            "rabitq_graphs:euclidean:lowrank:768:50000|cargo run --example gridsearch_rabitq_graphs --release --features binary,quantised -- --data lowrank --n-samples 50000 --dim 768 --intrinsic-dim 128"
            "rabitq_graphs:euclidean:embedding:768:50000|cargo run --example gridsearch_rabitq_graphs --release --features binary,quantised -- --data embedding --n-samples 50000 --dim 768"

            "turboquant:euclidean:correlated:256:50000|cargo run --example gridsearch_tq --release --features binary -- --data correlated --n-samples 50000 --dim 256"
            "turboquant:euclidean:lowrank:256:50000|cargo run --example gridsearch_tq --release --features binary -- --data lowrank --n-samples 50000 --dim 256 --intrinsic-dim 32"
            "turboquant:euclidean:embedding:256:50000|cargo run --example gridsearch_tq --release --features binary -- --data embedding --n-samples 50000 --dim 256"

            "turboquant:euclidean:correlated:512:50000|cargo run --example gridsearch_tq --release --features binary -- --data correlated --n-samples 50000 --dim 512"
            "turboquant:euclidean:lowrank:512:50000|cargo run --example gridsearch_tq --release --features binary -- --data lowrank --n-samples 50000 --dim 512 --intrinsic-dim 64"
            "turboquant:euclidean:embedding:512:50000|cargo run --example gridsearch_tq --release --features binary -- --data embedding --n-samples 50000 --dim 512"

            "turboquant:euclidean:correlated:768:50000|cargo run --example gridsearch_tq --release --features binary -- --data correlated --n-samples 50000 --dim 768"
            "turboquant:euclidean:lowrank:768:50000|cargo run --example gridsearch_tq --release --features binary -- --data lowrank --n-samples 50000 --dim 768 --intrinsic-dim 128"
            "turboquant:euclidean:embedding:768:50000|cargo run --example gridsearch_tq --release --features binary -- --data embedding --n-samples 50000 --dim 768"

            "saq:euclidean:correlated:256:50000|cargo run --example gridsearch_saq --release --features binary,quantised -- --data correlated --n-samples 50000 --dim 256"
            "saq:euclidean:lowrank:256:50000|cargo run --example gridsearch_saq --release --features binary,quantised -- --data lowrank --n-samples 50000 --dim 256 --intrinsic-dim 32"
            "saq:euclidean:embedding:256:50000|cargo run --example gridsearch_saq --release --features binary,quantised -- --data embedding --n-samples 50000 --dim 256"

            "saq:euclidean:correlated:512:50000|cargo run --example gridsearch_saq --release --features binary,quantised -- --data correlated --n-samples 50000 --dim 512"
            "saq:euclidean:lowrank:512:50000|cargo run --example gridsearch_saq --release --features binary,quantised -- --data lowrank --n-samples 50000 --dim 512 --intrinsic-dim 64"
            "saq:euclidean:embedding:512:50000|cargo run --example gridsearch_saq --release --features binary,quantised -- --data embedding --n-samples 50000 --dim 512"

            "saq:euclidean:correlated:768:50000|cargo run --example gridsearch_saq --release --features binary,quantised -- --data correlated --n-samples 50000 --dim 768"
            "saq:euclidean:lowrank:768:50000|cargo run --example gridsearch_saq --release --features binary,quantised -- --data lowrank --n-samples 50000 --dim 768 --intrinsic-dim 128"
            "saq:euclidean:embedding:768:50000|cargo run --example gridsearch_saq --release --features binary,quantised -- --data embedding --n-samples 50000 --dim 768"
        )
        ;;
    quantised)
        BENCHMARKS=(
            "bf16:euclidean:gaussian:32|cargo run --example gridsearch_bf16 --release --features quantised -- --distance euclidean"
            "bf16:cosine:gaussian:32|cargo run --example gridsearch_bf16 --release --features quantised -- --distance cosine"
            "bf16:euclidean:correlated:32|cargo run --example gridsearch_bf16 --release --features quantised -- --distance euclidean --data correlated"
            "bf16:euclidean:lowrank:32|cargo run --example gridsearch_bf16 --release --features quantised -- --distance euclidean --data lowrank"
            "bf16:euclidean:lowrank:128|cargo run --example gridsearch_bf16 --release --features quantised -- --distance euclidean --data lowrank --dim 128"

            "sq8:euclidean:gaussian:32|cargo run --example gridsearch_sq8 --release --features quantised -- --distance euclidean"
            "sq8:cosine:gaussian:32|cargo run --example gridsearch_sq8 --release --features quantised -- --distance cosine"
            "sq8:euclidean:correlated:32|cargo run --example gridsearch_sq8 --release --features quantised -- --distance euclidean --data correlated"
            "sq8:euclidean:lowrank:32|cargo run --example gridsearch_sq8 --release --features quantised -- --distance euclidean --data lowrank"
            "sq8:euclidean:lowrank:128|cargo run --example gridsearch_sq8 --release --features quantised -- --distance euclidean --data lowrank --dim 128"

            "hnsw_sq8u:euclidean:gaussian:32|cargo run --example gridsearch_hnsw_quantised --release --features quantised -- --distance euclidean"
            "hnsw_sq8u:cosine:gaussian:32|cargo run --example gridsearch_hnsw_quantised --release --features quantised -- --distance cosine"
            "hnsw_sq8u:euclidean:correlated:32|cargo run --example gridsearch_hnsw_quantised --release --features quantised -- --distance euclidean --data correlated"
            "hnsw_sq8u:euclidean:lowrank:32|cargo run --example gridsearch_hnsw_quantised --release --features quantised -- --distance euclidean --data lowrank"
            "hnsw_sq8u:euclidean:cell:128|cargo run --example gridsearch_hnsw_quantised --release --features quantised -- --distance euclidean --data cell --dim 128"
            "hnsw_sq8u:cosine:cell:128|cargo run --example gridsearch_hnsw_quantised --release --features quantised -- --distance cosine --data cell --dim 128"

            "zoom_sq:euclidean:gaussian:32|cargo run --example gridsearch_zoom_sq --release --features quantised -- --distance euclidean"
            "zoom_sq:cosine:gaussian:32|cargo run --example gridsearch_zoom_sq --release --features quantised -- --distance cosine"
            "zoom_sq:euclidean:correlated:32|cargo run --example gridsearch_zoom_sq --release --features quantised -- --distance euclidean --data correlated"
            "zoom_sq:euclidean:lowrank:32|cargo run --example gridsearch_zoom_sq --release --features quantised -- --distance euclidean --data lowrank"
            "zoom_sq:euclidean:cell:32|cargo run --example gridsearch_zoom_sq --release --features quantised -- --distance euclidean --data cell"
            "zoom_sq:euclidean:correlated:64|cargo run --example gridsearch_zoom_sq --release --features quantised -- --distance euclidean --data correlated --dim 64"
            "zoom_sq:euclidean:cell:64|cargo run --example gridsearch_zoom_sq --release --features quantised -- --distance euclidean --data cell --dim 64"

            "pq:euclidean:correlated:256:50000|cargo run --example gridsearch_pq --release --features quantised -- --data correlated --n-samples 50000 --dim 256"
            "pq:euclidean:lowrank:256:50000|cargo run --example gridsearch_pq --release --features quantised -- --data lowrank --n-samples 50000 --dim 256 --intrinsic-dim 32"
            "pq:euclidean:embedding:256:50000|cargo run --example gridsearch_pq --release --features quantised -- --data embedding --n-samples 50000 --dim 256"

            "pq:euclidean:correlated:512:50000|cargo run --example gridsearch_pq --release --features quantised -- --data correlated --n-samples 50000 --dim 512"
            "pq:euclidean:lowrank:512:50000|cargo run --example gridsearch_pq --release --features quantised -- --data lowrank --n-samples 50000 --dim 512 --intrinsic-dim 64"
            "pq:euclidean:embedding:512:50000|cargo run --example gridsearch_pq --release --features quantised -- --data embedding --n-samples 50000 --dim 512"

            "pq:euclidean:correlated:768:50000|cargo run --example gridsearch_pq --release --features quantised -- --data correlated --n-samples 50000 --dim 768"
            "pq:euclidean:lowrank:768:50000|cargo run --example gridsearch_pq --release --features quantised -- --data lowrank --n-samples 50000 --dim 768 --intrinsic-dim 64"
            "pq:euclidean:embedding:768:50000|cargo run --example gridsearch_pq --release --features quantised -- --data embedding --n-samples 50000 --dim 768"

            "opq:euclidean:correlated:256:50000|cargo run --example gridsearch_opq --release --features quantised -- --data correlated --n-samples 50000 --dim 256"
            "opq:euclidean:lowrank:256:50000|cargo run --example gridsearch_opq --release --features quantised -- --data lowrank --n-samples 50000 --dim 256 --intrinsic-dim 32"
            "opq:euclidean:embedding:256:50000|cargo run --example gridsearch_opq --release --features quantised -- --data embedding --n-samples 50000 --dim 256"

            "opq:euclidean:correlated:512:50000|cargo run --example gridsearch_opq --release --features quantised -- --data correlated --n-samples 50000 --dim 512"
            "opq:euclidean:lowrank:512:50000|cargo run --example gridsearch_opq --release --features quantised -- --data lowrank --n-samples 50000 --dim 512 --intrinsic-dim 64"
            "opq:euclidean:embedding:512:50000|cargo run --example gridsearch_opq --release --features quantised -- --data embedding --n-samples 50000 --dim 512"

            "opq:euclidean:correlated:768:50000|cargo run --example gridsearch_opq --release --features quantised -- --data correlated --n-samples 50000 --dim 768"
            "opq:euclidean:lowrank:768:50000|cargo run --example gridsearch_opq --release --features quantised -- --data lowrank --n-samples 50000 --dim 768 --intrinsic-dim 64"
            "opq:euclidean:embedding:768:50000|cargo run --example gridsearch_opq --release --features quantised -- --data embedding --n-samples 50000 --dim 768"

            "soar_pq:euclidean:correlated:512:50000|cargo run --example gridsearch_soar_pq --release --features quantised -- --data correlated --n-samples 50000 --dim 512"
            "soar_pq:euclidean:lowrank:512:50000|cargo run --example gridsearch_soar_pq --release --features quantised -- --data lowrank --n-samples 50000 --dim 512 --intrinsic-dim 64"
            "soar_pq:euclidean:embedding:512:50000|cargo run --example gridsearch_soar_pq --release --features quantised -- --data embedding --n-samples 50000 --dim 512"
            "soar_pq:cosine:embedding:512:50000|cargo run --example gridsearch_soar_pq --release --features quantised -- --distance cosine --data embedding --n-samples 50000 --dim 512"

            "soar_opq:euclidean:correlated:512:50000|cargo run --example gridsearch_soar_opq --release --features quantised -- --data correlated --n-samples 50000 --dim 512"
            "soar_opq:euclidean:lowrank:512:50000|cargo run --example gridsearch_soar_opq --release --features quantised -- --data lowrank --n-samples 50000 --dim 512 --intrinsic-dim 64"
            "soar_opq:euclidean:embedding:512:50000|cargo run --example gridsearch_soar_opq --release --features quantised -- --data embedding --n-samples 50000 --dim 512"
            "soar_opq:cosine:embedding:512:50000|cargo run --example gridsearch_soar_opq --release --features quantised -- --distance cosine --data embedding --n-samples 50000 --dim 512"
        )
        ;;
    knn_graph)
        BENCHMARKS=(
            # CPU NN-Descent: (query), (self) and (extract) rows in one table
            "nndescent:euclidean:gaussian:32|cargo run --example gridsearch_nndescent --release -- --distance euclidean"
            "nndescent:euclidean:lowrank:32|cargo run --example gridsearch_nndescent --release -- --distance euclidean --data lowrank"
            "nndescent:euclidean:cell:128|cargo run --example gridsearch_nndescent --release -- --distance euclidean --data cell --dim 128"

            # GPU NN-Descent / CAGRA: extract vs self-beam
            "gpu_knn:euclidean:lowrank:32:250000|cargo run --example knn_comparison_gpu --release --features gpu -- --distance euclidean --data lowrank --n-samples 250000"
            "gpu_knn:euclidean:lowrank:64:250000|cargo run --example knn_comparison_gpu --release --features gpu -- --distance euclidean --data lowrank --n-samples 250000 --dim 64"
            "gpu_knn:euclidean:lowrank:32:500000|cargo run --example knn_comparison_gpu --release --features gpu -- --distance euclidean --data lowrank --n-samples 500000"
            "gpu_knn:euclidean:lowrank:64:500000|cargo run --example knn_comparison_gpu --release --features gpu -- --distance euclidean --data lowrank --n-samples 500000 --dim 64"
            "gpu_knn:euclidean:lowrank:32:1000000|cargo run --example knn_comparison_gpu --release --features gpu -- --distance euclidean --data lowrank --n-samples 1000000"
            "gpu_knn:euclidean:lowrank:64:1000000|cargo run --example knn_comparison_gpu --release --features gpu -- --distance euclidean --data lowrank --n-samples 1000000 --dim 64"
            "gpu_knn:euclidean:lowrank:32:2500000|cargo run --example knn_comparison_gpu --release --features gpu -- --distance euclidean --data lowrank --n-samples 2500000"

            # Clustered GPU NN-Descent. Ground truth is a CPU exhaustive
            # self-query here, so these stop lower than the CAGRA runs above.
            "clustered_nnd:euclidean:lowrank:32:250000|cargo run --example gridsearch_clustered_nndescent --release --features gpu -- --distance euclidean --data lowrank --n-samples 250000"
            "clustered_nnd:euclidean:lowrank:64:250000|cargo run --example gridsearch_clustered_nndescent --release --features gpu -- --distance euclidean --data lowrank --n-samples 250000 --dim 64"
            "clustered_nnd:euclidean:lowrank:32:500000|cargo run --example gridsearch_clustered_nndescent --release --features gpu -- --distance euclidean --data lowrank --n-samples 500000"
        )
        ;;
    *)
        echo "Unknown kind: $KIND" >&2
        usage
        ;;
esac

if ! $RENDER_ONLY; then
    matched=0
    for entry in "${BENCHMARKS[@]}"; do
        tag="${entry%%|*}"
        cmd_str="${entry#*|}"
        # shellcheck disable=SC2053
        if [ -n "$ONLY" ] && [[ $tag != $ONLY && $tag != $ONLY:* ]]; then
            continue
        fi
        matched=$((matched + 1))
        # Published tables run on faer, which is what non-macOS builds get. The
        # default `accelerate` feature only changes macOS and would flatter the
        # GEMM-heavy rows there.
        cmd_str="${cmd_str/cargo run /cargo run --no-default-features }"
        # shellcheck disable=SC2086
        run_and_cache "$tag" $cmd_str
    done
    [ "$matched" -eq 0 ] && echo "No ${KIND} tags match '${ONLY}'" >&2
fi

if $DRY_RUN; then
    echo "Dry run complete, $OUTPUT untouched"
else
    render
    echo "Generated: $OUTPUT"
fi
