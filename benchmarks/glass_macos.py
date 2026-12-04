# ruff: noqa: E501  (patch texts must match upstream verbatim)
"""Patch a zilliztech/pyglass checkout so it builds on Apple Silicon.

Tested against commit d2296ec. Idempotent: rerunning skips what is already
patched. Build and install into this project's env:

    git clone https://github.com/zilliztech/pyglass /path/to/pyglass
    git -C /path/to/pyglass checkout d2296ec
    uv run glass_macos.py /path/to/pyglass
    echo "pybind11<3" > /tmp/glass-constraints.txt
    uv build --wheel --python 3.12 --build-constraint /tmp/glass-constraints.txt \
        --out-dir /tmp/glass-wheel /path/to/pyglass/python
    uv pip install /tmp/glass-wheel/glass-2.1.0-*.whl

Needs Homebrew `libomp`. pybind11 3 rejects the binding's `Index.build`
overload, hence the pin.
"""

from pathlib import Path

import click
from beartype import beartype

LIBOMP = "/opt/homebrew/opt/libomp"

# (file, upstream text, replacement)
PATCHES: list[tuple[str, str, str]] = [
    # Linux GCC flags: no -lrt on macOS, Apple clang wants -mcpu and an
    # external libomp, and it rejects a float-to-int narrowing in refiner.hpp.
    (
        "python/build_extension.py",
        """    c_opts = {
        "unix": "-Ofast -lrt -march=native -fpic -fopenmp -ftree-vectorize -ftree-vectorizer-verbose=0".split()
    }

    link_opts = {
        "unix": [],
    }

    c_opts["unix"].append("-fopenmp")
    link_opts["unix"].extend(["-fopenmp", "-pthread"])""",
        f"""    c_opts = {{
        "unix": "-O3 -ffast-math -mcpu=native -fpic -Wno-c++11-narrowing -Xpreprocessor -fopenmp -I{LIBOMP}/include".split()
    }}

    link_opts = {{
        "unix": ["-L{LIBOMP}/lib", "-lomp", "-Wl,-rpath,{LIBOMP}/lib"],
    }}""",
    ),
    # Unguarded x86 header; the AVX-512 body below it is already guarded.
    (
        "glass/quant/sq1_quant.hpp",
        "#pragma once\n\n#include <immintrin.h>\n",
        "#pragma once\n\n#if defined(__SSE2__)\n#include <immintrin.h>\n#endif\n",
    ),
    # Linux-only madvise flag.
    (
        "glass/memory.hpp",
        "        madvise(p, len, MADV_HUGEPAGE);\n",
        "#ifdef MADV_HUGEPAGE\n        madvise(p, len, MADV_HUGEPAGE);\n#endif\n",
    ),
    # helpa declares the SQ2U kernel but only defines it for x86, so the
    # module fails to load. Scalar fallback, only there to link.
    (
        "third_party/helpa/helpa/platform/arm/l2_impl.hpp",
        "}  // namespace helpa\n\n#endif",
        """inline int32_t
l2a_u2_u2(const uint8_t* x, const uint8_t* y, const int32_t d) {
    int32_t ans = 0;
    for (int32_t i = 0; i < d; ++i) {
        int32_t t = int32_t(x[i / 4] >> ((i & 3) * 2) & 3) - int32_t(y[i / 4] >> ((i & 3) * 2) & 3);
        ans += t * t;
    }
    return ans;
}

}  // namespace helpa

#endif""",
    ),
]


@click.command()
@click.argument("root", type=click.Path(exists=True, file_okay=False, path_type=Path))
@beartype
def main(root: Path) -> None:
    """Apply the macOS patches to the pyglass checkout at ROOT."""
    for rel, old, new in PATCHES:
        f = root / rel
        text = f.read_text()
        if new in text:
            continue
        if text.count(old) != 1:
            raise click.ClickException(f"{rel}: upstream text not found once")
        f.write_text(text.replace(old, new))
        click.echo(f"patched {rel}")


if __name__ == "__main__":
    main()
