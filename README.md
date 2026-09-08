# A rigorous interval for the Trefethen operator norm

This repository gives a rigorous interval for the ℓ² operator norm of the
matrix in Trefethen's third challenge problem,

$$
A_{jk}=\left(\binom{j+k-1}{2}+j\right)^{-1},\qquad j,k\geq1.
$$

The [exact endpoints](certificate/endpoints.json) have **762 common decimal
places** and differ by **1.78492467114 × 10⁻⁷⁶³**. The
[decimal prefix](certificate/digits.txt) begins 1.27422415282122818821…

The [paper source](paper/main.tex) gives the proof using Gaussian quadrature,
singular-value residual bounds, and an explicit correction for the infinite
tail. It also gives parameter choices, error and cost estimates, and references.
The [certificate data](certificate/) accompany the paper.
The three directories under [verification/](verification/) preserve the source
versions used for the product, quadrature, and final calculations.

## Repeat the final interval calculation

From the root of a writable checkout on Linux, with Python 3.14 and
[uv](https://docs.astral.sh/uv/), run:

```sh
uv run --frozen python verify.py
```

This checks certificate and source hashes and the exact endpoints, then
repeats the final interval calculation using the saved
[matrix–vector product bounds](certificate/sampled.json) and
[scalar quadrature errors](certificate/scalars.json).
A successful run reproduces both rational endpoints and writes the result to
`work/final-replay.json`. For file-integrity and rational endpoint checks
alone, add `--integrity-only`.

## Recompute from the supplied trial vectors

Full recomputation uses the supplied exact trial pair and configuration to
reconstruct the Gaussian quadrature rules, recompute the matrix–vector
products and residual bounds, recompute the scalar quadrature errors, and
apply the final bounds.

The original calculation completed. A separate attempt to recompute the
matrix–vector products at 6,144 bits with 12 workers was terminated by SIGKILL
under a 96 GiB memory limit.
No separate full recomputation has completed; a sufficient memory budget
for the command below has not been established. The
[verification status](certificate/verification-status.json) lists the completed
stages, and the paper reports the original run's timings and memory measurements.

```sh
uv run --frozen python verify.py --full --workers 16
```

The product and scalar quadrature stages use 7,680 and 4,256 bits, respectively.
`--workers` sets their process count and defaults to 1; additional workers
can increase peak memory. `--bits` changes only the final calculation's
precision, which defaults to 8,192 bits. A successful full run produces an
interval contained in the published interval and writes its records to `work/`.

The trial vectors occupy a 234 MB compressed archive split into five files.
Every verification mode checks their individual and combined hashes;
`--full` also rejoins them in `work/`, requiring another copy of the archive.

## Build the paper

With [Tectonic](https://tectonic-typesetting.github.io/) 0.15.0 installed:

```sh
mkdir -p dist
tectonic --outdir dist paper/main.tex
```

The output is `dist/main.pdf`. The
[repository workflow](https://github.com/epicycloids/trefethen-constant/actions/workflows/paper.yml) runs the default
verification command and builds the PDF.
