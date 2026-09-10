# A rigorous interval for the Trefethen operator norm

This repository gives a computer-assisted enclosure of the ℓ² operator norm
of the matrix in Trefethen's third challenge problem,

$$
A_{jk}=\left(\binom{j+k-1}{2}+j\right)^{-1},\qquad j,k\geq1.
$$

The [exact endpoints](certificate/endpoints.json) have **870 common decimal
places** and differ by **1.97338654216 × 10⁻⁸⁷¹**. The
[decimal prefix](certificate/digits.txt) begins 1.27422415282122818821…

The [paper](paper/main.tex) proves the enclosure by bounding the norm of a
sampled matrix, comparing it with a finite integer section, and estimating
the omitted tail. It gives the quadrature, Laplace approximation, and
residual estimates used in these steps, followed by the numerical
parameters and cost model.

The [certificate](certificate/) contains the numerical inputs and exact
endpoints. The [verification programs](verification/) and pinned Python
environment accompany those data.
The `computed` section of `certificate/resolvent.json` and the contents
of `certificate/lifting.json` give the intermediate intervals quoted
in the paper. Fresh values are written to `work/verified.json` by the
verification command below.

## Verify the interval

From the root of a writable Linux checkout, with
[uv](https://docs.astral.sh/uv/) installed, run:

```sh
uv run --frozen python verify.py
```

This checks file integrity, reconstructs the small compression and Laplace
approximation bounds, solves the resolvent system, combines the Gram
bounds for all 670 cells in 21 batches, and evaluates the finite and
infinite-tail corrections.
All numerical bounds use outward interval arithmetic. The command reads
the saved large-product, scalar-quadrature, and cell-Gram enclosures and
reproduces both exact rational endpoints in `work/verified.json`. A recorded
run took 2.65 seconds with peak resident memory of about 117 MiB.

To check only file integrity and the exact decimal representation, run:

```sh
uv run --frozen python verify.py --integrity-only
```

## Recompute numerical inputs

To reconstruct the scalar Gaussian errors and all cell Gram bounds while
using the saved large-product and Laplace-column enclosures, run:

```sh
uv run --frozen python verify.py --recompute-scalars
```

This writes the recomputed data and final verification result to `work/`.

The exact saved trial vectors are included in a 388 MB compressed archive,
split into eight files. Full recomputation reconstructs the Gaussian rules,
repeats the enclosed matrix products and projections onto the Laplace
columns, and recomputes every scalar stage:

```sh
uv run --frozen python verify.py --full --workers 16
```

The default product precision is 6,656 bits. `--workers` controls the large
product's process count and defaults to one; `--bits` changes its precision.
Full mode rejoins the archive in `work/witness.json.gz`, requiring another
388 MB of disk space, and writes the fresh product record to
`work/sampled.json`. A successful recomputation produces an interval
contained in the published one.

The recorded large calculation took 6,744.80 seconds on a cloud allocation
of 16 CPUs and 96 GiB, with peak aggregate proportional set size (PSS) of
71.23 GiB. Additional workers can increase peak memory use. A full
267,173-node repeat with the public program has not been run. Its complete
path was tested on a 158-node example, including independent dense-product
checks. That check can be repeated with:

```sh
uv run --frozen python verification/self_test.py
```

The [verification status](certificate/verification-status.json) lists the
inputs and computations in each mode, their precisions, and the completed
checks.

## Build the paper

With [Tectonic](https://tectonic-typesetting.github.io/) 0.15.0 installed:

```sh
mkdir -p dist
tectonic --outdir dist paper/main.tex
```

The output is `dist/main.pdf`. The
[repository workflow](https://github.com/epicycloids/trefethen-constant/actions/workflows/paper.yml)
verifies the interval and builds the PDF, available as the `trefethen-paper`
artifact of a successful run.
