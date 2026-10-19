# A rigorous interval for the Trefethen operator norm

This repository contains the manuscript, certificate data, and verification
programs for a computer-assisted enclosure of the $`\ell^2(\mathbb{N})`$
operator norm $`T = \|A\|_{\ell^2 \to \ell^2}`$ of the infinite matrix in
Problem 3 of Trefethen's hundred-digit challenge,

$$
A_{jk} = \left(\binom{j+k-1}{2} + j\right)^{-1}
       = \frac{2}{(j+k-1)^2 + j - k + 1}, \qquad j, k \ge 1.
$$

The certified rational endpoints $`L \le T \le U`$ in
[`certificate/endpoints.json`](certificate/endpoints.json) share **870
digits after the decimal point** and differ by

$$
U - L = 1.97338654216 \times 10^{-871}, \qquad
T = 1.274224152821228188212340639725\ldots
$$

The shared 870-digit decimal prefix is in
[`certificate/digits.txt`](certificate/digits.txt).

## Method

The [paper](paper/main.tex) proves $`L \le T \le U`$ in three stages, with all
numerical bounds evaluated in outward real and complex interval arithmetic:

1. **Norm of a sampled quadrature matrix.**
   On a finite section of order $`N = 2^{680} - 1`$, we keep an initial prefix
   of integers with weight one and discretize the remaining dyadic blocks
   $`[a, 2a - 1] \cap \mathbb{N}`$ by Gaussian quadrature rules for counting
   measure constructed from Hahn polynomials. This compresses $`A_N`$ to a
   symmetrically weighted matrix $`B_{ij} = \sqrt{w_i}\,a(c_i, c_j)\sqrt{w_j}`$
   of order $`n = 267{,}173`$. To enclose $`s = \|B\|_2`$ from unit trial vectors
   without requiring a residual of order $`10^{-435}`$, we express $`s - \mu`$
   through the Schur-complement resolvent on the orthogonal complement of the
   trial vector and approximate $`B`$ in operator norm by a low-rank
   Laplace-transform quadrature sum $`\widetilde{B} = \mathcal{U}\mathcal{V}^T`$.
   The approximate resolvent is evaluated through a small Woodbury linear
   system, using an isometric block compression of $`B`$ to bound $`\sigma_2(B)`$.
2. **Comparison with the integer section.**
   Evaluating the kernel at integer arguments against the unit singular
   vectors of $`B`$ extends them to a trial vector $`z = (Uy, Vx)/\sqrt{2}`$ for
   the dilation of $`A_N`$. The single-variable quadrature difference
   $`g = \|z\|^2 - s^2`$ is larger than the target interval width and is
   therefore enclosed with sign on each dyadic cell using the Gaussian Peano
   kernel, the Genocchi–Hermite simplex representation of four-factor
   reciprocal derivatives, and scalar quadrature errors evaluated from the
   cell's Jacobi continued fraction. Combining this enclosure with
   Bernstein-ellipse bounds for the two-variable quadrature error and lifted
   residual encloses $`s_N = \|A_N\|_2`$ by the Kato–Temple inequality.
3. **Correction for the infinite tail.**
   Extending the unit singular vectors of $`A_N`$ by zero to $`\ell^2(\mathbb{N})`$,
   a second-order Schur-complement expansion on the dilation $`H`$ of $`A`$
   expresses $`T - s_N`$ in terms of the squared norm $`R = \|r\|^2 \asymp N^{-3}`$
   and quadratic form $`J = \langle r, Hr\rangle \asymp N^{-4}`$ of the tail
   residual, with an explicit $`O(N^{-5})`$ remainder. Expanding the tail
   entries through order $`j^{-3}`$ encloses $`R`$ and $`J`$ from the transported
   $`\ell^1`$ sums and first moments of the finite singular vectors, leaving an
   overall tail uncertainty of order $`(\log N)^2 N^{-5}`$.

## Repository layout

- [`paper/`](paper/) — LaTeX source of the manuscript (`main.tex`,
  `compression.tex`, `laplace-resolvent.tex`, `gram-correction.tex`, and
  `interval.tex`).
- [`verify.py`](verify.py) and [`verification/`](verification/) — Verification
  entry point, interval arithmetic modules, and the 158-node self-test
  (`verification/self_test.py`).
- [`certificate/`](certificate/) — Numerical certificate data:
  - [`endpoints.json`](certificate/endpoints.json) and
    [`digits.txt`](certificate/digits.txt): exact rational endpoints and
    870-digit prefix.
  - [`sampled.json`](certificate/sampled.json) and
    [`witness.json`](certificate/witness.json): dyadic quadrature schedule,
    enclosed trial products and Laplace projections, and manifest for the
    eight-part 388 MB archive of exact dyadic trial vectors.
  - [`compression.json`](certificate/compression.json) and
    [`resolvent.json`](certificate/resolvent.json): isometric compression
    inputs, Laplace approximation parameters, and intermediate resolvent
    intervals quoted in the paper.
  - [`scalars.json`](certificate/scalars.json),
    [`gram.json`](certificate/gram.json), and
    [`lifting.json`](certificate/lifting.json): scalar quadrature errors,
    cell Gram enclosures (670 cells in 21 batches), and intermediate lift and
    tail intervals quoted in the paper.
  - [`integrity.json`](certificate/integrity.json) and
    [`verification-status.json`](certificate/verification-status.json):
    SHA-256 checksums, precisions, and recorded verification checks.

## Verify the interval

From the root of a writable Linux checkout with
[`uv`](https://docs.astral.sh/uv/) installed, run:

```sh
uv run --frozen python verify.py
```

This checks all SHA-256 digests, recomputes the compression and Laplace
approximation bounds, solves the small resolvent system, intersects and sums
the 670 cell Gram bounds across all 21 batches, evaluates the finite-section
lift and infinite-tail bounds, and reproduces both exact rational endpoints in
`work/verified.json`. A recorded run took 2.65 seconds with peak resident
memory of about 117 MiB.

To verify only file integrity, multi-part archive hashes, and the decimal
representation of the endpoints, run:

```sh
uv run --frozen python verify.py --integrity-only
```

## Optional recomputation of certificate inputs

To recompute the scalar Jacobi quadrature errors and all 670 cell Gram bounds
while using the saved large-product and Laplace-projection enclosures, run:

```sh
uv run --frozen python verify.py --recompute-scalars
```

To reproduce the entire calculation from the exact trial vectors—reassembling
`work/witness.json.gz` (388 MB), reconstructing the Hahn Gaussian rules,
repeating the 6,656-bit matrix-free products and Laplace column projections,
and recomputing every scalar stage—run:

```sh
uv run --frozen python verify.py --full --workers 16
```

Here `--workers` sets the process count (default `1`) and `--bits` changes the
product precision (default `6656`). A successful recomputation produces an
interval contained in $`[L, U]`$.

The completed 267,173-node product and projection calculation recorded in
`certificate/sampled.json` took 6,744.80 seconds (plus 5.06 seconds for the
Laplace projections) on a 16-CPU, 96 GiB cloud allocation, with peak aggregate
proportional set size (PSS) of 71.23 GiB. The complete recomputation code path,
including independent dense-product checks, is tested on a 158-node problem by:

```sh
uv run --frozen python verification/self_test.py
```

A full 267,173-node repeat through `verify.py --full` has not been run; see
[`certificate/verification-status.json`](certificate/verification-status.json)
for the complete summary of inputs and checks.

## Build the paper

With [Tectonic](https://tectonic-typesetting.github.io/) 0.15.0 installed:

```sh
mkdir -p dist
tectonic --outdir dist paper/main.tex
```

The output is `dist/main.pdf`. The
[repository workflow](https://github.com/epicycloids/trefethen-constant/actions/workflows/paper.yml)
verifies the interval and builds the PDF artifact on each run.
