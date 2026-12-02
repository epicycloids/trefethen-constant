# The certified computation

This directory holds the programs that enclose the norm of Trefethen's matrix
between two rational numbers. The digits common to the two endpoints are
digits of the norm.

The computation is a chain of stages. A stage starts from a decimal seed for
the norm, encloses a scalar function `g` and its derivative at the seed, and
takes one interval Newton step. A seed correct to `s` places yields about
`2s - 3` certified places.

The note, `note/note.pdf`, explains the method. Its Sections 11 to 15 describe
what these programs do, and its Appendix C derives the inequalities they
evaluate.

## Vocabulary

The programs have their own names for the objects of the note. This table
says what each name stands for there.

| In the programs | In the note |
|---|---|
| *junction* `C` | the integer `n`; the sum over the integers beyond it becomes an integral from `n + 1/2` (Section 7) |
| *corrections* `L` | the number `L` of central differences, which change the weights of the integers within `L` of `n` (Section 7) |
| *cutoff* `J`, *tail* | the point `J` and the half line beyond it, which is eliminated (Section 9) |
| *bridge*, *panels*, *panel rule* | the interval from `n + 1/2` to `J`, its panels, and the quadrature rule on each (Sections 6 and 14) |
| *mesh*, *nodes* | the points `x_i` with their weights `w_i`: the integers up to `n + L` and the nodes of the panels (Section 11) |
| *kernel rows* | the functions `ρ_m` and the polynomials that interpolate them (Section 10) |
| *defect* | the amount by which those polynomials fail their recursion (Appendix C) |
| *tail factors* | the coefficients `F_{m,β}` (Section 10) |
| *response* of the tail | the added term `E` applied to a vector (Section 13) |
| *head product* | the product `G W f` of the matrix with a vector: the kernel sums plus the response of the tail (Sections 11 and 13) |
| *far series* | the series for sources in distant octaves (Section 13) |
| *band* | an octave `[2^g, 2^(g+1))` of points |
| *pinned* coordinate | the first unknown `u_1`, which is set to one (Section 3) |
| *left*, *right* | the two components `u` and `v` of a vector |
| *trial vector* | the vector `z`, which satisfies the equations to half the digits (Sections 11 and 12) |
| *stage* | one step of Newton's method with its own sizes (Section 14) |
| *seed*, *shift* | the starting value of a step, and that value rounded to a dyadic rational, `λ₀` (Section 15) |

## Build

The arithmetic on long integers is in two small C++ libraries. They need a
C++17 compiler with OpenMP, GMP, and FLINT.

```
make
```

If GMP and FLINT live in a private prefix:

```
make CPPFLAGS=-I$PREFIX/include LDFLAGS="-L$PREFIX/lib -Wl,-rpath,$PREFIX/lib"
```

The Python programs need Python 3.12 or later and `python-flint` 0.9.0, as
listed in `pyproject.toml` at the top of the repository.

## Quick check

```
python check.py
```

runs one small stage from a sixty-place seed and compares the result with the
known digits. It certifies 117 places and takes a few seconds.

## One stage

```
python stage.py runs/demo --digits 300 --seed 1.2742241528212281882123406397250780994724694566385039177038103174979396767267660606818952168758558777498011044337133214078133710703487320368968467718356086006229708295741562432582
```

creates the stage directory `runs/demo`, chooses sizes by rule of thumb, runs
the steps, and leaves the certified digits in `runs/demo/digits.txt`. The
stage aims for `--digits` places and needs a seed correct to a little more
than half as many. Rerunning the command resumes an interrupted stage.

## The chain

```
python chain.py runs/chain --threads 20
```

runs twelve stages, from the ten-place seed `1.2742241528` to the final
enclosure. `--last 1030` stops after the stage that requests 1030 places.

| requested places | seed places |
|---:|---:|
| 14 | 10 |
| 22 | 14 |
| 38 | 22 |
| 70 | 38 |
| 134 | 70 |
| 262 | 134 |
| 518 | 262 |
| 1030 | 518 |
| 2054 | 1030 |
| 2800 | 2054 |
| 5400 | 2800 |
| 10030 | 5419 |

Each seed is the certified output of the stage before it, cut to the listed
number of places. The first nine stages request `2s - 6` places from a seed of
`s` places, and the last three are sized to end at 10,030. Certified digits
are digits of the norm, so every seed is a prefix of the same number and the
chain is a fixed sequence of computations.
The stages through 1030 places take two minutes in all, and the next three
1.6 hours. The last stage took 9.5 hours on 20 threads, about 120 CPU-hours,
and at most 142 GB of memory; Section 14 of the note says where the time
goes.

The number of threads affects the running time only. The native libraries
add integers, and integer sums do not depend on the order of their terms, so
the records do not depend on it.

## Files

The Python programs are small and are meant to be read in this order.

- `plan.py`: the parameters of a stage, the sizes derived from them, and the
  names of its files.
- `mesh.py`: the junction weights, the panel rule of the bridge, and the
  assembled mesh.
- `kernel_rows.py`: the polynomial kernel rows, the audit of their defect, and
  their storage.
- `tail.py`: the tail factors, assembled from kernel rows, and the response of
  the tail.
- `head.py`: the product of the mesh operator with a vector.
- `trial.py`: the trial vector, by a two-grid iteration on a hierarchy of
  meshes.
- `value.py`: the enclosure of `g` at the seed.
- `slope.py`: the enclosure of `g'` at the seed.
- `newton.py`: the interval Newton step, in rational arithmetic.
- `stage.py` and `chain.py`: the drivers for one stage and for the chain.
- `check.py`: the quick check.
- `fixedpoint.py`: the fixed-point format shared with the native libraries.
- `native/tail_factors.cpp`: assembly of the tail factors and their response,
  in integer arithmetic.
- `native/head_product.cpp`: the kernel sums over the mesh, in integer
  arithmetic.

## What a stage leaves behind

A stage directory contains the following.

- `stage.json`: the parameters, namely the requested places, the junction
  `C`, the corrections `L`, the number of panels, the digits of the trial
  vector and of the slope, and the seed.
- `panel-rule.gz`: the nodes of the panel rule and an enclosing interval for
  each weight.
- `kernel-rows/` and `slope-kernel-rows/`: the audited kernel rows and the
  bound on their defect.
- `factors/` and `slope-factors/`: the assembled tail factors, one file per
  order.
- `trial.gz`: the trial vector.
- `value.json`: the enclosure of `g` and the terms of its error bound.
- `slope.json`: the enclosure of `g'`.
- `enclosure.json`: the two decimal endpoints of the enclosure of the norm.
- `digits.txt`: the digits common to the two endpoints.
- `logs/`: the output of each step.

Only `value.json`, `slope.json` and the arithmetic of `newton.py` enter the
result. The trial vector may come from anywhere: `value.py` and `slope.py`
bound whatever vector they are given.

`records/` holds these files for each stage of the chain that produced
`digits/enclosure.json`, without the large ones: of the panel rule, the
trial vector, and the stored rows and factors it keeps only the manifests,
which carry SHA-256 digests, and `checksums.txt`, which gives the digests of
the uncompressed panel rule and trial vector. A rerun can be compared with
them file by file.

### The value record

`value_lower_dyadic` and `value_upper_dyadic` enclose `g` at `shift_dyadic`,
each as a pair (mantissa, binary exponent). `decimal_lower` and
`decimal_upper` enclose the norm before the Newton step. The entries of
`bounds` are balls printed to 14 digits:

- `junction_error`: replacing the lattice beyond the junction by Lebesgue
  measure with `L` corrections. The note writes this bound as `ε_diff`.
- `bridge_error`: the panel rule on the bridge. The note writes this bound
  as `ε_rule`.
- `row_defect`: the defect of the stored kernel rows in their recurrence.
- `factor_roundoff`: fixed-point assembly of the tail factors.
- `order_remainder`: truncating the expansion in `J/t` at order `M`.
- `factor_coefficient_bound`: a bound on the sum of the absolute coefficients
  of the factors.
- `far_series_error`: truncating the far series of the head product.
- `tail_roundoff`: fixed-point evaluation of the tail's response.
- `row_error`: the total error of one computed entry of `S W z`.
- `squared_residual`: the squared weighted residual of the trial vector in
  the rows other than the pinned one.
- `quadratic_form`: the quadratic form of the trial vector.
- `value`: the enclosure of `g`.
- `radius`: an upper bound for the absolute value of `g`.

`direct_rows` reports the comparison of the fast kernel sums with direct
summation at five nodes.

### The slope record

`slope_lower_dyadic` and `slope_upper_dyadic` enclose `g'` at the same shift.
`tail_norm_squared` is the part contributed by the eliminated tail. The
entries of `bounds` are the errors of the differentiated factors, of the
fixed-point moments, of using the trial vector in place of the exact
solution, and of the junction and bridge.

### The enclosure record

`decimal_lower` and `decimal_upper` are the endpoints, with
`common_decimal_places` digits in common after the decimal point.
`width_numerator` is their difference in units of `10^-decimal_scale`.
`slope_lower` and `slope_upper` bound `g'` over the interval of the Newton
step.

## Analytic inputs

The programs evaluate inequalities in ball arithmetic, but the inequalities
themselves come from analysis. Section 15 of the note explains how they
combine and Appendix C derives them, including the allowances for rounding
in the integer arithmetic. The constants that enter are:

- in `value.py`: the Hilbert-Schmidt bound and its three checked hypotheses;
  the constant 20000 and the Beta integral in the junction term; the strip
  half-width 2.3 and the constants 6 and 24 in the bridge term; the
  constants 16, 6 and 25/4 in the factor errors; the ratio .201 and the
  constants 16, 30, 150 and 5 in the head product; the factor 4 on the squared
  residual; and `g' >= 1`;
- in `slope.py`: the constants 64, 500 and 100 in the part on the tail and 4,
  33 and 200 in the part on the mesh;
- in `newton.py`: the bound 100 on the second derivative of `g`;
- in `native/head_product.cpp`: the table in `row_degree` that shortens the
  far series for rows where it converges faster than at ratio .201.
