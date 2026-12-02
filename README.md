# Ten thousand digits of Trefethen's third constant

Problem 3 of Trefethen's hundred-digit challenge (2002) asks for the norm of
the infinite matrix

```
1     1/2   1/4   1/7  ...
1/3   1/5   1/8   ...
1/6   1/9   ...
1/10  ...
```

whose entry in row `j` and column `k` is `1/(binom(j+k-1, 2) + j)`. The norm is

```
1.27422 41528 21228 18821 23406 39725 07809 94724 ...
```

The published record is 273 digits, from 2004. This repository contains the
first 10,048 decimal places, the programs that certify them, and a note that
explains the method.

## How this was made

The note is by Logan Bell. For the most part its method is due to the AI model
GPT-6.2 Astra, and most of its text was written by Claude Fable 5.2. His own
contribution to the method is very limited. The programs are a collaboration
of GPT-6.2 Astra, Claude Fable 5.2, and Claude Opus 5.5. GPT-6.2 Astra put
together the original code that reached the 10,048 places, as it was
developing the method, and the two Claude models cleaned it up and revised it.
There is no log that says exactly who is responsible for what. The first page
of the note says more. Corrections are welcome as issues.

## The result

The file `digits/enclosure.json` holds two rational numbers, each written with
10,070 decimal places, and the norm lies between them. They differ by
8.5 × 10⁻¹⁰⁰⁵⁰ and agree to 10,048 decimal places. Those places are in
`digits/decimal.txt`. The two files are copies of `enclosure.json` and
`digits.txt` in `certified/records/stage-10030/`, the records of the last
stage of the computation.

## What is here

`note/` is the note, *Ten thousand digits of Trefethen's third constant*
(`note/note.pdf`). Read it first. It begins with the problem and the earlier
methods, develops the method one step at a time, each step from what the one
before leaves missing, and says what is proved and what is not.
`note/summary.pdf` states the method alone in twelve pages, with every object
defined and without the derivations.
`note/experiments/` holds the scripts behind the tables of the note's Sections
4 to 12.

`minimal/` is the method in two hundred lines. `minimal.py` does what Sections
3, 7, 9 and 10 of the note describe, in the simplest arrangement; it computes
50 digits in twelve seconds and 100 in two minutes. `experiments.py` measures
how many digits each truncation parameter buys, and writes its tables to
`minimal/data/`.

`certified/` is the computation that produced the enclosure: the same method
with quadrature panels out to a distant point, a solution of half the
accuracy found by iteration, fast summation, and a bound on every
approximation (Sections 11 to 15 of the note). Its `README.md` explains how
to build and run it. `certified/records/` holds the records of the run: for
each of its twelve stages, which are the twelve steps of Newton's method in
Section 14 of the note, the parameters, the enclosures of the scalar function
and of its slope with every error term, the resulting interval, and the logs.

`digits/` holds the enclosure and what it certifies: the decimal places, the
binary and hexadecimal digits, and the partial quotients of the continued
fraction. A digit or a quotient is listed only if both ends of the enclosure
agree on it and on everything before it.

`statistics/` holds the programs behind the last section of the note: digit
statistics in twelve bases, the continued fraction, integer relations that the
norm provably does not satisfy, and the sum of the ten answers of the
challenge.

## Checking the result

There are four ways to check the digits, in increasing order of effort.

1. Compare with the 273 digits published by Bornemann, Laurie, Wagon and
   Waldvogel, at
   `https://www-m3.ma.tum.de/bornemann/challengebook/Chapter3/sol3_273.txt`.

2. Run the short program. It shares no code with the certified computation.

   ```
   uv sync
   uv run python minimal/minimal.py 100
   ```

3. Run one small certified stage, which takes a few seconds once the two
   native libraries are built (see `certified/README.md`).

   ```
   make -C certified
   uv run python certified/check.py
   ```

4. Rerun the whole chain of stages, from the ten-digit seed `1.2742241528` to
   the final enclosure. The chain is deterministic and reproduces
   `digits/enclosure.json` exactly. It needs about 150 GB of memory, and on
   20 threads it took 11 hours.

   ```
   uv run python certified/chain.py runs/chain --threads 20
   ```

## Rebuilding the derived files

```
uv sync --group analysis
uv run python statistics/expansions.py     # digits/binary.txt, hexadecimal.txt, continued-fraction.txt
uv run python statistics/tests.py          # statistics/results.json
uv run python statistics/relations.py      # statistics/relations.json
uv run python statistics/tau.py            # statistics/tau.txt
uv run python minimal/experiments.py       # minimal/data/*.dat
uv run python note/digit_table.py          # appendix D of the note
tectonic note/note.tex                     # or pdflatex, twice, in note/
tectonic note/summary.tex                  # the summary of the method
```

The scripts in `note/experiments/` print the numbers of the note's tables.
Each says in its first lines which table it belongs to and how to run it, for
example

```
uv run --group analysis python note/experiments/end_corrections.py
```

Most take seconds. The last run of `more_digits.py` needs about 21 GB of
memory and most of an hour on eight threads.

## Requirements

Python 3.12 or later with `python-flint` 0.9.0, as pinned in `pyproject.toml`
and `uv.lock`. The statistics also use `mpmath`, and the scripts in
`note/experiments/` use `mpmath` and `numpy`. The certified computation
needs a C++17 compiler with OpenMP, and the GMP and FLINT libraries.

## What is proved

The proof of the enclosure is computer-assisted. A program evaluates the final
quantities with a bound attached to every approximation, and Appendix C of
the note derives the inequalities it evaluates. Section 15 of the note
explains how the bounds combine, and describes four checks that do not depend
on them.

Two things are taken on trust. The first is that the programs do what the
note says they do. The second is that the libraries they call for integer and
ball arithmetic (GMP, FLINT, and Arb) do what their documentation says.
Appendix C counts the rounding in the fixed-point arithmetic operation by
operation.

The first 5,419 places are also certified by the stage before the last, and
shorter prefixes by the ten stages before that, each at its own sizes. The
places after them rest on the last stage alone.

## License

The note and the other prose are under CC BY 4.0, and the programs and data
under the MIT License. `LICENSE` says which files are which.
