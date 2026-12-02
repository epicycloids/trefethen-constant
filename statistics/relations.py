"""Integer relations that the norm does not satisfy.

    python statistics/relations.py

For real numbers x_0, ..., x_n (monomials in the norm and in classical
constants) this program proves statements of the form

    there are no integers c_0, ..., c_n, not all zero, with |c_i| <= H
    and c_0 x_0 + ... + c_n x_n = 0.

The proof is a lattice computation.  Let K = 10^10000 and let r_i be an integer
with |K x_i - r_i| <= E.  The rows (e_i, r_i), where e_i is the i-th unit
vector, span a lattice in Z^(n+2).  A relation with |c_i| <= H gives the lattice
vector (c_0, ..., c_n, sum c_i r_i), whose last entry is sum c_i (r_i - K x_i)
and so is at most (n+1) H E in size; the squared length of the vector is at
most (n+1) H^2 + (n+1)^2 H^2 E^2.  On the other hand every nonzero vector of
a lattice is at least as long as the shortest Gram-Schmidt vector of any of
its bases.  Reducing the basis makes that bound large, and the two bounds
contradict each other for every H below the value reported.

Each x_i is enclosed in ball arithmetic starting from `digits/enclosure.json`,
the reduced basis is checked to span the same lattice as the original one,
and its Gram-Schmidt lengths are bounded below in ball arithmetic.
"""
import json
from itertools import product

from flint import arb, ctx, fmpz_mat

from enclosure import ROOT, endpoints

DIGITS = 10000


def norm_ball():
    """The enclosure of the norm as a ball."""
    lower, upper, scale = endpoints()
    middle = arb(lower + upper) / (2 * scale)
    radius = arb(upper - lower) / (2 * scale)
    return middle + arb(0, radius.upper())


def families():
    """Named lists of (label, value) pairs; the first entry of each list is the constant 1."""
    s, pi = norm_ball(), arb.pi()
    one = arb(1)
    constants = [("pi", pi), ("pi^2", pi ** 2), ("pi^3", pi ** 3), ("log 2", arb(2).log()), ("log 3", arb(3).log()),
                 ("zeta(3)", arb(3).zeta()), ("Catalan", arb.const_catalan()), ("Euler gamma", arb.const_euler()),
                 ("e", one.exp()), ("sqrt 2", arb(2).sqrt()), ("sqrt 3", arb(3).sqrt()), ("sqrt 5", arb(5).sqrt())]
    out = {}
    for degree in (2, 4, 8, 16, 32, 64, 128):
        out[f"powers of the norm up to degree {degree}"] = [(f"s^{i}", s ** i) for i in range(degree + 1)]
    for degree in (4, 8):
        out[f"monomials s^i pi^j with i + j <= {degree}"] = [
            (f"s^{i} pi^{j}", s ** i * pi ** j) for i, j in product(range(degree + 1), repeat=2) if i + j <= degree]
    out["1, s, s^2 and twelve classical constants"] = [("1", one), ("s", s), ("s^2", s ** 2)] + constants
    return out


def gram_schmidt_minimum(basis):
    """A lower bound for the shortest Gram-Schmidt length of the rows of an integer matrix."""
    rows = [[arb(int(basis[i, j])) for j in range(basis.ncols())] for i in range(basis.nrows())]
    orthogonal, squares = [], []
    for row in rows:
        vector = list(row)
        for other, square in zip(orthogonal, squares):
            coefficient = sum((a * b for a, b in zip(row, other)), arb(0)) / square
            vector = [a - coefficient * b for a, b in zip(vector, other)]
        orthogonal.append(vector)
        squares.append(sum((a * a for a in vector), arb(0)))
    # The lower ends are compared as exact numbers.  They can be far larger
    # than any float, and as floats they would all be infinite and equal.
    smallest = squares[0].lower()
    for square in squares[1:]:
        if square.lower() < smallest:
            smallest = square.lower()
    return smallest.sqrt()


def excluded_height(values):
    """log10 of a height H such that no nonzero integer relation with |c_i| <= H exists."""
    n = len(values) - 1
    scale = arb(10) ** DIGITS
    lattice = fmpz_mat(n + 1, n + 2)
    error = arb(0)
    for i, value in enumerate(values):
        scaled = value * scale
        nearest = (scaled.mid() + arb(1) / 2).floor().unique_fmpz()
        lattice[i, i] = 1
        lattice[i, n + 1] = nearest
        error = error.max((scaled - nearest).abs_upper())
    reduced = lattice.lll()
    assert reduced.hnf() == lattice.hnf(), "the reduced basis must span the same lattice"
    size = max(int(reduced[i, j]).bit_length() for i in range(n + 1) for j in range(n + 2))
    working = ctx.prec
    ctx.prec = 8 * size + 512
    try:
        shortest = gram_schmidt_minimum(reduced)
        height = shortest / ((n + 1) + (n + 1) ** 2 * error ** 2).sqrt()
        assert height.rad() < height.mid() / 1000
        return float((height.lower().log() / arb(10).log()).lower())
    finally:
        ctx.prec = working


def main():
    ctx.prec = 34000
    results = {}
    for name, terms in families().items():
        bound = excluded_height([value for _, value in terms])
        results[name] = {"terms": [label for label, _ in terms], "log10_excluded_height": bound}
        print(f"{name}: {len(terms)} terms, no relation with coefficients up to 10^{int(bound)}")
    (ROOT / "statistics" / "relations.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
