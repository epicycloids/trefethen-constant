"""A solution of half the accuracy is enough: the experiment of section 11.

For the finite problem of section 10 (n = 40, L = 20, four panels, the
kernel K + E), the function whose zero Newton's method seeks is

    g(lam) = lam - (first row applied to the solution of the other rows).

It is also the value of the quadratic form

    q(f) = sum_a w_a f_a (lam f - S W f)_a,        f = (1, z),

at the exact solution z, and q is stationary there.  The script rounds the
exact solution to k significant digits and shows that q then has about 2k.
It also prints the weighted sum of squares R of the residual of the rounded
vector in the rows other than the first.

Uses python-flint.  Run with: python3 half_accuracy.py
"""

from flint import arb, ctx

from distant_expansion import operator_rows, solve_rest
from more_digits import THREADS, points_and_weights

N, DIFFERENCES, PANELS, NODES, M, P = 40, 20, 4, 18, 12, 50
DIGITS = 60


def rounded(x, digits):
    """x rounded to the given number of significant decimal digits."""
    if x == 0:
        return x
    return arb(x.str(digits, radius=False))


def main():
    ctx.threads = THREADS
    ctx.dps = DIGITS + P + 40
    points, weights = points_and_weights(N, DIFFERENCES, PANELS, NODES)
    J = (arb(N) + arb(1) / 2) * 2 ** PANELS
    lam = arb("1.2742241528212282")          # sixteen digits of the norm
    rows = operator_rows(points, weights, J, M, P, lam)
    both = list(weights) + list(weights)
    size = len(rows)
    exact = solve_rest(rows, lam)
    g = lam - rows[0][0] - sum((rows[0][b] * exact[b - 1]
                                for b in range(1, size)), arb(0))
    print(f"g(lam) = {float(g.mid()):+.6e} at lam = 1.2742241528212282")
    print("digits kept   |q - g|     R")
    for kept in (4, 8, 12, 16, 20, 24):
        f = [arb(1)] + [rounded(x, kept) for x in exact]
        residual = [lam * f[a] - sum((rows[a][b] * f[b] for b in range(size)),
                                     arb(0)) for a in range(size)]
        q = sum((both[a] * f[a] * residual[a] for a in range(size)), arb(0))
        R = sum((abs(both[a]) * residual[a] ** 2 for a in range(1, size)),
                arb(0))
        print(f"{kept:6d}       {abs(float((q - g).mid())):.1e}   "
              f"{float(R.mid()):.1e}", flush=True)


if __name__ == "__main__":
    main()
