"""A two-grid iteration for the linear system: the experiment of section 12.

The system  (lam - Q) z = s  of section 12, with the first unknown fixed at
one and its row left out, is solved without elimination on the fine mesh.
The identity

    (lam - Q)^-1 = 1/lam + Q/lam^2 + (1/lam^2) Q (lam - Q)^-1 Q

puts the inverse where it acts on vectors of the form Q r, which are smooth
functions sampled on the mesh.  There the inverse is taken on a coarse mesh,
and the kernel itself carries vectors between the two meshes.  Each sweep
applies this approximate inverse to the residual.

The fine mesh is the one of section 10 for 62 digits (n = 80, L = 40, four
panels of 26 nodes).  The coarse meshes have n = 20, L = 10 and n = 10,
L = 5, with four panels to the same point J.  The coarse system is small and
is solved by elimination.

Uses python-flint.  Run with: python3 two_grid.py
"""

from flint import arb, arb_mat, ctx, fmpq

from distant_expansion import (added_blocks, factor_rows, factors,
                               kernel_polynomials)
from end_corrections import integer_weights
from more_digits import THREADS

M, P, DIGITS = 22, 90, 65


def mesh(n, differences, panels, nodes, J):
    """Integers with their weights, then panels of equal length in log x."""
    points = [arb(k) for k in range(1, n + differences + 1)]
    weights = [arb(fmpq(w.numerator, w.denominator))
               for w in integer_weights(n, differences)]
    start = (arb(n) + arb(1) / 2).log()
    width = (J.log() - start) / panels
    rule = [arb.legendre_p_root(nodes, k, weight=True) for k in range(nodes)]
    for p in range(panels):
        for t, w in rule:
            x = (start + (p + (t + 1) / 2) * width).exp()
            points.append(x)
            weights.append(w / 2 * width * x)
    return points, weights


def operator(targets, sources, weights, target_rows, source_rows, weight):
    """The matrix that takes (u, v) on the sources to the targets, without
    the row and the column of the first unknown."""
    T, S = len(targets), len(sources)
    one, half = arb(1), arb(1) / 2
    E = added_blocks(target_rows, source_rows, weight)

    def a(x, y):
        return 1 / (one + (x + y) * (x + y - one) * half - y)

    rows = []
    for i in range(T):
        rows.append([E[0][0][i, j] * weights[j] for j in range(S)]
                    + [(a(targets[i], sources[j]) + E[0][1][i, j]) * weights[j]
                       for j in range(S)])
    for i in range(T):
        rows.append([(a(sources[j], targets[i]) + E[1][0][i, j]) * weights[j]
                     for j in range(S)]
                    + [E[1][1][i, j] * weights[j] for j in range(S)])
    full = arb_mat(rows)
    first = arb_mat(2 * T - 1, 1, [rows[a][0] for a in range(1, 2 * T)])
    rest = arb_mat(2 * T - 1, 2 * S - 1,
                   [rows[a][b] for a in range(1, 2 * T)
                    for b in range(1, 2 * S)])
    return rest, first


def largest(vector):
    return max(abs(float(vector[i, 0].mid())) for i in range(vector.nrows()))


def main():
    ctx.threads = THREADS
    ctx.dps = DIGITS + P + 40
    lam = arb("1.2742241528212282")
    J = (arb(80) + arb(1) / 2) * 16
    F = factors(lam, *kernel_polynomials(M, P), M, P)
    fine, fine_weights = mesh(80, 40, 4, 26, J)
    fine_rows, weight = factor_rows(lam, F, J, fine, M, P)
    Qf, s = operator(fine, fine, fine_weights, fine_rows, fine_rows, weight)
    size = Qf.nrows()
    identity = arb_mat(size, size, [int(i == j) for i in range(size)
                                    for j in range(size)])
    exact = (identity * lam - Qf).solve(s)
    print(f"fine mesh: {len(fine)} points, {size} unknowns")
    # the simplest iteration, z <- (s + Q z) / lam, for comparison
    z = arb_mat(size, 1, [0] * size)
    sizes = []
    for _ in range(40):
        z = (s + Qf * z) / lam
        z = arb_mat(size, 1, [z[i, 0].mid() for i in range(size)])
        sizes.append(largest(z - exact))
    print(f"simple iteration: error {sizes[-1]:.1e} after 40 multiplications, "
          f"factor {sizes[-1] / sizes[-2]:.3f} for each")
    for n, differences, nodes in ((20, 10, 9), (10, 5, 5)):
        coarse, coarse_weights = mesh(n, differences, 4, nodes, J)
        coarse_rows, _ = factor_rows(lam, F, J, coarse, M, P)
        Qc, _ = operator(coarse, coarse, coarse_weights, coarse_rows,
                         coarse_rows, weight)
        down, _ = operator(coarse, fine, fine_weights, coarse_rows,
                           fine_rows, weight)
        up, _ = operator(fine, coarse, coarse_weights, fine_rows,
                         coarse_rows, weight)
        small = Qc.nrows()
        unit = arb_mat(small, small, [int(i == j) for i in range(small)
                                      for j in range(small)])
        print(f"coarse mesh: {len(coarse)} points, {small} unknowns")
        print("  sweep   largest residual   largest error")
        y = arb_mat(size, 1, [0] * size)
        r = s
        for sweep in range(1, 9):
            inner = (unit * lam - Qc).solve(down * r)
            y = y + r / lam + (Qf * r) / lam ** 2 + (up * inner) / lam ** 2
            y = arb_mat(size, 1, [y[i, 0].mid() for i in range(size)])
            r = s - (y * lam - Qf * y)
            print(f"  {sweep:5d}      {largest(r):.1e}           "
                  f"{largest(y - exact):.1e}", flush=True)
            if largest(r) < 10.0 ** (-DIGITS):
                break


if __name__ == "__main__":
    main()
