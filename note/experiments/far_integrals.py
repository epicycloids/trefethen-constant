"""First term of the series with integrals: the experiment of section 5.

The first term of the correction, H12 H21 / lam, has the entries
    sum_{k > n} a(i, k) a(j, k)   and   sum_{k > n} a(k, i) a(k, j).
Here the sums are replaced by integrals from n + 1/2 to infinity, and the
root of g for the matrix H11 + H12 H21 / lam is compared with ||A||.  For
the smaller n the sums are also computed directly, to show what the
replacement by integrals changes.

Double precision.  Run with: python3 far_integrals.py
"""

import numpy as np

NORM = 1.2742241528212281882      # ||A||, from the published 273 digits
CUTS = (25, 50, 100, 200, 400, 800, 1600)
DIRECT_UP_TO = 200                # compute the sums directly for n up to this
LAST_TERM = 100000                # direct sums run to this index


def a(x, y):
    """The rational function with a(j, k) = a_jk."""
    s = x + y
    return 1.0 / (1 + s * (s - 1) / 2 - y)


def root_of_g(matrix_at):
    """Root of g for the finite matrix S(lam) = matrix_at(lam), with u_1 = 1.

    The slope used is 1 + |x|^2, which leaves out the dependence of S on lam;
    the iteration is then slower than Newton's method and has the same limit.
    """
    lam = 1.27
    for _ in range(60):
        S = matrix_at(lam)
        x = np.linalg.solve(lam * np.eye(len(S) - 1) - S[1:, 1:], S[1:, 0])
        g = lam - S[0, 0] - S[0, 1:] @ x
        if abs(g) < 3e-16:
            break
        lam -= g / (1 + x @ x)
    return lam


def integrals(n, start, nodes=40):
    """Matrices of int_start^inf a(i,x) a(j,x) dx and int a(x,i) a(x,j) dx.

    Gauss-Legendre quadrature in the variable t = start / x on (0, 1].
    """
    t, w = np.polynomial.legendre.leggauss(nodes)
    t, w = (t + 1) / 2, w / 2
    x, wx = start / t, w * start / t**2
    i = np.arange(1, n + 1)[:, None]
    rows, cols = a(i, x[None, :]), a(x[None, :], i)
    return (rows * wx) @ rows.T, (cols * wx) @ cols.T


def sums(n):
    """The same two matrices with the sums over k > n computed directly."""
    i = np.arange(1, n + 1)[:, None]
    k = np.arange(n + 1, LAST_TERM + 1)[None, :]
    rows, cols = a(i, k), a(k, i)
    tail_rows, tail_cols = integrals(n, LAST_TERM + 0.5)
    return rows @ rows.T + tail_rows, cols @ cols.T + tail_cols


def main():
    print("    n   section    one term   n^4 * error   sums to integrals")
    for n in CUTS:
        i = np.arange(1, n + 1)
        A11 = a(i[:, None], i[None, :])
        Z = np.zeros((n, n))
        H11 = np.block([[Z, A11], [A11.T, Z]])

        def root(P, Q):
            term = np.block([[P, Z], [Z, Q]])
            return root_of_g(lambda lam: H11 + term / lam)

        with_integrals = root(*integrals(n, n + 0.5))
        line = (f"{n:5d}   {NORM - np.linalg.norm(A11, 2):.1e}    "
                f"{NORM - with_integrals:.1e}    {n**4 * (NORM - with_integrals):.2f}")
        if n <= DIRECT_UP_TO:
            line += f"          {with_integrals - root(*sums(n)):.1e}"
        print(line)


if __name__ == "__main__":
    main()
