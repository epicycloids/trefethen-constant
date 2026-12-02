"""Central differences for the dropped terms: the experiment of section 7.

The sum over the far indices is written as

    sum_{k > n} f(k) = int_{n+1/2}^inf f(x) dx
                       + sum_{r=1}^{L} gamma_r delta^{2r-1} f(n + 1/2),

where delta is the central difference with step one.  The differences use
the values of f at the integers n - L + 1, ..., n + L, so the formula is a
set of weights on the integers up to n + L, together with the integral.
The integral is done by the quadrature rule of section 6.  The largest
lambda of the resulting eigenvalue problem is compared with ||A||.

Double precision.  Run with: python3 end_corrections.py
"""

from fractions import Fraction
from math import comb, factorial

import numpy as np

NORM = 1.2742241528212281882      # ||A||, from the published 273 digits
CUTS = (25, 50, 100, 200)
DIFFERENCES = (0, 1, 2, 3, 4)
PANELS, NODES = 50, 24


def a(x, y):
    """The rational function with a(j, k) = a_jk."""
    s = x + y
    return 1.0 / (1 + s * (s - 1) / 2 - y)


def gammas(count):
    """Coefficients of 1/(2 asinh(z/2)) - 1/z = sum_r gamma_r z^(2r-1)."""
    # 2 asinh(z/2) / z = sum_i alpha_i z^(2i)
    alpha = [Fraction((-1)**i * factorial(2 * i),
                      16**i * factorial(i)**2 * (2 * i + 1))
             for i in range(count + 1)]
    beta = [Fraction(1)]              # reciprocal power series
    for i in range(1, count + 1):
        beta.append(-sum(alpha[j] * beta[i - j] for j in range(1, i + 1)))
    return beta[1:]


def integer_weights(n, differences):
    """Weights of the integers 1, ..., n + differences."""
    w = [Fraction(1)] * n + [Fraction(0)] * differences
    for r, gamma in enumerate(gammas(differences), start=1):
        for i in range(2 * r):
            # delta^(2r-1) f(n + 1/2) = sum_i (-1)^i C(2r-1, i) f(n + r - i)
            w[n + r - i - 1] += gamma * (-1)**i * comb(2 * r - 1, i)
    return w


def half_line_rule(start, panels, nodes):
    """Gauss-Legendre in log x on panels [start 2^p, start 2^(p+1)]."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    width = np.log(2.0)
    xs, ws = [], []
    for p in range(panels):
        y = np.log(start) + (p + (t + 1) / 2) * width
        xs.append(np.exp(y))
        ws.append(w / 2 * width * np.exp(y))
    return np.concatenate(xs), np.concatenate(ws)


def largest_lambda(points, weights):
    """Largest lambda with  lam u = K W v,  lam v = K^T W u,  K = a(c_j, c_k).

    The weights may be negative.  Each unknown is scaled by the square root
    of the absolute value of its weight, the signs are kept apart, and the
    equation is solved by Newton's method with u_1 = 1.
    """
    size = len(points)
    root, sign = np.sqrt(np.abs(weights)), np.sign(weights)
    K = root[:, None] * a(points[:, None], points[None, :]) * root[None, :]
    Z = np.zeros((size, size))
    M = np.block([[Z, K * sign[None, :]], [K.T * sign[None, :], Z]])
    signs = np.concatenate([sign, sign])[1:]
    lam = 1.27
    for _ in range(60):
        z = np.linalg.solve(lam * np.eye(2 * size - 1) - M[1:, 1:], M[1:, 0])
        g = lam - M[0, 1:] @ z
        if abs(g) < 3e-16:
            break
        lam -= g / (1 + signs @ (z * z))
    return lam


def nu(n, differences, panels=PANELS, nodes=NODES):
    w = np.array([float(x) for x in integer_weights(n, differences)])
    x, wx = half_line_rule(n + 0.5, panels, nodes)
    points = np.concatenate([np.arange(1.0, n + differences + 1), x])
    return largest_lambda(points, np.concatenate([w, wx]))


def main():
    print("gamma:", ", ".join(str(g) for g in gammas(4)))
    print("weights for L = 2 at n - 1, ..., n + 2:",
          ", ".join(str(x) for x in integer_weights(5, 2)[3:]))
    print()
    print("    n  " + "".join(f"     L = {L}" for L in DIFFERENCES))
    for n in CUTS:
        print(f"{n:5d}  " + "".join(f"  {nu(n, L) - NORM:+.1e}"
                                    for L in DIFFERENCES))


if __name__ == "__main__":
    main()
