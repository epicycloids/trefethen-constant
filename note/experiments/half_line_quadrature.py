"""Quadrature rule for the half line: the experiment of section 6.

Every sum over a far index (k > n) is replaced by an integral from n + 1/2,
and the integral by a quadrature rule.  The problem is then the norm of the
finite matrix with entries sqrt(w_i w_j) a(c_i, c_j), whose points c are the
integers 1, ..., n (weight one) followed by the nodes of the rule (with its
weights).  The rule is Gauss-Legendre in log x on panels whose endpoints
double.  The script prints the error of that norm against ||A||, for two
sizes of the rule.

Double precision.  Run with: python3 half_line_quadrature.py
"""

import numpy as np

NORM = 1.2742241528212281882      # ||A||, from the published 273 digits
CUTS = (25, 50, 100, 200, 400)
RULES = ((50, 24), (40, 16))      # (panels, nodes per panel)


def a(x, y):
    """The rational function with a(j, k) = a_jk."""
    s = x + y
    return 1.0 / (1 + s * (s - 1) / 2 - y)


def half_line_rule(start, panels, nodes):
    """Nodes and weights on [start, 2^panels * start), Gauss-Legendre in log x."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    width = np.log(2.0)
    xs, ws = [], []
    for p in range(panels):
        y = np.log(start) + (p + (t + 1) / 2) * width
        xs.append(np.exp(y))
        ws.append(w / 2 * width * np.exp(y))
    return np.concatenate(xs), np.concatenate(ws)


def norm_with_rule(n, panels, nodes):
    x, w = half_line_rule(n + 0.5, panels, nodes)
    points = np.concatenate([np.arange(1.0, n + 1), x])
    weights = np.concatenate([np.ones(n), w])
    root = np.sqrt(weights)
    matrix = root[:, None] * a(points[:, None], points[None, :]) * root[None, :]
    return np.linalg.norm(matrix, 2)


def main():
    print("    n   " + "   ".join(f"{p} x {q}: error  n^5 * error" for p, q in RULES))
    for n in CUTS:
        cells = []
        for panels, nodes in RULES:
            error = NORM - norm_with_rule(n, panels, nodes)
            cells.append(f"{error:+.2e}   {n**5 * error:+.2f}     ")
        print(f"{n:5d}   " + "   ".join(cells))


if __name__ == "__main__":
    main()
