"""Beyond double precision with the quadrature rule: experiments of section 8.

The eigenvalue problem of section 7 (integers up to n + L with the weights
of the central differences, and the integral over the half line beyond
n + 1/2) is solved in multiple precision.  The integral is done by the rule
of section 6: Gauss-Legendre in log x on panels whose endpoints double.

Eliminating u from

    lam u = K W v,    lam v = K^T W u,    K = a(c_i, c_j),  W = diag(weights),

gives  B u = lam^2 u  with  B = K W K^T W,  and lam^2 is found by Newton's
method on the equation that is left over when u_1 = 1 and all rows but the
first are solved.

Three experiments:
  panels   error against the number of panels, with nodes to spare
  nodes    error against the nodes on each panel, with panels to spare
  runs     n, L, panels and nodes chosen for a number of digits

Uses python-flint (ball arithmetic).  Run with: python3 more_digits.py
The last line of "runs" takes about an hour on eight threads.  Pass the
names of the experiments to run only some of them.
"""

import sys
import time
from math import log10
from pathlib import Path

from flint import arb, arb_mat, ctx, fmpq

from end_corrections import integer_weights

THREADS = 8
GUARD = 15                        # extra decimal digits carried
NORM = (Path(__file__).resolve().parents[2] / "digits" / "decimal.txt"
        ).read_text().strip()     # ||A|| to 10,048 digits


def points_and_weights(n, differences, panels, nodes):
    """Integers 1..n+L with their weights, then the nodes with theirs."""
    points = [arb(k) for k in range(1, n + differences + 1)]
    weights = [arb(fmpq(w.numerator, w.denominator))
               for w in integer_weights(n, differences)]
    log_start = (arb(n) + arb(1) / 2).log()
    width = arb(2).log()
    rule = [arb.legendre_p_root(nodes, k, weight=True) for k in range(nodes)]
    for p in range(panels):
        for t, w in rule:
            x = (log_start + (p + (t + 1) / 2) * width).exp()
            points.append(x)
            weights.append(w / 2 * width * x)
    return points, weights


def largest_lambda(points, weights, digits, uncoupled_from=None):
    """Largest lambda of the weighted problem, to the given number of digits.

    If uncoupled_from is given, the points from that index on are not
    coupled to one another: the entries of K between two of them are zero.
    """
    size = len(points)
    if uncoupled_from is None:
        uncoupled_from = size
    ctx.dps = digits + GUARD
    one, half = arb(1), arb(1) / 2
    K = []
    for i, x in enumerate(points):
        row = []
        for j, y in enumerate(points):
            if i >= uncoupled_from and j >= uncoupled_from:
                row.append(arb(0))
                continue
            s = x + y
            row.append(1 / (one + s * (s - one) * half - y))
        K.append(row)
    KW = arb_mat([[K[i][j] * weights[j] for j in range(size)]
                  for i in range(size)])
    KtW = arb_mat([[K[j][i] * weights[j] for j in range(size)]
                   for i in range(size)])
    B = KW * KtW
    B_rest = arb_mat([[B[i, j] for j in range(1, size)]
                      for i in range(1, size)])
    column = arb_mat([[B[i, 0]] for i in range(1, size)])
    row = [B[0, j] for j in range(1, size)]
    identity = arb_mat(size - 1, size - 1,
                       [int(i == j) for i in range(size - 1)
                        for j in range(size - 1)])

    mu = arb("1.2742241528212282") ** 2
    full = digits + GUARD
    correct = 14                  # digits of mu believed correct
    while True:
        # each Newton step is taken with only the digits it can deliver
        ctx.dps = min(full, 2 * correct + GUARD)
        mu = arb(mu.mid())
        z = (identity * mu - B_rest).solve(column)
        G = mu - B[0, 0]
        slope = arb(1)
        for j in range(size - 1):
            G -= row[j] * z[j, 0]
            slope += weights[j + 1] * z[j, 0] ** 2
        step = G / slope
        mu = mu - step
        size_of_step = abs(float(step.mid()))
        gained = -log10(size_of_step) if size_of_step > 0 else full
        if ctx.dps == full and 2 * gained >= digits + 3:
            break
        correct = max(correct + 1, int(min(2 * gained - 1, ctx.dps - 5)))
    ctx.dps = full
    return arb(mu.mid()).sqrt()


def run(n, differences, panels, nodes, digits):
    started = time.time()
    ctx.dps = digits + GUARD
    points, weights = points_and_weights(n, differences, panels, nodes)
    lam = largest_lambda(points, weights, digits)
    error = lam - arb(NORM[:digits + 2 * GUARD + 2])
    return error.mid(), len(points), time.time() - started


def show(n, differences, panels, nodes, digits):
    error, size, seconds = run(n, differences, panels, nodes, digits)
    print(f"  n = {n:3d}  L = {differences:3d}  panels = {panels:3d}  "
          f"nodes on each = {nodes:2d}  nodes = {panels * nodes:5d}  "
          f"points = {size:5d}  error = {float(error):+.1e}  "
          f"{seconds:7.1f} s", flush=True)


def main():
    ctx.threads = THREADS
    wanted = sys.argv[1:] or ["panels", "nodes", "runs"]
    if "panels" in wanted:
        print("error against the number of panels (n = 40, L = 20)")
        for panels in (8, 16, 24, 32, 40):
            show(40, 20, panels, 18, 35)
    if "nodes" in wanted:
        print("error against the nodes on each panel (n = 40, L = 20)")
        for nodes in (4, 6, 8, 10, 12, 14):
            show(40, 20, 40, nodes, 35)
    if "runs" in wanted:
        print("runs for a number of digits")
        for n, panels, nodes, digits in ((20, 20, 9, 20), (40, 37, 15, 35),
                                         (60, 55, 21, 50), (80, 72, 26, 65),
                                         (120, 107, 38, 97)):
            show(n, n // 2, panels, nodes, digits)


if __name__ == "__main__":
    main()
