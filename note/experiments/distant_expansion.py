"""The half line beyond J by an expansion in powers of 1/t: section 10.

The row F(t, x) of section 9 is sought in the form

    F(t, x) = t^-2 sum_{m=0}^{M} F_m(x / t) t^-m,

where each F_m is a 2 x 2 matrix of polynomials of degree P in the ratio
x / t.  The F_m follow from a recursion whose only input is the expansion of
the kernel, t^2 K(t, xi t) = sum_m K_m(xi) t^-m, with each K_m replaced by
the polynomial that interpolates it at Chebyshev points of [0, 1].  The term
that the elimination adds to the kernel is then

    E(x, y) = (1 / lam) int_J^inf F(t, x)^T F(t, y) dt,

a polynomial in x / J and y / J, and the quadrature rule of section 6 covers
only the interval from n + 1/2 to J = 2^panels (n + 1/2).

Experiments:
  terms    error against the number M of terms
  degree   error against the degree P
  runs     the runs of section 8 again, with four panels

Uses python-flint.  Run with: python3 distant_expansion.py
"""

import sys
import time

from flint import arb, arb_mat, ctx

from more_digits import GUARD, NORM, THREADS, points_and_weights


def kernel_polynomials(M, P):
    """Monomial coefficients of the interpolants of rho_m and rho~_m.

    t^2 a(t, xi t) = sum_m rho_m(xi) t^-m  and  t^2 a(xi t, t) likewise with
    rho~_m, where
        rho_0 = 2 / (1 + xi)^2,
        (1 + xi)^2 rho_m = (1 + 3 xi) rho_{m-1} - 2 rho_{m-2},
    and rho~ has 3 + xi in place of 1 + 3 xi.
    """
    nodes = [(1 + (arb(2 * c + 1) / (2 * P + 2)).cos_pi()) / 2
             for c in range(P + 1)]
    tables = []
    for slope, constant in ((3, 1), (1, 3)):
        before = [arb(0)] * (P + 1)
        last = [2 / (1 + xi) ** 2 for xi in nodes]
        table = [last]
        for _ in range(M):
            new = [((constant + slope * xi) * p - 2 * q) / (1 + xi) ** 2
                   for xi, p, q in zip(nodes, last, before)]
            table.append(new)
            before, last = last, new
        tables.append(table)
    vandermonde = arb_mat(P + 1, P + 1,
                          [xi ** a for xi in nodes for a in range(P + 1)])
    values = arb_mat(P + 1, 2 * (M + 1),
                     [tables[w][m][c] for c in range(P + 1)
                      for w in (0, 1) for m in range(M + 1)])
    coefficients = vandermonde.solve(values)
    rho = [[coefficients[b, m] for b in range(P + 1)] for m in range(M + 1)]
    rho_t = [[coefficients[b, M + 1 + m] for b in range(P + 1)]
             for m in range(M + 1)]
    return rho, rho_t


def factors(lam, rho, rho_t, M, P):
    """Coefficients F[m][r][c][beta] of the polynomials F_m.

    F_m(xi) = K_m(xi) + (1 / lam) sum_{i+j=m-1} int_0^1 theta^(m+1)
              F_i(theta)^T F_j(xi theta) d theta,
    which on coefficients reads
    F_{m,beta} = K_{m,beta} + (1 / lam) sum_{i+j=m-1}
                 (sum_alpha F_{i,alpha} / (alpha + beta + m + 2))^T F_{j,beta}.
    """
    F = []
    for m in range(M + 1):
        new = [[[arb(0)] * (P + 1), list(rho[m])],
               [list(rho_t[m]), [arb(0)] * (P + 1)]]
        if m >= 1:
            hilbert = arb_mat(P + 1, P + 1,
                              [arb(1) / (a + b + m + 2)
                               for b in range(P + 1) for a in range(P + 1)])
            earlier = arb_mat(P + 1, 4 * m,
                              [F[i][r][c][a] for a in range(P + 1)
                               for i in range(m)
                               for r in (0, 1) for c in (0, 1)])
            moments = hilbert * earlier
            for i in range(m):
                j = m - 1 - i
                for b in range(P + 1):
                    for r in (0, 1):
                        for c in (0, 1):
                            new[r][c][b] += (
                                moments[b, 4 * i + r] * F[j][0][c][b]
                                + moments[b, 4 * i + 2 + r] * F[j][1][c][b]
                            ) / lam
        F.append(new)
    return F


def factor_rows(lam, F, J, points, M, P):
    """Values of F(t_q, x) at the nodes t_q of a rule in s = J / t.

    Returns rows[r][c], a Q x N matrix whose entry (q, x) is the entry
    (r, c) of F(t_q, x), and the weights of the rule divided by lam.  With
    Q = P + M + 2 nodes the rule integrates F^T F over t exactly.
    """
    N = len(points)
    Q = P + M + 2
    rule = [arb.legendre_p_root(Q, k, weight=True) for k in range(Q)]
    s = [(x + 1) / 2 for x, _ in rule]
    weight = [w / 2 * J / sq ** 2 / lam for (_, w), sq in zip(rule, s)]
    powers = arb_mat(Q, M + 1, [(sq / J) ** i for sq in s
                                for i in range(M + 1)])
    monomials = arb_mat(P + 1, N, [(x / J) ** a for a in range(P + 1)
                                   for x in points])
    rows = [[None, None], [None, None]]
    for r in (0, 1):
        for c in (0, 1):
            coefficients = arb_mat(M + 1, P + 1,
                                   [F[i][r][c][a] for i in range(M + 1)
                                    for a in range(P + 1)])
            in_ratio = powers * coefficients
            in_ratio = arb_mat(Q, P + 1,
                               [in_ratio[q, a] * s[q] ** (a + 2) / J ** 2
                                for q in range(Q) for a in range(P + 1)])
            rows[r][c] = in_ratio * monomials
    return rows, weight


def added_blocks(target_rows, source_rows, weight):
    """The four blocks E[c][c'] between target points and source points."""
    Q = len(weight)
    T, S = target_rows[0][0].ncols(), source_rows[0][0].ncols()
    E = [[None, None], [None, None]]
    for c in (0, 1):
        for d in (0, 1):
            total = None
            for r in (0, 1):
                left = arb_mat(T, Q, [target_rows[r][c][q, x] * weight[q]
                                      for x in range(T) for q in range(Q)])
                term = left * source_rows[r][d]
                total = term if total is None else total + term
            E[c][d] = total
    return E


def added_term(lam, F, J, points, M, P):
    """The four N x N blocks E[c][c'] of the term that the elimination adds.

    The integral over t is done exactly by a Gauss-Legendre rule in the
    variable s = J / t, in which the integrand is a polynomial.
    """
    rows, weight = factor_rows(lam, F, J, points, M, P)
    return added_blocks(rows, rows, weight)


def operator_rows(points, weights, J, M, P, lam, kernel=None):
    """Rows of the matrix that maps (u, v) at the points to the right sides.

    The entry in row a and column b is the kernel K + E between the two
    unknowns, times the weight of the point of column b.  M = -1 leaves E
    out.  The unknowns are ordered as all values of u, then all values of v.
    """
    N = len(points)
    one, half = arb(1), arb(1) / 2
    A = [[1 / (one + (x + y) * (x + y - one) * half - y) for y in points]
         for x in points]
    if M < 0:
        zero = [arb(0)] * N
        return ([zero + [A[i][j] * weights[j] for j in range(N)]
                 for i in range(N)]
                + [[A[j][i] * weights[j] for j in range(N)] + zero
                   for i in range(N)])
    rho, rho_t = kernel if kernel else kernel_polynomials(M, P)
    E = added_term(lam, factors(lam, rho, rho_t, M, P), J, points, M, P)
    rows = []
    for i in range(N):
        rows.append([E[0][0][i, j] * weights[j] for j in range(N)]
                    + [(A[i][j] + E[0][1][i, j]) * weights[j]
                       for j in range(N)])
    for i in range(N):
        rows.append([(A[j][i] + E[1][0][i, j]) * weights[j]
                     for j in range(N)]
                    + [E[1][1][i, j] * weights[j] for j in range(N)])
    return rows


def solve_rest(rows, lam):
    """Solve every row but the first, with the first unknown equal to one."""
    size = len(rows)
    system = arb_mat(size - 1, size - 1,
                     [(lam if a == b else 0) - rows[a][b]
                      for a in range(1, size) for b in range(1, size)])
    column = arb_mat(size - 1, 1, [rows[a][0] for a in range(1, size)])
    z = system.solve(column)
    return [z[b, 0] for b in range(size - 1)]


def largest_lambda(points, weights, J, M, P, digits, extra):
    """Largest real lambda with the kernel K + E on the points up to J.

    M = -1 means that the part beyond J is ignored.  The kernel depends on
    lambda, weakly, and the slope used in Newton's method leaves that out,
    so the iteration converges linearly, by many digits in each step.
    """
    ctx.dps = digits + GUARD + extra
    kernel = kernel_polynomials(M, P) if M >= 0 else None
    both = list(weights) + list(weights)
    lam = arb("1.2742241528212282")
    for _ in range(60):
        lam = arb(lam.mid())
        rows = operator_rows(points, weights, J, M, P, lam, kernel)
        z = solve_rest(rows, lam)
        g = lam - rows[0][0]
        slope = arb(1)
        for b in range(1, len(rows)):
            g -= rows[0][b] * z[b - 1]
            slope += both[b] * z[b - 1] ** 2
        step = g / slope
        lam = lam - step
        if abs(float(step.mid())) < 10.0 ** (-digits - 3):
            break
    return lam


def run(n, differences, panels, nodes, M, P, digits, extra=None):
    started = time.time()
    if extra is None:
        extra = max(P, 0) + 20
    ctx.dps = digits + GUARD + extra
    points, weights = points_and_weights(n, differences, panels, nodes)
    J = (arb(n) + arb(1) / 2) * 2 ** panels
    lam = largest_lambda(points, weights, J, M, P, digits, extra)
    error = lam - arb(NORM[:digits + 2 * GUARD + extra])
    return (float(error.mid()), float(lam.rad()), len(points),
            time.time() - started)


def show(n, differences, panels, nodes, M, P, digits):
    error, radius, size, seconds = run(n, differences, panels, nodes, M, P,
                                       digits)
    print(f"  n = {n:3d}  L = {differences:3d}  panels = {panels:2d}  "
          f"nodes on each = {nodes:2d}  M = {M:3d}  P = {P:3d}  "
          f"points = {size:4d}  error = {error:+.1e}  "
          f"(ball radius {radius:.0e})  {seconds:6.1f} s", flush=True)


def main():
    ctx.threads = THREADS
    wanted = sys.argv[1:] or ["terms", "degree", "runs"]
    if "terms" in wanted:
        print("error against the number of terms (n = 40, L = 20, 4 panels)")
        for M in (-1, 0, 1, 2, 3, 4, 6, 8, 10, 12):
            show(40, 20, 4, 18, M, 60, 35)
    if "degree" in wanted:
        print("error against the degree (n = 40, L = 20, 4 panels, M = 12)")
        for P in (5, 10, 15, 20, 25, 30, 35, 40, 50):
            show(40, 20, 4, 18, 12, P, 35)
    if "runs" in wanted:
        print("runs with four panels")
        for n, nodes, M, P, digits in ((40, 15, 12, 50, 35),
                                       (80, 26, 22, 90, 65),
                                       (120, 38, 32, 130, 97)):
            show(n, n // 2, 4, nodes, M, P, digits)


if __name__ == "__main__":
    main()
