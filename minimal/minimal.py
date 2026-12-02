"""The method in miniature: the norm of Trefethen's matrix to a hundred digits or so.

    python minimal/minimal.py 50

The matrix has entries a(j, k) = 1/(binom(j+k-1, 2) + j) for j, k = 1, 2, ...
Its norm is the largest eigenvalue of the block operator H = [[0, A], [A^T, 0]].
This program follows Sections 3, 7, 9 and 10 of the note, with names of
its own for the parts.

1. Junction.  The integers 1, ..., C+L are kept, with weights that differ from
   1 or 0 only within L of the junction b = C + 1/2.  The rest of the sum
   becomes an integral over [b, oo).  These are the central differences of
   Section 7 of the note, where C is called n.  See `junction_weights`.
2. Tail.  The half line beyond a cutoff J is eliminated exactly, as in
   Sections 9 and 10.  Its effect on the retained points is a smooth kernel,
   the added term E of the note.  It is computed from the tail factors, the
   coefficients F of the note, which satisfy a triangular recursion.  See
   `kernel_rows`, `tail_factors` and `tail_kernel`.
3. Head.  The norm is the root of a scalar function g, the Schur complement of
   everything but one coordinate (Section 3).  Newton's method finds it in
   stages, with sizes that double from one stage to the next.  See `scalar`
   and `norm`.

By default J = b, so that no quadrature rule is needed.  The note always
puts J beyond the integers that it keeps.  Here the integers between b and
C + L lie beyond J, their ratios x/t exceed 1, and the polynomials in the
ratio are taken on a correspondingly longer interval.  With `panels` > 0
the cutoff moves out to J = 64^panels b, and the interval [b, J), which
the program calls the bridge, carries Gauss-Legendre rules in log x, as in
Sections 6 and 14 of the note.

Nothing here is rigorous.  The arithmetic is ordinary multiprecision with the
error bounds thrown away, and the sizes come from rules of thumb.  The
certified computation is in `certified/`.
"""
import sys
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, comb, log10

from flint import arb, arb_mat, arb_poly, ctx


@dataclass
class Sizes:
    """The truncation parameters of one evaluation of g."""
    C: int           # the junction is b = C + 1/2
    L: int           # number of corrections at the junction
    P: int           # degree of the polynomials in the ratio xi = x/t
    M: int           # order of the expansion in 1/t
    panels: int = 0  # panels of the bridge, each covering a ratio of 64
    nodes: int = 0   # Gauss-Legendre nodes per panel

    @classmethod
    def for_digits(cls, D, panels=0):
        """Sizes that give about D digits, from the rates that `experiments.py` measures."""
        C = ceil(1.4 * D) + 6
        cutoff = (C + 0.5) * 64.0 ** panels
        P = ceil((1.35 if panels else 1.7) * D) + 10
        M = ceil(D / log10(cutoff / 2)) + 2
        return cls(C, C // 2, P, M, panels, ceil(0.8 * D) + 8 if panels else 0)


def entry(x, y):
    """The matrix entry a(x, y) = 1/(binom(x+y-1, 2) + x), for real x and y."""
    return 2 / ((x + y - 1) ** 2 + x - y + 1)


def junction_weights(C, L):
    """Weights w_1, ..., w_{C+L} of the junction rule

        sum_{k >= 1} f(k)  ~  sum_k w_k f(k) + integral of f over [b, oo).

    The sum over k > C equals the integral plus sum_i gamma_i delta^(2i-1) f(b),
    where delta is the central difference and gamma_i is the coefficient of
    zeta^(2i-1) in 1/(2 asinh(zeta/2)) - 1/zeta.  The rule keeps i <= L.
    """
    t = [Fraction(1)]  # 2 asinh(zeta/2)/zeta = sum_k t[k] zeta^(2k)
    for k in range(L):
        t.append(-t[k] * (2 * k + 1) ** 2 / (8 * (k + 1) * (2 * k + 3)))
    gamma = [Fraction(1)]  # its reciprocal, sum_i gamma[i] zeta^(2i)
    for i in range(1, L + 1):
        gamma.append(-sum(t[j] * gamma[i - j] for j in range(1, i + 1)))
    w = [Fraction(int(k <= C)) for k in range(C + L + 1)]
    for i in range(1, L + 1):  # delta^(2i-1) f(b) = sum_j (-1)^j binom(2i-1, j) f(C+i-j)
        for j in range(2 * i):
            w[C + i - j] += gamma[i] * (-1) ** j * comb(2 * i - 1, j)
    return [arb(v.numerator) / v.denominator for v in w[1:]]


def mesh(sizes):
    """The retained points and their weights, and the cutoff J of the tail."""
    points = [arb(k) for k in range(1, sizes.C + sizes.L + 1)]
    weights = junction_weights(sizes.C, sizes.L)
    cutoff = arb(sizes.C) + arb(1) / 2
    if sizes.panels:
        rule = [arb.legendre_p_root(sizes.nodes, k, weight=True) for k in range(sizes.nodes)]
        half = arb(64).log() / 2
        for _ in range(sizes.panels):  # Gauss-Legendre in log x, and dx = x d(log x)
            for node, weight in rule:
                x = (cutoff.log() + half * (1 + node)).exp()
                points.append(x.mid())
                weights.append((x * half * weight).mid())
            cutoff *= 64
    return points, weights, cutoff


def kernel_rows(P, M, widest):
    """Polynomials that stand for the expansion of the kernel in powers of 1/t.

    With x = xi t,  t^2 a(t, x) = sum_m rho_m(xi) t^-m,  where rho_0 = 2/(1+xi)^2
    and (1+xi)^2 rho_m = (1+3xi) rho_{m-1} - 2 rho_{m-2}.  The expansion of
    t^2 a(x, t) is the same with 3+xi in place of 1+3xi.  Row m holds the
    monomial coefficients of the two polynomials of degree P that interpolate
    these functions at the Chebyshev points of [0, widest], the interval of
    ratios that occur.
    """
    nodes = [(widest / 2 * (1 - (arb(2 * i + 1) / (2 * P + 2)).cos_pi())).mid() for i in range(P + 1)]
    multipliers = ([1 + 3 * xi for xi in nodes], [3 + xi for xi in nodes])
    values = []  # values[m][side][i] is rho_m at node i, for a(t, x) (side 0) or a(x, t) (side 1)
    for m in range(M + 1):
        row = []
        for side in range(2):
            if m == 0:
                row.append([2 / (1 + xi) ** 2 for xi in nodes])
                continue
            last = values[m - 1][side]
            older = values[m - 2][side] if m > 1 else [arb(0)] * (P + 1)
            row.append([((c * p - 2 * q) / (1 + xi) ** 2).mid()
                        for xi, c, p, q in zip(nodes, multipliers[side], last, older)])
        values.append(row)

    def coefficients(samples):
        poly = arb_poly.interpolate(nodes, [v.mid() for v in samples], algorithm="newton")
        return [poly[a].mid() for a in range(P + 1)]

    return [[coefficients(samples) for samples in row] for row in values]


def tail_factors(lam, P, M, widest):
    """The tail factors F_0, ..., F_M, as 2x2 matrices of polynomials of degree P.

    When the tail beyond t has been eliminated, the row of the remaining kernel
    at the point t is F(t, x) = t^-2 sum_m F_m(x/t) t^-m, and
        F_m(xi) = K_m(xi) + (1/lam) sum_{i+j=m-1} integral_0^1 th^(m+1) F_i(th)^T F_j(xi th) dth,
    where K_m is the kernel row.  On monomials the integral of th^(m+1) th^a (xi th)^b
    is xi^b / (a + b + m + 2), so the recursion runs on coefficients.  Returns
    F[m][i][j], the list of coefficients of entry (i, j) of F_m.
    """
    rows = kernel_rows(P, M, widest)
    hilbert = arb_mat(P + M + 2, P + 1, [arb(1) / (n + a + 1) for n in range(P + M + 2) for a in range(P + 1)])
    F, moments = [], []
    for m in range(M + 1):
        Fm = [[[arb(0)] * (P + 1), rows[m][0]], [rows[m][1], [arb(0)] * (P + 1)]]
        for i in range(m):
            Fj, moment = F[m - 1 - i], moments[i]
            for r in range(2):
                for c in range(2):
                    for k in range(2):  # entry (r, c) of F_i^T F_j is sum_k F_i[k][r] F_j[k][c]
                        Fm[r][c] = [f + moment[k][r][m + 1 + b] * Fj[k][c][b] / lam
                                    for b, f in enumerate(Fm[r][c])]
        Fm = [[[f.mid() for f in Fm[r][c]] for c in range(2)] for r in range(2)]
        F.append(Fm)
        # moments[m][r][c][n] = sum_a F_m[r][c][a] / (n + a + 1)
        moments.append([[[v.mid() for v in (hilbert * arb_mat(P + 1, 1, Fm[r][c])).entries()]
                         for c in range(2)] for r in range(2)])
    return F


def tail_kernel(lam, J, F, points):
    """The correction (1/lam) integral_J^oo F(t, x)^T F(t, y) dt as a 2N x 2N matrix.

    F(t, x) is a sum of terms F_{i,a} x^a t^-(2+i+a), and the integral over t of
    the product of two such terms is J^-(3+n+n') / (3 + n + n'), with n = i + a
    and n' = j + b.  So the correction is R^T G R / (lam J^3), where G is the
    matrix 1/(n + n' + 3) and row n of R collects the terms with i + a = n.
    """
    M, P, N = len(F) - 1, len(F[0][0][0]) - 1, len(points)
    powers = arb_mat(P + 1, N)  # powers[a, y] = (x_y / J)^a
    for y, x in enumerate(points):
        value = arb(1)
        for a in range(P + 1):
            powers[a, y] = value
            value = (value * x / J).mid()
    gram = arb_mat(P + M + 1, P + M + 1, [arb(1) / (n + k + 3) for n in range(P + M + 1) for k in range(P + M + 1)])
    correction = arb_mat(2 * N, 2 * N)
    for r in range(2):
        R = arb_mat(P + M + 1, 2 * N)
        for c in range(2):
            band = arb_mat(P + M + 1, P + 1)  # band[i + a, a] = J^-i F_i[r][c][a]
            for i in range(M + 1):
                for a in range(P + 1):
                    band[i + a, a] = F[i][r][c][a] / J ** i
            block = band * powers
            for n in range(P + M + 1):
                for y in range(N):
                    R[n, c * N + y] = block[n, y].mid()
        correction += R.transpose() * (gram * R)
    return correction / (lam * J ** 3)


def scalar(lam, sizes):
    """g(lam) for the problem on the retained points.

    The operator is z -> S W z, where S is the kernel matrix plus the tail
    correction and W holds the weights.  With z the vector whose first entry
    is 1 and whose other entries satisfy the other rows of (lam - S W) z = 0,
    g(lam) is the first entry of (lam - S W) z.
    """
    points, weights, J = mesh(sizes)
    N = len(points)
    widest = max(points, key=float) / J
    S = tail_kernel(lam, J, tail_factors(lam, sizes.P, sizes.M, widest), points)
    for i in range(N):
        for j in range(N):
            a = entry(points[i], points[j])
            S[i, N + j] += a  # the block A: u from v
            S[N + j, i] += a  # the block A^T: v from u
    n = 2 * N
    op = arb_mat(n, n, [(int(i == j) * lam - S[i, j] * weights[j % N]).mid() for i in range(n) for j in range(n)])
    rest = arb_mat(n - 1, n - 1, [op[i, j] for i in range(1, n) for j in range(1, n)])
    y = rest.solve(arb_mat(n - 1, 1, [-op[i, 0] for i in range(1, n)]))
    return (op[0, 0] + sum((op[0, j] * y[j - 1, 0] for j in range(1, n)), arb(0))).mid()


def norm(D, panels=0):
    """The norm to about D digits.

    Each stage evaluates g twice at sizes good for d digits, takes the slope
    from the difference, and makes one Newton step; d doubles from stage to stage.
    """
    lam, d = arb("1.27"), 2
    while d < D + 3:
        d = min(2 * d, D + 3)
        ctx.dps = 3 * d + 40  # the monomial basis on ratios beyond 1 costs digits
        sizes = Sizes.for_digits(d, panels)
        step = arb(10) ** (-(d // 2))
        g = scalar(lam, sizes)
        slope = (scalar(lam + step, sizes) - g) / step
        lam = (lam - g / slope).mid()
    return lam


if __name__ == "__main__":
    digits = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    print(norm(digits).str(digits + 1, radius=False))
