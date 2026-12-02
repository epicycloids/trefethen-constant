"""One-sided differences against central ones: the comparison of section 7.

The derivatives at n + 1/2 in the Euler-Maclaurin formula can be replaced by
backward differences of the values at n, n - 1, n - 2, ..., which use no
integers beyond n.  With differences up to a given order the formula is

    sum_{k > n} f(k) ~ int_{n+1/2}^inf f(x) dx + sum_{r=1}^{order} c_r nabla^r f(n),

where the c_r are the coefficients of

    1/beta - 1/(sqrt(1 + beta) log(1 + beta)) = sum_r c_r (-beta)^r,

found as in section 7 from f(x) = exp(-s x), with beta = exp(s) - 1.
Both formulas are tested on the sum of the first row of A, with the same
number of integers in each.

Arithmetic of 400 digits.  Run with: python3 one_sided_test.py
"""

from fractions import Fraction
from math import comb

import mpmath as mp

from end_corrections import integer_weights

INTEGERS = (60, 120, 240)

mp.mp.dps = 400
ROOT7 = mp.sqrt(7)
EXACT = 2 * mp.pi / ROOT7 * mp.tanh(mp.pi * ROOT7 / 2)


def backward_coefficients(order):
    """c_0, ..., c_order of the series above, as exact fractions."""
    size = order + 2
    # (1 + beta)^(-1/2) and beta / log(1 + beta) as power series in beta
    root, c = [], Fraction(1)
    for i in range(size):
        root.append(c)
        c = c * Fraction(-1 - 2 * i, 2 * (i + 1))
    log_over = [Fraction((-1)**i, i + 1) for i in range(size)]
    inverse = [Fraction(1)]
    for k in range(1, size):
        inverse.append(-sum(log_over[i] * inverse[k - i]
                            for i in range(1, k + 1)))
    product = [sum(root[i] * inverse[k - i] for i in range(k + 1))
               for k in range(size)]
    return [-product[r + 1] * (-1)**r for r in range(order + 1)]


def backward_weights(n, order):
    """Weights of the integers 1, ..., n."""
    c = backward_coefficients(order)
    w = [Fraction(1)] * n
    for r in range(1, order + 1):
        for i in range(r + 1):
            # nabla^r f(n) = sum_i (-1)^i C(r, i) f(n - i)
            w[n - i - 1] += c[r] * (-1)**i * comb(r, i)
    return w


def error(n, weights):
    total = sum(w * Fraction(2, k * k - k + 2)
                for k, w in enumerate(weights, start=1))
    return abs(mp.mpf(total.numerator) / total.denominator
               + 4 / ROOT7 * mp.atan(ROOT7 / (2 * n)) - EXACT)


def report(label, n, weights):
    e = error(n, weights)
    largest = max(abs(w) for w in weights)
    print(f"  {label:34s} error {mp.nstr(e, 2):>9s}   digits per integer "
          f"{float(-mp.log10(e)) / len(weights):.2f}   largest weight "
          f"{mp.nstr(mp.mpf(largest.numerator) / largest.denominator, 2)}")


def main():
    for count in INTEGERS:
        print(f"{count} integers")
        n = 2 * count // 3
        report(f"central, n = {n}, L = {n // 2}", n,
               integer_weights(n, n // 2))
        best = min(range(1, count),
                   key=lambda m: error(count, backward_weights(count, m)))
        report(f"one-sided, n = {count}, order {count // 2}", count,
               backward_weights(count, count // 2))
        print(f"  (the best order for the one-sided formula is {best})")


if __name__ == "__main__":
    main()
