"""Accuracy of the formula with central differences on one sum: section 7.

The formula of section 7,

    sum_{k >= 1} f(k) ~ sum_{k <= n + L} w_k f(k) + int_{n+1/2}^inf f(x) dx,

is tested on the first row of A, f(x) = a(1, x) = 2 / (x^2 - x + 2), for
which the sum and the integral are known in closed form,

    sum_{k >= 1} a(1, k) = (2 pi / sqrt 7) tanh(pi sqrt 7 / 2),
    int_{n+1/2}^inf a(1, x) dx = (4 / sqrt 7) arctan(sqrt 7 / (2 n)).

The weights and the values f(k) are rational and are summed exactly.

Arithmetic of 400 digits.  Run with: python3 row_sum_test.py
"""

from fractions import Fraction

import mpmath as mp

from end_corrections import integer_weights

CUTS = (20, 40, 80, 160)

mp.mp.dps = 400
ROOT7 = mp.sqrt(7)
EXACT = 2 * mp.pi / ROOT7 * mp.tanh(mp.pi * ROOT7 / 2)


def error(n, differences):
    weights = integer_weights(n, differences)
    total = sum(w * Fraction(2, k * k - k + 2)
                for k, w in enumerate(weights, start=1))
    value = (mp.mpf(total.numerator) / total.denominator
             + 4 / ROOT7 * mp.atan(ROOT7 / (2 * n)))
    return abs(value - EXACT)


def main():
    print("    n      L = 0      L = n/4      L = n/2     L = 3n/4"
          "        L = n   best L   digits per unit of n at L = n/2")
    for n in CUTS:
        errors = [error(n, L) for L in range(n + 1)]
        best = min(range(n + 1), key=lambda L: errors[L])
        shown = [errors[L] for L in (0, n // 4, n // 2, 3 * n // 4, n)]
        print(f"{n:5d}  " + "".join(f"{mp.nstr(e, 2):>13s}" for e in shown)
              + f"   {best:6d}   {float(-mp.log10(errors[n // 2])) / n:.3f}")


if __name__ == "__main__":
    main()
