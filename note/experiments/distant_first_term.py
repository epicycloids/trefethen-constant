"""The half line beyond J in first approximation: the experiment of section 9.

The quadrature rule of section 6 is stopped at J = 2^panels (n + 1/2).  The
half line beyond J is either ignored, or eliminated with F replaced by K,
which adds to the kernel of the retained points

    (1 / lam) int_J^inf K(t, x)^T K(t, y) dt.

This is the same as keeping unknowns beyond J that are coupled to the
retained points but not to one another.  The integral over t is done by a
Gauss-Legendre rule in the variable J / t.

Uses python-flint.  Run with: python3 distant_first_term.py
"""

from flint import arb, ctx

from more_digits import GUARD, NORM, THREADS, largest_lambda, points_and_weights

N, DIFFERENCES, NODES, DIGITS = 40, 20, 18, 35
DISTANT = 40                      # nodes of the rule in J / t


def distant_rule(J, count):
    """Nodes t > J and weights for the integral over (J, inf)."""
    rule = []
    for k in range(count):
        s, w = arb.legendre_p_root(count, k, weight=True)
        s, w = (s + 1) / 2, w / 2
        rule.append((J / s, w * J / s**2))
    return rule


def error(panels, first_term):
    ctx.dps = DIGITS + GUARD
    points, weights = points_and_weights(N, DIFFERENCES, panels, NODES)
    retained = len(points)
    if first_term:
        J = (arb(N) + arb(1) / 2) * 2**panels
        for t, w in distant_rule(J, DISTANT):
            points.append(t)
            weights.append(w)
    lam = largest_lambda(points, weights, DIGITS, uncoupled_from=retained)
    return float((lam - arb(NORM[:DIGITS + 2 * GUARD + 2])).mid())


def main():
    ctx.threads = THREADS
    print("panels        J     ignored   J^3 * error   first term   J^4 * error")
    for panels in (4, 8, 12, 16, 20, 24):
        J = (N + 0.5) * 2**panels
        ignored, first = error(panels, False), error(panels, True)
        print(f"{panels:6d}  {J:8.2e}  {ignored:+.1e}   {ignored * J**3:+8.2f}"
              f"     {first:+.1e}   {first * J**4:+8.2f}", flush=True)


if __name__ == "__main__":
    main()
