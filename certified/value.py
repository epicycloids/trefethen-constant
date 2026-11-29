"""The value: an enclosure of the scalar function g at the shift.

Let H be the infinite symmetric operator [[0, A], [A^T, 0]], pin its first
coordinate, and write Hbar for H without that row and column.  For a shift
lambda above the spectrum of Hbar,

    g(lambda) = min over x with x_0 = 1 of  x^T (lambda - H) x,

and g vanishes exactly at the norm of A.  For any trial vector x with x_0 = 1
and residual r = (lambda - H) x in the rows other than the pinned one,

    g(lambda) = x^T (lambda - H) x - r^T (lambda - Hbar)^-1 r.

The program evaluates the quadratic form and the residual once, on the mesh,
with the tail replaced by its factors, and widens the result by a bound for
every approximation on the way from H to what was computed.  The trial vector
is taken from disk; nothing about its origin is assumed.

Run as a program this module writes the value record of a stage.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

from flint import arb, ctx

from fixedpoint import to_fixed
from head import HeadProduct
from mesh import retained_mesh
from plan import PANEL_RATIO_BITS, Files, Stage
from tail import TailFactors
from trial import load_trial


def direct_rows(nodes, sources, bits, samples, method_error):
    """Recompute selected kernel sums by one integer division per source.

    Each summand is rounded down by less than 2^-bits, so the direct sum and
    the fast one may differ by the fast method's error plus n 2^-bits.
    """
    n = len(nodes)
    dyadics = [node.mid().man_exp() for node in nodes]
    t = max(0, -min(int(e) for _, e in dyadics))
    scaled = [int(m) << (int(e) + t) for m, e in dyadics]
    twice_square = 2 << (2 * t)
    shift = 2 * t + 1
    left = [to_fixed(v, bits) << shift for v in sources[:n]]
    right = [to_fixed(v, bits) << shift for v in sources[n:]]
    limit = method_error + arb((n, -bits))
    differences = []
    for i, (fast_left, fast_right) in samples.items():
        x = scaled[i]
        left_sum = right_sum = 0
        for j, y in enumerate(scaled):
            square = (x + y) ** 2 + twice_square
            left_sum += right[j] // (square - ((x + 3 * y) << t))
            right_sum += left[j] // (square - ((3 * x + y) << t))
        for direct, fast in ((left_sum, fast_left), (right_sum, fast_right)):
            difference = arb((abs(direct - to_fixed(fast, bits)), -bits))
            if not difference < limit:
                raise ArithmeticError(f"direct and fast kernel sums disagree at node {i}")
            differences.append(difference)
    return {
        "node_indices": list(samples),
        "components_checked": len(differences),
        "sources_per_component": n,
        "maximum_difference": max(differences).str(14),
        "allowed_difference": limit.upper().str(14),
    }


def enclose(tail, head, shift, x, weights, nodes, stage):
    """The enclosure of g(shift) and the record that documents it.

    `x` is the trial vector with x[0] = 1, `weights` the mesh weights as balls,
    `nodes` the mesh nodes.  Each entry of S W x is computed once and widened by
    `row_error`, which collects

        the conversion of the weighted source to fixed point,
        the error of the tail factors (row defect, roundoff, order remainder),
        the truncated far series and the roundoff of the head product.

    The quadratic form sum_i w_i x_i (shift x - S W x)_i then encloses that of
    the mesh operator, and g lies within

        4 (squared weighted residual, without the pinned row)
        + junction error + bridge error

    of it.  The junction and bridge errors account for replacing the lattice
    beyond the junction by Lebesgue measure and for the panel rule.
    """
    J = tail.cutoff
    C, L = stage.junction, stage.corrections
    b = arb(C) + arb(1) / 2
    P, M, N, H = tail.degree, tail.order, head.n, head.far_order
    assert C - L >= 50 and arb("1.2") < shift < arb("1.3")
    # Hilbert-Schmidt bound for the mesh operator: every mass above the
    # junction, signed or not, enters through its absolute value.
    extra = [(a, w.abs_upper()) for a, w in zip(nodes, weights) if a > b]
    moments = []
    for k in (2, 3):
        moments.append((1 / ((k - 1) * b ** (k - 1)) + arb(1) / (5 * (C - L) ** k)
                        + sum((w / a ** k for a, w in extra), arb(0))).upper())
    m2, m3 = moments
    hs = arb.pi() ** 2 / 6 + arb(32) * m3 / 3 + m2 ** 2
    assert hs < arb("1.3") ** 2 and hs - 1 < arb(".9") ** 2 and m2 < 1
    # Junction: a Beta integral over the decay rates s of the exponentials exp(-s x).
    a1, b1 = C - L - 5, 2 * L + 2
    junction_error = arb(20000) * arb(a1 - 1).fac() * arb(b1 - 1).fac() / arb(a1 + b1 - 1).fac() / arb(2) ** b1
    # Bridge: the integrand is analytic in log x in a strip of half-width 2.3,
    # which maps onto a Bernstein ellipse of parameter rho for each panel.
    length = arb(PANEL_RATIO_BITS) * arb(2).log()
    strip = arb(23) / 10
    theta = (2 * strip / length).asinh()
    rho = theta.exp()
    min_z = b * (-length * (theta.cosh() - 1) / 2).exp()
    k = (strip / 2).cos()
    assert 3 / min_z + 2 / min_z ** 2 < k ** 2 / 2 and min_z > 1
    bound = 2 * (24 / k ** 2) ** 2 / min_z
    bridge_error = (arb(6) * stage.panels * length * bound * rho ** (-stage.panel_order) / (1 - 1 / rho)).upper()
    # Tail factors.  eF and eH are one unit in the last place of the fixed-point
    # numbers of the tail and of the head; K bounds the sum of the absolute
    # values of all coefficients of the factors.
    eF = arb((1, -tail.bits))
    eH = arb((1, -head.bits))
    K = 4 * (P + 1) * (M + 1) * arb((1, tail.maximum_bits() - tail.bits))
    row_defect = tail.row_defect / (1 - 3 / J - 2 / J ** 2)
    roundoff = 16 * (1 + K) ** 2 * (P + 1) * (M + 1) * eF
    remainder = 6 / (arb(4) * J / 25) ** (M + 1)
    assert row_defect + roundoff < arb(".01") and 13 / (3 * shift * J) < arb(".5")
    factor_error = 2 * (row_defect + roundoff) + remainder
    assert factor_error < arb(".1")
    # The weighted source, as the fixed-point numbers the head product receives;
    # eta is what the conversion loses and S the total absolute mass.
    doubled = weights * 2
    source = [v * w for v, w in zip(x, doubled)]
    fixed_source = [arb((to_fixed(v, head.bits), -head.bits)) for v in source]
    eta = sum(((v - u).abs_upper() for v, u in zip(source, fixed_source)), arb(0))
    S = sum((v.abs_upper() for v in fixed_source), arb(0))
    sample_indices = sorted({0, C - 1, N // 3, N // 2, N - 1})
    computed = head.apply(fixed_source[:N], fixed_source[N:], tail, sample_indices)
    q = arb(201) / 1000  # the ratio of the far series
    series = 16 * S * (H + 2) * q ** (H + 1) / (1 - q) ** 2
    near_round = 30 * (N + 1) * (H + 5) * eH
    tail_round = 150 * (1 + K) ** 2 * (1 + S) * (N + P + M + H + 6) ** 3 * (eF + eH)
    samples = direct_rows(nodes, fixed_source, head.bits, head.samples, series + near_round)
    # Each computed entry of S W x is within delta of the true one.
    delta = (2 * eta + 5 * S * factor_error / J ** 3 + series + near_round + tail_round).upper()
    energy = arb(0)
    residual = arb(0)
    for i, (v, w, z) in enumerate(zip(x, doubled, computed)):
        row = shift * v - z + arb(0, delta)
        energy += w * v * row
        if i:
            residual += w.abs_upper() * row.abs_upper() ** 2
    g = energy + arb(0, (4 * residual + junction_error + bridge_error).upper())
    # Since g' >= 1, the norm lies within |g| of the shift.
    radius = g.abs_upper()
    low = (shift - radius).lower().fmpq()
    high = (shift + radius).upper().fmpq()
    places = stage.digits + 30
    scale = 10 ** places

    def decimal(numerator):
        text = str(numerator).zfill(places + 1)
        return text[:-places] + "." + text[-places:]

    lower = decimal((int(low.p) * scale) // int(low.q))
    upper = decimal(-((-int(high.p) * scale) // int(high.q)))
    common = next((i for i, (c, d) in enumerate(zip(lower[2:], upper[2:])) if c != d), places)

    def dyadic(v):
        mantissa, exponent = v.man_exp()
        return [str(mantissa), int(exponent)]

    bounds = {
        "junction_error": junction_error,
        "bridge_error": bridge_error,
        "row_defect": row_defect,
        "factor_roundoff": roundoff,
        "order_remainder": remainder,
        "factor_coefficient_bound": K,
        "far_series_error": series,
        "tail_roundoff": tail_round,
        "row_error": delta,
        "squared_residual": residual,
        "quadratic_form": energy,
        "value": g,
        "radius": radius,
    }
    return {
        "decimal_lower": lower,
        "decimal_upper": upper,
        "common_decimal_places": common,
        "shift_dyadic": dyadic(shift),
        "value_lower_dyadic": dyadic(g.lower()),
        "value_upper_dyadic": dyadic(g.upper()),
        "bounds": {name: v.str(14) for name, v in bounds.items()},
        "direct_rows": samples,
        "junction": C,
        "corrections": L,
        "panels": stage.panels,
        "panel_ratio_bits": PANEL_RATIO_BITS,
        "panel_order": stage.panel_order,
        "tail_degree": P,
        "tail_order": M,
        "nodes": N,
        "far_order": H,
        "tail_bits": tail.bits,
        "head_bits": head.bits,
    }


def main():
    parser = argparse.ArgumentParser(description="Enclose g at the shift of a stage.")
    parser.add_argument("stage", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    stage = Stage.load(args.stage)
    files = Files(args.stage)
    digits = stage.digits
    degree, order = stage.value_tail
    start = time.monotonic()
    ctx.dps = 3 * digits + 70
    nodes, weights, cutoff = retained_mesh(stage, files.panel_rule)
    with ctx.workdps(digits + 140 + math.ceil(math.log10(float(cutoff)))):
        weights = [w + arb(0) for w in weights]
    n = len(nodes)
    ctx.dps = stage.shift_digits
    shift = arb(stage.seed).mid()
    tail = TailFactors.stored(digits, degree, order, shift, cutoff, args.threads, False, files.factors)
    print("loaded tail factors of degree", degree, "and order", order, "for", n, "nodes at", ctx.dps,
          "digits, seconds", round(time.monotonic() - start, 2), flush=True)
    head = HeadProduct(nodes, cutoff, degree, digits, args.threads)
    z, _ = load_trial(files.trial, stage, n)
    assert z[0] == 0
    z[0] = arb(1)
    record = enclose(tail, head, shift, z, weights, nodes, stage)
    print("enclosure of the norm to", record["common_decimal_places"], "places;", record["bounds"], flush=True)
    record["requested_places"] = digits
    record["seconds"] = time.monotonic() - start
    tail.close()
    head.close()
    files.value.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    main()
