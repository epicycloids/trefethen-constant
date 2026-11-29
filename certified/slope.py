"""The slope: an enclosure of the derivative g' at the shift.

The quadratic form x^T (lambda - H) x, over vectors x with x_0 = 1, is
stationary at the exact solution, where it equals g(lambda).  So g'(lambda) is
the squared norm of the exact solution.  On the mesh, with the tail
eliminated, that norm has two parts:

    g'(lambda) = sum_i w_i x_i^2  -  x^T W (dT/dlambda) W x.

The first is the part of the solution on the mesh.  The second is the part on
the eliminated tail.  It is computed from the tail factors F_m and from
D_m = -lambda dF_m/dlambda, which satisfy the differentiated recursion.  Let
p_n and q_n be the terms of total order n when F and F + 2D are applied to the
moments of the weighted trial vector, as in the tail's response.  Then the
second part is

    sum_{n,n'} q_n p_n' / (n + n' + 3)  /  (lambda^2 J^3).

The Newton correction g/g' is small, so the slope is needed to far fewer
digits than the value, and the trial vector stands in for the exact solution
at the price of a term proportional to its residual.

Run as a program this module writes the slope record of a stage.
"""
import argparse
import ctypes as ct
import json
import math
from pathlib import Path
import sys
import time

from flint import arb, ctx

from fixedpoint import pack_vector, unpack_vector
from kernel_rows import RATIO_WIDTH
from mesh import retained_mesh
from plan import Files, Stage
from tail import TailFactors
from trial import load_trial


def enclose(stage, files, threads):
    value = json.loads(files.value.read_text())
    digits = stage.slope_digits
    mantissa, exponent = value["shift_dyadic"]
    ctx.prec = max(int(mantissa).bit_length() + 20, math.ceil((3 * digits + 150) * math.log2(10)))
    shift = arb((int(mantissa), exponent))
    nodes, weights, J = retained_mesh(stage, files.panel_rule)
    N = len(nodes)
    x, trial_bits = load_trial(files.trial, stage, N)
    assert x[0] == 0
    x[0] = arb(1)
    U = RATIO_WIDTH
    P, M = stage.slope_tail
    start = time.monotonic()
    tail = TailFactors.stored(digits, P, M, shift, J, threads, True, files.slope_factors)
    library = tail.library
    print("loaded differentiated tail factors of degree", P, "and order", M, "in",
          round(time.monotonic() - start, 2), "seconds", flush=True)
    # Errors of the factors F and of their derivatives D.
    eps = arb((1, -tail.bits))
    K = 4 * (P + 1) * (M + 1) * arb((1, tail.maximum_bits() - tail.bits))
    row_defect = tail.row_defect / (1 - 3 / J - 2 / J ** 2)
    rounding = 64 * (1 + K) ** 2 * (P + 1) * (M + 1) * U ** P * eps
    remainder = 6 / (arb(4) * J / 25) ** (M + 1)
    assert row_defect + rounding < arb(".01") and 25 / (3 * shift * J) < arb(".5")
    factor_error = 2 * (row_defect + rounding) + remainder
    derivative_error = 2 * (rounding + factor_error) + remainder
    assert factor_error + derivative_error < arb(".1")
    # Moments of the weighted trial vector in x/J, then the integral.
    doubled = weights * 2
    source = [w * v for w, v in zip(doubled, x)]
    packed = pack_vector(source, tail.bits, tail.stride)
    actual = unpack_vector(packed, 2 * N, tail.bits, tail.stride)
    conversion = sum(((v - u).abs_upper() for v, u in zip(source, actual)), arb(0))
    S = sum((v.abs_upper() for v in actual), arb(0))
    moments = ct.create_string_buffer(2 * (P + 1) * tail.stride)
    integral_buffer = ct.create_string_buffer(tail.stride)
    mantissas, exponents = zip(*(v.mid().man_exp() for v in nodes))
    cutoff_mantissa, cutoff_exponent = J.mid().man_exp()
    library.tail_moments(N, P, threads, (ct.c_ulong * N)(*map(int, mantissas)), (ct.c_int * N)(*map(int, exponents)),
                         int(cutoff_mantissa), int(cutoff_exponent), packed, tail.stride, moments)
    library.tail_slope_integral(tail.handle, moments.raw, tail.stride, integral_buffer)
    integral = unpack_vector(integral_buffer, 1, tail.bits, tail.stride)[0]
    projection_round = 500 * (1 + K) ** 2 * (1 + S) ** 2 * (N + P + M + 5) ** 3 * U ** (2 * P + 2) * eps
    tail_error = (100 * (1 + S + conversion) ** 2 * (factor_error + derivative_error + conversion)
                  + projection_round)
    tail_norm = (integral + arb(0, tail_error.upper())) / (shift ** 2 * J ** 3)
    # The part on the mesh, and the distance from the trial vector to the exact solution.
    signed = sum((w * v * v for w, v in zip(doubled, x)), arb(0))
    total_variation = sum((w.abs_upper() * v * v for w, v in zip(doubled, x)), arb(0)).sqrt()
    bounds = value["bounds"]
    residual = arb(bounds["squared_residual"]).abs_upper()
    total_weight = sum((w.abs_upper() for w in weights), arb(0))
    vector_error = 4 * residual.sqrt() + arb((1, -trial_bits)) * (2 * total_weight).sqrt()
    measure_error = arb(bounds["junction_error"]).abs_upper()
    measure_error += arb(bounds["bridge_error"]).abs_upper()
    assert measure_error < arb("1e-6") and arb("1.21") < shift < arb("1.29")
    slope = signed + tail_norm + arb(0, (33 * vector_error * (2 * total_variation + vector_error)
                                         + 200 * measure_error.sqrt()).upper())
    assert slope > 1 and slope < 4

    def dyadic(v):
        m, e = v.man_exp()
        return [str(m), int(e)]

    record = {
        "shift_dyadic": value["shift_dyadic"],
        "slope_lower_dyadic": dyadic(slope.lower()),
        "slope_upper_dyadic": dyadic(slope.upper()),
        "working_digits": digits,
        "tail_degree": P,
        "tail_order": M,
        "slope_radius": slope.rad().str(10),
        "tail_norm_squared": tail_norm.str(15),
        "bounds": {name: v.str(12) for name, v in dict(
            factor_error=factor_error, derivative_factor_error=derivative_error,
            projection_roundoff=projection_round, trial_vector_error=vector_error,
            measure_error=measure_error).items()},
    }
    tail.close()
    print("slope enclosed with radius", record["slope_radius"], "in", round(time.monotonic() - start, 2),
          "seconds", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description="Enclose g' at the shift of a stage.")
    parser.add_argument("stage", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    files = Files(args.stage)
    record = enclose(Stage.load(args.stage), files, args.threads)
    files.slope.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    main()
