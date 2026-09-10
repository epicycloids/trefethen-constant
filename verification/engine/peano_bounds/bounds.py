"""Peano-moment Gram bounds using existing scalar defects and a small corner.

The Peano moment inequalities are given in the subsection "A signed bound
for the Gram error" of the paper.
"""
import bisect
import importlib.util
from pathlib import Path

from flint import arb, ctx

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    'postprocess_previous_gram', ROOT / 'gram_envelopes' / 'bounds.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
q = previous.q


def sharpen_corner(records, corner, sampled_lower, sampled_beta):
    """Use the separately certified normalized head and its full distance."""
    h = corner['corner_size']
    assert records[:h] == [(j,j,1) for j in range(1,h+1)]
    distance = arb(corner['corner_head_half_distance_upper']).upper()
    assert 0 <= distance < 1 and sampled_lower > sampled_beta >= 0
    return distance, {'corner_head_half_distance_upper':distance}


def positive_head_lower(coefficients, trial, distance):
    observed = sum((c * v for c, v in zip(coefficients, trial)), q(0))
    norm = sum((c * c for c in coefficients), q(0)).sqrt()
    return max(q(0), (observed - distance * norm).lower())


def capped(gamma, envelope, total, boundaries, cache, heads, trial, distance):
    ratio = gamma.upper().fmpq()
    return previous.capped_sum(int(ratio.p), int(ratio.q), envelope, total,
                               boundaries, cache, heads, trial, distance)


def gram_bounds(lower, records, cells, sx_interval, sy_interval, corner_details,
                sampled_beta=None, work_bits=1024):
    assert work_bits >= 128
    saved = ctx.prec
    try:
        ctx.prec = work_bits
        old, old_details = previous.gram_bounds(
            lower, records, cells, sx_interval, sy_interval, corner_details)
        assert sampled_beta is not None and corner_details is not None
        distance, details = sharpen_corner(records, corner_details, lower, sampled_beta)
        x = [arb(v) for v in corner_details['corner_trial_left']]
        y = [arb(v) for v in corner_details['corner_trial_right']]
        h0 = len(x)
        sx, sy = sx_interval.upper(), sy_interval.upper()
        kx = (2 * sy / lower).upper()
        ky = (q(16, 7) * sx / lower).upper()
        boundaries = [0] + [b for a, b, p in records]
        heads = [m for m in [0, 1, 2, 4, 8, 16, 32, 64, 128] if m <= h0]
        cache = {}
        gl = gu = q(0)
        rows = []
        for cell in cells:
            a, p = cell['a'], cell['order']
            m = 2 * p + 4
            left, right = q(2 * a - 1, 2), q(4 * a - 3, 2)
            e4_raw = arb(cell['scaled_e4']) / q(a)**3
            e4 = max(q(0), e4_raw.lower()).union(e4_raw.upper())
            assert e4.upper() > 0
            if e4.lower() > 0:
                e2 = arb(cell['scaled_e2']) / a
                second = q((m - 1) * (m - 2), 6) * e2 / e4
                sl = max((left**2).lower(), second.lower())
                su = min((right**2).upper(), second.upper())
                assert sl <= su
                second = sl.union(su)
            else:
                second = (left**2).union(right**2)
            # E6/E4 is bounded using the chord of x -> 1/x.
            gamma6 = (q(m * (m + 1), 20)
                      * (left**2 + right**2 - second.lower())
                      / (left**2 * right**2)).upper()
            if 'scaled_e6' in cell and e4.lower() > 0:
                e6 = arb(cell['scaled_e6']) / q(a)**5
                assert e6.upper() > 0
                gamma6 = min(gamma6, (e6.upper() / e4.lower()).upper())
            cx6 = capped(gamma6, kx, sx, boundaries, cache, heads, x, distance)
            complex_loss = (8 * sx * cx6 * e4.upper()).upper()
            # exp(-c/sqrt(x)) is concave when c <= 3*left.
            head = min(h0, (3 * (2 * a - 1)) // (2 * m))
            assert head >= 1 and m * head <= 3 * left
            alpha_interval = (right**2 - second) / (right**2 - left**2)
            alpha_lo = min(q(1), max(q(0), alpha_interval.lower()))
            alpha_hi = min(q(1), max(q(0), alpha_interval.upper()))
            real_parts = []
            for trial, offset, envelope, total in [(y, 0, ky, sy_interval),
                                                      (x, 1, kx, sx_interval)]:
                endpoint_values = []
                for endpoint in [left, right]:
                    coefficients = [(-q(m * (j - offset), 2) / endpoint).exp()
                                    for j in range(1, head + 1)]
                    endpoint_values.append(positive_head_lower(coefficients, trial, distance)**2)
                lo, hi = endpoint_values
                chord_lower = max(q(0), min((hi + alpha_lo * (lo - hi)).lower(),
                                             (hi + alpha_hi * (lo - hi)).lower()))
                # On the full source vector use h >= left directly. This
                # retains the positive tail without a concavity assumption.
                gamma = q(m, 2) / left
                cap = capped(gamma, envelope, total.upper(), boundaries, cache,
                             heads, trial, distance)
                full_sum = max(q(0), (total.lower() - cap).lower())
                if offset:
                    full_sum = (gamma.exp() * full_sum).lower()
                real_parts.append(max(chord_lower, (full_sum**2).lower()))
            lower_cell = (2 * e4.lower() * sum(real_parts, q(0)) - complex_loss).lower()
            # Weighted arithmetic-geometric mean bounds the derivative above.
            # Jensen in h^2 applies to each shift delta if (m-2)*delta <= 3*left.
            effective_h = second.upper().sqrt().upper()
            def shifted_upper(delta):
                endpoint = effective_h if (m - 2) * delta.upper() <= 3 * left else right
                return (endpoint / (endpoint + delta))**m
            loss_y = []
            loss_x = []
            for j in range(1, h0 + 1):
                root = q(8 * j - 7).sqrt() / 2
                loss_y.append(max(q(0), (2 - shifted_upper(q(j) + root)
                                        - shifted_upper(q(j) - root)).lower()))
                loss_x.append(max(q(0), (1 - shifted_upper(q(j - 1))).lower()))
            uy = positive_head_lower(loss_y, y, distance)
            ux = positive_head_lower(loss_x, x, distance)
            upper_cell = ((2 * (sx_interval**2 + sy_interval**2)
                           - sy_interval * uy - 2 * sx_interval * ux) * e4).upper()
            # Intersect the head estimates with the full-vector envelope bounds.
            cy_old = capped(q(m) / (2 * a - 1), ky, sy, boundaries, cache, heads, y, distance)
            cx_old = capped(q(2 * m, 3 * (2 * a - 1)), kx, sx,
                            boundaries, cache, heads, x, distance)
            old_error = ((4 * sy * cy_old + 8 * sx * cx_old) * e4.upper()).upper()
            old_lower = (2 * (sx_interval**2 + sy_interval**2) * e4 - old_error).lower()
            lower_cell = max(lower_cell, old_lower, (-2 * sx**2 * e4.upper()).lower())
            theta = (1 - q(1, 2 * (2 * a - 1)))**m
            upper_cell = min(upper_cell,
                             (2 * (sx_interval**2 + theta * sy_interval**2) * e4).upper())
            assert lower_cell <= upper_cell
            gl += lower_cell
            gu += upper_cell
            rows.append({'a': a, 'order': p, 'head': head,
                         'e4': e4.str(20), 'peano_second_moment': second.str(20),
                         'e6_over_e4_upper': gamma6.str(20),
                         'complex_loss_upper': complex_loss.str(20),
                         'gram_lower': lower_cell.str(20), 'gram_upper': upper_cell.str(20),
                         'gram_width': (upper_cell - lower_cell).str(20)})
        candidate = gl.lower().union(gu.upper())
        intersection_lower = max(old.lower(), candidate.lower())
        intersection_upper = min(old.upper(), candidate.upper())
        assert intersection_lower <= intersection_upper
        gram = intersection_lower.union(intersection_upper)
        return gram, {**old_details, **details, 'previous_gram_enclosure': old,
                      'peano_gram_enclosure': candidate, 'gram_exact_enclosure': gram,
                      'previous_gram_lower': old.lower(), 'previous_gram_upper': old.upper(),
                      'peano_gram_lower': candidate.lower(), 'peano_gram_upper': candidate.upper(),
                      'gram_lower': gram.lower(), 'gram_upper': gram.upper(),
                      'peano_work_bits': work_bits, 'peano_cell_bounds': rows}
    finally:
        ctx.prec = saved


def transfer(lower, upper, last, records, cells, sx_interval, sy_interval,
             corner_details=None, sampled_beta=None, work_bits=1024):
    sx, sy = sx_interval.upper(), sy_interval.upper()
    _, _, old = previous.base.rational.transfer(lower, upper, last, records, cells, sx, sy)
    gram, details = gram_bounds(lower, records, cells, sx_interval, sy_interval,
                               corner_details, sampled_beta, work_bits)
    sigma = lower.union(upper)
    d = sigma * sigma + gram
    assert d > 0
    mixed = previous.base.mixed_error(records, sx, sy)
    rayleigh = sigma + sigma * gram / d + arb(0, (mixed / d.lower()).upper())
    finite_lower = rayleigh.lower()
    beta = (arb.pi()**2 / 6 - finite_lower * finite_lower).sqrt().upper()
    assert finite_lower > beta
    temple = (old['lift_residual_squared'] / (d.lower() * (finite_lower - beta))).upper()
    finite_upper = (rayleigh.upper() + temple).upper()
    return finite_lower, finite_upper, {
        **details, 'double_quadrature_error': mixed, 'lift_norm_squared': d,
        'lift_rayleigh_enclosure': rayleigh, 'lift_temple_correction': temple,
        'lift_residual_squared': old['lift_residual_squared'],
        'finite_sigma_lower': finite_lower, 'finite_sigma_upper': finite_upper}
