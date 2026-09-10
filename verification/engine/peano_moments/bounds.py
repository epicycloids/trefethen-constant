"""Refine Peano Gram bounds by inverse-square Jensen and Dirichlet variance.

The Peano moment inequalities are described in the paper.
"""

import importlib.util
from pathlib import Path

from flint import arb, ctx

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    'peano057_predecessor', ROOT / 'peano_bounds' / 'bounds.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
q = base.q
_original_gram = base.gram_bounds


def peano_moments(cell):
    """Return E4, E_nu[h^2], and an upper bound for E_nu[h^-2]."""
    a, m = cell['a'], 2 * cell['order'] + 4
    left, right = q(2 * a - 1, 2), q(4 * a - 3, 2)
    raw = arb(cell['scaled_e4']) / q(a)**3
    e4 = max(q(0), raw.lower()).union(raw.upper())
    assert e4.upper() > 0
    second = (left**2).union(right**2)
    if e4.lower() > 0:
        candidate = q((m - 1) * (m - 2), 6) * (arb(cell['scaled_e2']) / a) / e4
        lo, hi = max((left**2).lower(), candidate.lower()), min((right**2).upper(), candidate.upper())
        assert lo <= hi
        second = lo.union(hi)
    inverse_upper = min((1 / left**2).upper(),
                        ((left**2 + right**2 - second.lower()) / (left**2 * right**2)).upper())
    if 'scaled_e6' in cell and e4.lower() > 0:
        e6 = arb(cell['scaled_e6']) / q(a)**5
        assert e6.upper() > 0
        inverse_upper = min(inverse_upper,
                            (q(20, m * (m + 1)) * e6.upper() / e4.lower()).upper())
    assert inverse_upper >= (1 / right**2).lower()
    return e4, second, inverse_upper


def head_variances(trial, distance, sizes, orientation):
    """Lower-bound a positive quadratic polynomial on each singleton head."""
    values = [max(q(0), (v - distance).lower()) for v in trial]
    moments = [q(0), q(0), q(0)]
    output = {}
    for j, value in enumerate(values, 1):
        for r in range(3):
            moments[r] += j**r * value
        if j in sizes:
            s0, s1, s2 = moments
            polynomial = 2 * s0 * s2 - 2 * s1**2
            if orientation == 'U':
                polynomial += 8 * s0 * s1 - 7 * s0**2
            output[j] = max(q(0), polynomial.lower())
    return output


def dirichlet_gap(m, left, right, polynomials, orientation):
    """Lower bound the endpoint-Jensen minus simplex-average contraction."""
    best, selected = q(0), 0
    for head, polynomial in polynomials.items():
        delta = q(head - 1) if orientation == 'V' else q(head) + q(8 * head - 7).sqrt() / 2
        # h^m/(h+delta)^(m+2) has at most one interior maximum.
        endpoint_values = [(h / (h + delta))**(m + 2) / h**2 for h in [left, right]]
        constant = q(m * (m + 1), 10) * min(v.lower() for v in endpoint_values)
        candidate = max(q(0), (constant * polynomial).lower())
        if candidate > best:
            best, selected = candidate, head
    return best, selected


def gram_bounds(lower, records, cells, sx_interval, sy_interval, corner_details,
                sampled_beta=None, work_bits=1024):
    saved = ctx.prec
    try:
        ctx.prec = work_bits
        old, details = _original_gram(lower, records, cells, sx_interval, sy_interval,
                                      corner_details, sampled_beta, work_bits)
        assert corner_details is not None
        x = [arb(v) for v in corner_details['corner_trial_left']]
        y = [arb(v) for v in corner_details['corner_trial_right']]
        distance = details['corner_head_half_distance_upper'].upper()
        h0 = len(x)
        assert len(y) == h0
        heads = sorted({0, h0} | {2**k for k in range(h0.bit_length()) if 2**k <= h0})
        pu = head_variances(y, distance, heads, 'U')
        pv = head_variances(x, distance, heads, 'V')
        sx, sy = sx_interval.upper(), sy_interval.upper()
        kx, ky = (2 * sy / lower).upper(), (q(16, 7) * sx / lower).upper()
        boundaries = [0] + [b for a, b, p in records]
        cache = {}
        gl_exp = gl_rational = gu_old = gu_refined = q(0)
        rows = []
        for cell, old_row in zip(cells, details['peano_cell_bounds']):
            a, p, m = cell['a'], cell['order'], 2 * cell['order'] + 4
            assert (a, p) == (old_row['a'], old_row['order'])
            left, right = q(2 * a - 1, 2), q(4 * a - 3, 2)
            e4, second, inverse_upper = peano_moments(cell)
            c = inverse_upper.sqrt().upper()
            exp_parts, rational_parts = [], []
            for trial, offset, total, envelope in [(y, 0, sy_interval, ky),
                                                   (x, 1, sx_interval, kx)]:
                rational_coefficients = [(1 + c * (j - offset) / 2)**(-m)
                                         for j in range(1, h0 + 1)]
                exponential_coefficients = [(-m * c * (j - offset) / 2).exp()
                                           for j in range(1, h0 + 1)]
                rational_sum = base.positive_head_lower(rational_coefficients, trial, distance)
                exponential_sum = base.positive_head_lower(exponential_coefficients, trial, distance)
                # 1-exp(-gamma*j) and 1-(1+gamma*j/m)^(-m) are at most
                # min(gamma*j,1). The bound also holds with j replaced by j-1.
                cap = base.capped(m * c / 2, envelope, total.upper(), boundaries,
                                  cache, heads, trial, distance)
                full_lower = max(q(0), (total.lower() - cap).lower())
                exp_parts.append(max(exponential_sum, full_lower)**2)
                rational_parts.append(max(rational_sum, full_lower)**2)
            complex_loss = arb(old_row['complex_loss_upper']).upper()
            old_lower, old_upper = arb(old_row['gram_lower']).lower(), arb(old_row['gram_upper']).upper()
            exp_lower = max(old_lower, (2 * e4.lower() * sum(exp_parts, q(0)) - complex_loss).lower())
            rational_lower = max(exp_lower, (2 * e4.lower() * sum(rational_parts, q(0)) - complex_loss).lower())

            # Subtract the Dirichlet gap from the full AM-GM upper bound
            # before intersecting with the other valid bounds.
            effective_h = second.upper().sqrt().upper()
            def shifted_upper(delta):
                h = effective_h if (m - 2) * delta.upper() <= 3 * left else right
                return (h / (h + delta))**m
            loss_y, loss_x = [], []
            for j in range(1, h0 + 1):
                root = q(8 * j - 7).sqrt() / 2
                loss_y.append(max(q(0), (2 - shifted_upper(q(j) + root)
                                           - shifted_upper(q(j) - root)).lower()))
                loss_x.append(max(q(0), (1 - shifted_upper(q(j - 1))).lower()))
            uy = base.positive_head_lower(loss_y, y, distance)
            ux = base.positive_head_lower(loss_x, x, distance)
            amgm_upper = ((2 * (sx_interval**2 + sy_interval**2)
                           - sy_interval * uy - 2 * sx_interval * ux) * e4).upper()
            gap_u, head_u = dirichlet_gap(m, left, right, pu, 'U')
            gap_v, head_v = dirichlet_gap(m, left, right, pv, 'V')
            removed = (2 * e4.lower() * (gap_u + gap_v)).lower()
            new_upper = min(old_upper, (amgm_upper - removed).upper())
            assert rational_lower <= new_upper
            gl_exp += exp_lower
            gl_rational += rational_lower
            gu_old += old_upper
            gu_refined += new_upper
            rows.append({'a': a, 'order': p, 'head': h0,
                         'inverse_second_moment_upper': inverse_upper.str(30),
                         'old_width': (old_upper - old_lower).str(30),
                         'exponential_width': (old_upper - exp_lower).str(30),
                         'rational_width': (old_upper - rational_lower).str(30),
                         'new_width': (new_upper - rational_lower).str(30),
                         'dirichlet_gap_upper_removed': (old_upper - new_upper).str(30),
                         'dirichlet_head_U': head_u, 'dirichlet_head_V': head_v,
                         'gram_lower': rational_lower.str((work_bits * 30103 + 99999) // 100000 + 8),
                         'gram_upper': new_upper.str((work_bits * 30103 + 99999) // 100000 + 8)})
        def intersect(lo, hi):
            lo, hi = max(old.lower(), lo.lower()), min(old.upper(), hi.upper())
            assert lo <= hi
            return lo, hi
        el, eu = intersect(gl_exp, gu_old)
        rl, ru = intersect(gl_rational, gu_old)
        new_lower, new_upper = intersect(gl_rational, gu_refined)
        gram = new_lower.union(new_upper)
        return gram, {**details, 'moment_previous_gram_lower': old.lower(),
                      'moment_previous_gram_upper': old.upper(),
                      'moment_exponential_width': eu - el,
                      'moment_rational_width': ru - rl,
                      'moment_combined_width': new_upper - new_lower,
                      'moment_cell_bounds': rows,
                      'gram_exact_enclosure': gram,
                      'gram_lower': new_lower, 'gram_upper': new_upper}
    finally:
        ctx.prec = saved


def transfer(*args, **kwargs):
    """Apply the scalar transfer with the moment Gram enclosure."""
    saved = base.gram_bounds
    base.gram_bounds = gram_bounds
    try:
        return base.transfer(*args, **kwargs)
    finally:
        base.gram_bounds = saved
