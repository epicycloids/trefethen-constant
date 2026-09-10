"""Small sampled Laplace-proxy data, captured from existing verified products.

Truncated Laplace columns define the approximation. Their omitted norms
contribute to the operator-error bound. Residual subtractions precede
precision reduction.
"""
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
from pathlib import Path
import time

from flint import arb, arb_mat, ctx


@dataclass(frozen=True)
class Options:
    projection_bits: int = 256
    tail_bits: int = 64
    mesh_numerator: int = 2
    mesh_denominator: int = 5
    minus_terms: int = 40
    plus_terms: int = 8
    max_capture_seconds: float = 180.0
    absolute_deadline_epoch: float | None = None


def pack(value):
    """Exact dyadic center/radius transport; integer mantissas are strings."""
    if not value.is_finite():
        raise ArithmeticError("Nonfinite capture scalar")
    m, e = value.mid().man_exp()
    r, s = value.rad().man_exp()
    return [str(m), int(e), str(r), int(s)]


def unpack(value):
    m, e, r, s = value
    return arb((int(m), int(e)), (int(r), int(s)))


def _matrix_pack(matrix):
    return [[pack(matrix[i, j]) for j in range(matrix.ncols())]
            for i in range(matrix.nrows())]


def _matrix_unpack(rows):
    return arb_mat([[unpack(value) for value in row] for row in rows])


def singleton_head(operator, x, y, sx, sy, limit=1023):
    """Actual unit-left/unit-right coordinates on the exact singleton prefix.

    This is a snapshot, not a bound on distance to the true singular pair.
    Unlike the dilation projections these coordinates have no sqrt(2) factor.
    """
    original_bits = ctx.prec
    points, offset = [], 0
    with ctx.workprec(max(1152, min(original_bits, 1280))):
        for group in operator.groups:
            if group.count != group.a:
                break
            for k, (node, weight) in enumerate(zip(group.nodes, group.rootweights)):
                coordinate = group.a+k
                if coordinate > limit:
                    break
                if not node.is_exact() or not node == coordinate or not weight.is_exact() or not weight == 1:
                    raise ValueError('Claimed singleton head is not exact with weight one')
                if coordinate != len(points)+1:
                    raise ValueError('Singleton head is not a consecutive prefix')
                left, right = x[offset+k]/sx, y[offset+k]/sy
                points.append({'coordinate': coordinate, 'weight': 1,
                               'left': pack(left), 'right': pack(right)})
            offset += group.count
            if len(points) >= limit:
                break
        accuracy = min((unpack(p[side]).rel_accuracy_bits()
                        for p in points for side in ('left', 'right')), default=0)
        snapshot_bits = ctx.prec
    return {'status': ('captured_at_least_1024_relative_bits' if accuracy >= 1024
                       else 'captured_below_requested_1024_relative_bits'),
            'arithmetic_bits': snapshot_bits, 'verification_bits': original_bits,
            'minimum_relative_accuracy_bits': int(accuracy), 'count': len(points),
            'normalization': 'left=x/sx; right=y/sy; no dilation sqrt(2)',
            'norm_provenance': 'same exact witness and sx=sqrt(sum x_i^2), sy=sqrt(sum y_i^2) as enclosing verifier result',
            'sx': pack(sx), 'sy': pack(sy), 'coordinates': points}


def feature_bounds(t, h, first=None):
    """Column-norm bounds for full sampled features or cells from first>=2."""
    factor = 2*h*t
    small = min(t.upper(), arb(1))
    if first is None:
        usq = factor / (2*t).expm1()
        vsq = factor*small**2*(1 + 1/(-(-2*t/3).expm1()))
    else:
        if first < 2:
            raise ValueError("Tail begins at an integer >=2")
        usq = factor*(-2*first*t).exp()/(-(-2*t).expm1())
        vsq = factor*small**2*(-2*(first-2)*t/3).exp()/(-(-2*t/3).expm1())
    return usq.sqrt().upper(), vsq.sqrt().upper()


def proxy_error(h, minus_terms, plus_terms):
    d = arb(7)/5
    return (10/d.cos()**2/(2*arb.pi()*d/h).expm1()
            + 3*h*(-(minus_terms+1)*h).exp()/(-(-h).expm1())
            + 5*(-(plus_terms*h).exp()).exp()).upper()


def make_columns(options, last):
    """Time nodes, whole-cell cutoffs and proved total operator allowance."""
    h = arb(options.mesh_numerator)/options.mesh_denominator
    if not h > 0 or options.minus_terms < 0 or options.plus_terms < 0:
        raise ValueError("Invalid logarithmic quadrature")
    threshold = arb((1, -options.tail_bits))
    columns, truncation = [], arb(0)
    for ell in range(-options.minus_terms, options.plus_terms+1):
        t = (ell*h).exp()
        cutoff = 2
        while cutoff <= last:
            eu, ev = feature_bounds(t, h, cutoff)
            if eu <= threshold and ev <= threshold:
                break
            cutoff *= 2
        if cutoff > last:
            eu, ev = arb(0), arb(0)
        nu, nv = feature_bounds(t, h)
        # ||uv* - uhat vhat*|| <= ||u-uhat||||v|| + ||uhat||||v-vhat||.
        truncation += eu*nv + nu*ev
        columns.append((ell, t, cutoff))
    return h, columns, proxy_error(h, options.minus_terms, options.plus_terms), truncation.upper()


def feature_pair(node, rootweight, t, h):
    """Stable positive Laplace features; no growing sinh is formed."""
    root = (2*node-arb(7)/4).sqrt()
    factor = (2*h*t).sqrt()*rootweight
    u = factor*(-node*t).exp()
    v = factor*(-(node-arb(1)/2-root)*t).exp()*(-(-2*root*t).expm1())/(2*root)
    return u, v


def _load_bounds():
    # The verifier already imports a different module called bounds.
    path = Path(__file__).with_name('bounds.py')
    spec = importlib.util.spec_from_file_location('_resolvent066_scalar_bounds', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def solve_payload(payload, bits=None):
    """Replay only the small solve from exact dyadic proof inputs."""
    bits = bits or payload['options']['projection_bits']
    with ctx.workprec(bits):
        gu, gv = map(_matrix_unpack, (payload['gram_u'], payload['gram_v']))
        w = arb_mat([[unpack(v)] for v in payload['trial_projections']])
        d = arb_mat([[unpack(v)] for v in payload['scaled_residual_projections']])
        r = gu.nrows()
        gram0 = arb_mat(2*r, 2*r)
        exchange = arb_mat(2*r, 2*r)
        for i in range(r):
            exchange[i, i+r] = exchange[i+r, i] = 1
            for j in range(r):
                gram0[i, j], gram0[i+r, j+r] = gu[i, j], gv[i, j]
        c = unpack(payload['proxy_shift'])
        projected_gram = gram0-w*w.transpose()
        system = c*exchange-projected_gram
        answer = system.solve(d, algorithm='precond')
        bracket = unpack(payload['scaled_residual_squared'])+(d.transpose()*answer)[0, 0]
        scale = arb((1, payload['residual_scale_exponent']))
        value = scale**2*bracket/c
        value_data = pack(value)
        bracket_data = pack(bracket)
    # Preserve the additive Rayleigh interval at the original verification precision.
    with ctx.workprec(payload['verification_bits']):
        bound = _load_bounds().enclose(
            unpack(payload['rayleigh']), unpack(payload['residual_squared']),
            unpack(payload['compression_ceiling']), unpack(payload['proxy_error']),
            unpack(value_data), proxy_shift=unpack(payload['proxy_shift']))
        return {'proxy_value': value_data, 'scaled_bracket': bracket_data,
                'sampled_enclosure': {key: pack(value) for key, value in bound.items()}}


def capture(operator, x, y, by, btx, sx, sy, mu, residual, beta_gap, hs,
            options=None):
    """Capture after final products and the established residual sum exist.

    The exact trial is q=(x/||x||,y/||y||)/sqrt(2). The products and all
    normalization inputs must enclose this same sampled matrix and trial.
    """
    options = options if isinstance(options, Options) else Options(**(options or {}))
    if options.projection_bits < 128 or options.tail_bits < 16:
        raise ValueError("Insufficient requested capture precision")
    if options.max_capture_seconds <= 0:
        raise ValueError("Capture time allowance must be positive")
    verification_bits = ctx.prec
    began = time.monotonic()

    def check_time():
        if time.monotonic()-began >= options.max_capture_seconds:
            raise TimeoutError("Residual capture time allowance exhausted")
        if options.absolute_deadline_epoch is not None and time.time() >= options.absolute_deadline_epoch:
            raise TimeoutError("Residual capture absolute deadline reached")

    check_time()
    size = operator.size
    if not all(len(v) == size for v in (x, y, by, btx)):
        raise ValueError("Final vectors do not match the sampled grid")
    if not residual >= 0 or not mu > beta_gap or not hs-mu**2 < beta_gap**2:
        raise ValueError("Unverified final residual or sampled spectral gap")
    root_two = arb(2).sqrt()
    norm_r = residual.upper().sqrt().upper()
    if norm_r.is_zero():
        scale_exponent = 0
    else:
        m, e = norm_r.man_exp()
        scale_exponent = int(e)+int(m).bit_length()
    scale = arb((1, scale_exponent))
    scaled_residual_squared = residual/scale**2
    initial = {key: pack(value) for key, value in {
        'rayleigh': mu, 'residual_squared': residual, 'beta': beta_gap,
        'norm_upper': hs.sqrt().upper(),
        'compression_ceiling': _load_bounds().compression_ceiling(mu, residual, beta_gap, hs.sqrt()),
    }.items()}
    head_snapshot = singleton_head(operator, x, y, sx, sy)
    with ctx.workprec(options.projection_bits):
        h, columns, quadrature_error, truncation_error = make_columns(options, operator.last)
        rank = len(columns)
        gu, gv = arb_mat(rank, rank), arb_mat(rank, rank)
        w = [arb(0) for _ in range(2*rank)]
        d = [arb(0) for _ in range(2*rank)]
        initial.update(proxy_shift=pack((mu+0).mid()),
                       scaled_residual_squared=pack(scaled_residual_squared+0),
                       proxy_error=pack((quadrature_error+truncation_error).upper()))
    processed_nodes, feature_entries, offset, expected_a = 0, 0, 0, 1
    for group in operator.groups:
        check_time()
        if group.a != expected_a or group.count != len(group.nodes) or group.count != len(group.rootweights):
            raise ValueError("Capture requires whole consecutive dyadic counting-rule cells")
        expected_a *= 2
        active = [j for j, (_, _, cutoff) in enumerate(columns) if group.a < cutoff]
        if active:
            # Subtract with the full verifier context, THEN rescale, THEN round.
            normalized = []
            for k in range(group.count):
                i = offset+k
                qx, qy = x[i]/sx/root_two, y[i]/sy/root_two
                rx = (by[i]/sy-mu*x[i]/sx)/root_two/scale
                ry = (btx[i]/sx-mu*y[i]/sy)/root_two/scale
                normalized.append((qx, qy, rx, ry))
            with ctx.workprec(options.projection_bits):
                rows_u, rows_v = [], []
                for node, weight in zip(group.nodes, group.rootweights):
                    if not node >= group.a or not node <= 2*group.a-1 or not weight > 0:
                        raise ValueError("Sampled node/weight enclosure leaves its counting cell")
                    pair = [feature_pair(node, weight, columns[j][1], h) for j in active]
                    rows_u.append([uv[0] for uv in pair])
                    rows_v.append([uv[1] for uv in pair])
                u, v = arb_mat(rows_u), arb_mat(rows_v)
                values = arb_mat([[entry+0 for entry in row] for row in normalized])
                # Reuse the cached feature matrices for both Gram and projection sums.
                utu, vtv = u.transpose()*u, v.transpose()*v
                up, vp = u.transpose()*values, v.transpose()*values
                for i, ii in enumerate(active):
                    w[ii] += up[i, 0]
                    w[ii+rank] += vp[i, 1]
                    d[ii] += up[i, 2]
                    d[ii+rank] += vp[i, 3]
                    for j, jj in enumerate(active):
                        gu[ii, jj] += utu[i, j]
                        gv[ii, jj] += vtv[i, j]
            processed_nodes += group.count
            feature_entries += group.count*len(active)
        offset += group.count
    if offset != size or expected_a-1 != operator.last:
        raise ValueError("Grid size or final counting integer mismatch")
    check_time()
    with ctx.workprec(options.projection_bits):
        result = {
            'format': 'sampled-resolvent-projections-exact-balls-v1',
            'status': 'captured_proof_inputs_no_endpoint_applied',
            'verification_bits': verification_bits, 'options': asdict(options),
            'rank': rank, 'residual_scale_exponent': scale_exponent,
            'grid_size': size, 'last_integer': operator.last,
            'columns': [{'ell': ell, 'cutoff_integer': cutoff} for ell, _, cutoff in columns],
            'quadrature_error': pack(quadrature_error), 'truncation_error': pack(truncation_error),
            'gram_u': _matrix_pack(gu), 'gram_v': _matrix_pack(gv),
            'trial_projections': [pack(v) for v in w],
            'scaled_residual_projections': [pack(v) for v in d],
            'processed_nodes': processed_nodes, 'feature_entries_per_orientation': feature_entries,
            'normalized_singleton_head': head_snapshot,
            'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (Path(__file__), Path(__file__).with_name('bounds.py'))},
            **initial,
        }
    try:
        check_time()
        result['small_solve'] = solve_payload(result)
    except (ArithmeticError, ValueError, ZeroDivisionError, TimeoutError) as error:
        # Captured inputs remain available for a later small scalar solve.
        result['small_solve'] = {'status': 'not_completed', 'reason': str(error)}
    result['capture_seconds'] = time.monotonic()-began
    return result
