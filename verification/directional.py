"""Directional perturbation of the captured projected resolvent."""
from flint import arb, arb_mat, ctx
from common import module, pack, unpack
projection = module('features', 'engine/laplace_capture/projections.py')


def enclose(payload, proxy_error, left_squared, right_squared,
            compression_ceiling=None, solve_bits=512):
    """Require the captured real dilation with separately unit trial halves.

    Its two residual halves are individually orthogonal to the corresponding
    trial halves. The caller supplies their unhalved squared norms and a
    certified error for the unchanged captured feature operator.
    """
    assert solve_bits >= 256
    assert payload['status'] == 'captured_proof_inputs_no_endpoint_applied'
    assert payload['format'] == 'sampled-resolvent-projections-exact-balls-v1'
    precision = max(int(payload['verification_bits']), solve_bits)
    with ctx.workprec(precision):
        mu, residual = map(unpack, (payload['rayleigh'], payload['residual_squared']))
        left, right, delta = map(arb, (left_squared, right_squared, proxy_error))
        assert residual >= 0 and left.upper() >= 0 and right.upper() >= 0 and delta >= 0
        assert ((left+right)/2-residual).contains(0)
        delta = delta.upper()
        original_kappa = unpack(payload['compression_ceiling']).upper()
        kappa = original_kappa
        if compression_ceiling is not None:
            candidate = arb(compression_ceiling)
            assert candidate.is_finite()
            kappa = min(kappa, candidate.upper())
        c = unpack(payload['proxy_shift'])
        assert c.is_exact() and c > 0
        gap_c = (c-kappa).lower()
        gap_mu = (mu.lower()-kappa).lower()
        assert gap_c > delta and gap_mu > 0
        n = int(payload['rank'])
        assert 0 < n <= 256
        assert len(payload['trial_projections']) == len(payload['scaled_residual_projections']) == 2*n
        assert len(payload['gram_u']) == len(payload['gram_v']) == n
        assert all(len(row) == n for row in payload['gram_u']+payload['gram_v'])
        scale = arb((1, int(payload['residual_scale_exponent'])))
        with ctx.workprec(solve_bits):
            gu, gv = map(projection._matrix_unpack, (payload['gram_u'], payload['gram_v']))
            w = arb_mat([[unpack(z)] for z in payload['trial_projections']])
            d = arb_mat([[unpack(z)] for z in payload['scaled_residual_projections']])
            gram = arb_mat(2*n, 2*n)
            exchange = arb_mat(2*n, 2*n)
            for i in range(n):
                exchange[i,i+n] = exchange[i+n,i] = 1
                for j in range(n):
                    gram[i,j], gram[i+n,j+n] = gu[i,j], gv[i,j]
            projected = gram-w*w.transpose()
            answer = (c*exchange-projected).solve(d, algorithm='precond')
            answer_data = [pack(answer[i,0]) for i in range(2*n)]
        # Decode the same captured balls and enclosed answer at full scalar
        # precision before subtracting the directional projection terms.
        t = list(map(unpack, answer_data))
        dv = list(map(unpack, payload['scaled_residual_projections']))
        wv = list(map(unpack, payload['trial_projections']))
        s = sum((wv[i]*t[i] for i in range(2*n)), arb(0))
        directional = []
        for offset, norm2, matrix in ((0,left,payload['gram_u']),
                                      (n,right,payload['gram_v'])):
            dr = sum((dv[offset+i]*t[offset+i] for i in range(n)), arb(0))
            wpart = sum((wv[offset+i]*t[offset+i] for i in range(n)), arb(0))
            gt = sum((t[offset+i]*unpack(matrix[i][j])*t[offset+j]
                      for i in range(n) for j in range(n)), arb(0))
            value = (norm2/2+scale**2*(2*dr+gt-2*s*wpart+s**2/2))/c**2
            assert value.upper() >= 0
            directional.append(value)
        nu_left, nu_right = directional
        nu = nu_left+nu_right
        phi = (residual+scale**2*sum((dv[i]*t[i] for i in range(2*n)), arb(0)))/c
        assert phi.upper() >= 0
        linear_allowance = (2*delta*(max(arb(0),nu_left.upper())
                                      *max(arb(0),nu_right.upper())).sqrt()).upper()
        quadratic_allowance = (delta**2*max(arb(0),nu.upper())/gap_c).upper()
        shift_gap = (min(c,mu.lower())-kappa).lower()
        assert shift_gap > 0
        shift_allowance = (residual.upper()*abs(c-mu).upper()/shift_gap**2).upper()
        nonlinear = (residual.upper()**2/gap_mu**3).upper()
        lower = max(mu.lower(), (mu.lower()+phi.lower()-linear_allowance
                                 -shift_allowance-nonlinear).lower())
        upper = (mu.upper()+phi.upper()+linear_allowance
                 +quadratic_allowance+shift_allowance).upper()
        assert lower <= upper
        values = {
            'lower': lower, 'upper': upper, 'proxy_quadratic': phi,
            'resolvent_left_squared': nu_left, 'resolvent_right_squared': nu_right,
            'resolvent_norm_squared': nu, 'linear_allowance_upper': linear_allowance,
            'quadratic_allowance_upper': quadratic_allowance,
            'true_shift_allowance_upper': shift_allowance,
            'nonlinear_allowance_upper': nonlinear,
            'proxy_error_upper': delta, 'saved_shift': c,
            'capture_compression_ceiling_upper': original_kappa,
            'compression_ceiling_upper': kappa,
            'saved_shift_gap_lower': gap_c, 'rayleigh_gap_lower': gap_mu}
        return {'status': 'certified_directional_resolvent_enclosure',
            'solve_bits': solve_bits, 'arithmetic_bits': precision,
            'raw_rayleigh': payload['rayleigh'], 'raw_residual_squared': payload['residual_squared'],
            'small_solution': answer_data,
            **{key: pack(value) for key,value in values.items()}}
