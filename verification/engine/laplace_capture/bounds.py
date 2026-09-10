"""Scalar transfer for a residual-weighted finite-rank resolvent.

All inputs must refer to the same operator, unit trial vector, and residual,
as specified in ``enclose``.
"""
from flint import arb


def compression_ceiling(mu, residual_squared, beta, norm_upper):
    """Upper bound for lambda_max(Q H Q) on q-perp from a spectral gap."""
    mu, residual_squared, beta, norm_upper = map(
        arb, (mu, residual_squared, beta, norm_upper))
    b, u = beta.upper(), norm_upper.upper()
    gap = (mu - b).lower()
    if not gap > 0 or not residual_squared >= 0 or not u >= b:
        raise ValueError("Require mu > beta, R >= 0, and u >= beta")
    eta = residual_squared.upper() / (gap * gap)
    return (b + (u - b) * eta).upper()


def enclose(mu, residual_squared, kappa, proxy_error, proxy_value,
            proxy_shift=None):
    """Enclose the top eigenvalue from a certified proxy resolvent quadratic.

    mu encloses the exact Rayleigh value; R encloses ||Hq-mu*q||^2.
    kappa bounds lambda_max(QHQ), and delta=proxy_error bounds ||H-Htilde||.
    proxy_value must enclose <r,(c-Q Htilde Q)^(-1) r>, at the shift c
    supplied as proxy_shift. When omitted, c is the exact Rayleigh value.
    All inputs refer to the same exact unit q and exact residual r.
    """
    mu, residual_squared, kappa, proxy_error, proxy_value = map(
        arb, (mu, residual_squared, kappa, proxy_error, proxy_value))
    if not residual_squared >= 0 or not proxy_error >= 0:
        raise ValueError("Require nonnegative squared residual and proxy error")
    r = residual_squared.upper()
    k, delta = kappa.upper(), proxy_error.upper()
    g = (mu - k).lower()
    if not g > delta:
        raise ValueError("Require mu-kappa > proxy_error")
    operator_allowance = r * delta / (g * (g - delta))
    nonlinear_allowance = r * r / (g * g * g)
    shift_allowance = arb(0)
    if proxy_shift is not None:
        c = arb(proxy_shift)
        shifted_gap = min(mu.lower(), c.lower()) - k - delta
        if not shifted_gap > 0:
            raise ValueError("Proxy shift must lie above kappa+proxy_error")
        shift_allowance = r * abs(c - mu).upper() / shifted_gap**2
    allowance = operator_allowance + shift_allowance
    return {
        "lower": (mu + proxy_value - allowance - nonlinear_allowance).lower(),
        "upper": (mu + proxy_value + allowance).upper(),
        "operator_allowance": operator_allowance.upper(),
        "nonlinear_allowance": nonlinear_allowance.upper(),
        "shift_allowance": shift_allowance.upper(),
    }
