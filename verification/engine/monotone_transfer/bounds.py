"""Endpoint evaluation of a lifted Rayleigh quotient and its Temple bound."""
from flint import arb


def rayleigh_bounds(sampled_lower, sampled_upper, gram_lower, gram_upper,
                    mixed_error_upper):
    """Enclose s+(s*g+e)/(s*s+g) on a rectangle, with |e|<=M.

    Require 0<s_lower<=s_upper, 0<=g_lower<=g_upper, and
    0<=M<=s_lower**3/2. Supplied endpoint balls are rounded outward.
    """
    sl, su = arb(sampled_lower).lower(), arb(sampled_upper).upper()
    gl, gu = arb(gram_lower).lower(), arb(gram_upper).upper()
    mixed = arb(mixed_error_upper).upper()
    if not (0 < sl <= su and 0 <= gl <= gu and mixed >= 0):
        raise ValueError('Require a positive sampled interval, nonnegative Gram interval, and nonnegative mixed bound')
    margin = (sl**3/2-mixed).lower()
    if margin < 0:
        raise ValueError('The sufficient monotonicity condition M<=s_lower**3/2 is unproved')
    dl, du = sl*sl+gl, su*su+gu
    lower = (sl+(sl*gl-mixed)/dl).lower()
    upper = (su+(su*gu+mixed)/du).upper()
    if not lower <= upper:
        raise ArithmeticError('The Rayleigh bounds do not intersect')
    return lower, upper, {
        'sampled_lower_used': sl, 'sampled_upper_used': su,
        'gram_lower_used': gl, 'gram_upper_used': gu,
        'mixed_error_upper_used': mixed,
        'monotonicity_margin_lower': margin,
        'lift_norm_squared_lower': dl.lower(),
        'lift_norm_squared_upper': du.upper(),
        'lift_rayleigh_lower': lower, 'lift_rayleigh_upper': upper,
    }


def transfer(sampled_lower, sampled_upper, gram_lower, gram_upper,
             mixed_error_upper, lift_residual_squared_upper,
             hilbert_schmidt_squared_upper):
    """Add the existing Temple estimate for an unnormalized lifted vector.

    The caller certifies the Rayleigh representation, the unnormalized
    squared residual bound E, and the finite matrix's squared HS bound F.
    This function checks the scalar sign and spectral-gap conditions.
    """
    lower, upper, details = rayleigh_bounds(
        sampled_lower, sampled_upper, gram_lower, gram_upper, mixed_error_upper)
    residual = arb(lift_residual_squared_upper).upper()
    hs = arb(hilbert_schmidt_squared_upper).upper()
    if residual < 0 or hs <= 0 or lower <= 0:
        raise ValueError('Require a nonnegative residual, positive HS bound and positive Rayleigh lower bound')
    beta_squared = (hs-lower*lower).upper()
    if beta_squared < 0:
        raise ValueError('The Rayleigh lower bound exceeds the supplied HS ceiling')
    beta = beta_squared.sqrt().upper()
    gap = (lower-beta).lower()
    if gap <= 0:
        raise ValueError('The Rayleigh lower bound must exceed the remaining spectral ceiling')
    correction = (residual/(details['lift_norm_squared_lower']*gap)).upper()
    finite_upper = (upper+correction).upper()
    return lower, finite_upper, {**details,
        'lift_residual_squared_upper_used': residual,
        'finite_hilbert_schmidt_squared_upper': hs,
        'finite_remaining_spectrum_upper': beta,
        'finite_spectral_gap_lower': gap,
        'lift_temple_correction': correction,
        'finite_sigma_lower': lower, 'finite_sigma_upper': finite_upper,
    }
