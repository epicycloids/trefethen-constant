"""Interval polynomial evaluation with input uncertainty bounded separately.

For z in its input ball, R bounds |z|.  If m_k and z0 are exact dyadic
midpoints, the perturbation from evaluating sum m_k*z0**k is at most

    sum rad(c_k)*R**k + rad(z)*sum k*abs(m_k)*R**(k-1).

Complex rectangular balls use their enclosing disk radii.  FLINT's fast
evaluation still encloses all arithmetic on the exact midpoint inputs.

"""
from flint import arb, acb, arb_poly, acb_poly


def radius(value):
    if isinstance(value,acb):
        return (value.real.rad()**2+value.imag.rad()**2).sqrt().upper()
    return value.rad().upper()


def nonnegative_horner(coefficients,argument):
    result = arb(0)
    for coefficient in reversed(coefficients):
        result = result*argument+coefficient
    return result.upper()


def evaluate(polynomial,points,algorithm='fast'):
    if not points:
        return []
    complex_values = isinstance(polynomial,acb_poly) or any(isinstance(z,acb) for z in points)
    poly_type = acb_poly if complex_values else arb_poly
    coefficients = polynomial.coeffs()
    midpoints = [c.mid() for c in coefficients]
    maximum = max(abs(z).upper() for z in points)
    coefficient_error = nonnegative_horner([radius(c) for c in coefficients],maximum)
    derivative_bound = nonnegative_horner([k*abs(c).upper() for k,c in enumerate(midpoints)][1:],maximum)
    answers = poly_type(midpoints).evaluate([z.mid() for z in points],algorithm=algorithm)
    result = []
    for answer,point in zip(answers,points):
        error = (coefficient_error+radius(point)*derivative_bound).upper()
        ball = arb(0,error)
        result.append(answer+(acb(ball,ball) if complex_values else ball))
    return result
