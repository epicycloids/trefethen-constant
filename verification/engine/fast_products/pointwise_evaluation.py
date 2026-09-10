"""Separate input uncertainty at each point, including cached midpoint trees.

The proof is the same coefficient and segment-derivative inequality as in
the paper, with a separate modulus bound for each argument.
Positive radius polynomials are evaluated by outward Horner arithmetic at
128 bits; this changes tightness only, never the direction of enclosure.
"""
from flint import arb, acb, arb_poly, acb_poly, ctx
from compact_kernel import ROOT
from evaluation import EvaluationTree
from midpoint_evaluation import radius


class PointwiseBounds:
    def __init__(self,points,bound_bits=128):
        self.bound_bits = bound_bits
        old = ctx.prec
        try:
            ctx.prec = bound_bits
            self.moduli = [abs(z).upper() for z in points]
            self.radii = [radius(z) for z in points]
        finally:
            ctx.prec = old

    def errors(self,coefficients):
        old = ctx.prec
        try:
            ctx.prec = self.bound_bits
            error_poly = arb_poly([radius(c) for c in coefficients])
            derivative_poly = arb_poly([k*abs(c.mid()).upper() for k,c in enumerate(coefficients)][1:])
            errors = error_poly.evaluate(self.moduli,algorithm='iter')
            derivatives = derivative_poly.evaluate(self.moduli,algorithm='iter')
            return [(e+r*d).upper() for e,r,d in zip(errors,self.radii,derivatives)]
        finally:
            ctx.prec = old


def widen(answers,errors,complex_values):
    result = []
    for answer,error in zip(answers,errors):
        ball = arb(0,error)
        result.append(answer+(acb(ball,ball) if complex_values else ball))
    return result


def evaluate(polynomial,points,algorithm='fast',bound_bits=128):
    if not points:
        return []
    complex_values = isinstance(polynomial,acb_poly) or any(isinstance(z,acb) for z in points)
    poly_type = acb_poly if complex_values else arb_poly
    coefficients = polynomial.coeffs()
    answers = poly_type([c.mid() for c in coefficients]).evaluate([z.mid() for z in points],algorithm=algorithm)
    errors = PointwiseBounds(points,bound_bits).errors(coefficients)
    return widen(answers,errors,complex_values)


class PointwiseEvaluationTree:
    def __init__(self,nodes,max_degree,complex_values=False,leaf_size=16,bound_bits=128):
        self.complex_values = complex_values
        self.poly = acb_poly if complex_values else arb_poly
        self.bounds = PointwiseBounds(nodes,bound_bits)
        self.tree = EvaluationTree([z.mid() for z in nodes],max_degree,complex_values,leaf_size)

    def evaluate(self,polynomial):
        coefficients = polynomial.coeffs()
        answers = self.tree.evaluate(self.poly([c.mid() for c in coefficients]))
        return widen(answers,self.bounds.errors(coefficients),self.complex_values)
