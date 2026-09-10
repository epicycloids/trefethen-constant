"""Gaussian products with far remainder proportional to (p+1)6^-p.

The seven nearby source scales are evaluated by partial fractions. The
remaining terms use the geometric estimate proved in the paper.
"""
from flint import arb, arb_poly, acb_poly
from compact_kernel import CompactKernel
from kernel import q, scaled_coefficients


class SixthKernel(CompactKernel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.minimum_terms = max(group.count for group in self.source_groups)
        self._check_terms(self.terms)

    def _check_terms(self, terms):
        # The inherited evaluator uses the global Arb series cap.  This
        # conservative bound keeps every cached near inverse within that cap.
        if terms < self.minimum_terms:
            raise ValueError(f'terms={terms} must be at least maximum source '
                             f'order {self.minimum_terms} for the inherited evaluator')

    def product(self, values, transpose=False, fast=None, terms=None):
        self._check_terms(self.terms if terms is None else terms)
        return super().product(values, transpose, fast, terms)

    def _far_remainder(self, terms):
        return q(6)**(-terms)*(terms+1)

    def _evaluate_far(self, polynomial, points, algorithm):
        return polynomial.evaluate(points,algorithm=algorithm)

    def accumulate(self,levels,numerators,prefixes,suffixes,variations,inverse_variations,
                   terms,algorithm,transpose):
        result=[]
        remainder=self._far_remainder(terms)
        native_algorithm='fast' if algorithm=='cached' else algorithm
        for level in levels:
            target=self.groups[level]
            a=target.a
            answer=[q(0) for _ in target.nodes]
            # Exact interactions with the seven nearby source scales.
            for source_level,forward,complex_coefficients,real_arguments,real_coefficients in self.near[level]:
                n=numerators[source_level]
                if algorithm=='cached':
                    ratio=q(a,self.source_groups[source_level].a)
                    scaled=scaled_coefficients(n.coeffs(),ratio)
                if transpose:
                    nv=(self.near_evaluators[level][1].evaluate(arb_poly(scaled))
                        if algorithm=='cached' else n.evaluate(real_arguments,algorithm=algorithm))
                    for i in range(target.count):
                        answer[i]+=nv[i]*real_coefficients[i]+nv[i+target.count]*real_coefficients[i+target.count]
                else:
                    nv=(self.near_evaluators[level][0].evaluate(acb_poly(scaled))
                        if algorithm=='cached' else acb_poly(n.coeffs()).evaluate(forward,algorithm=algorithm))
                    for i,(value,factor) in enumerate(zip(nv,complex_coefficients)):
                        answer[i]+=(value*factor).imag
            # All source scales b<=a/16, hence y<a/8.
            if level>=4:
                moments=scaled_coefficients(prefixes[level-4],q(1,8))
                polynomial=arb_poly(moments)
                if transpose:
                    low=[-1/x for x in target.minus]
                    high=[-1/x for x in target.plus]
                    f=self._evaluate_far(polynomial,low+high,native_algorithm)
                    for i in range(target.count):
                        answer[i]+=q(2,a*a)*(f[i]/target.minus[i]-f[i+target.count]/target.plus[i])/(target.plus[i]-target.minus[i])
                else:
                    arguments=[-1/x for x in target.forward]
                    f=self._evaluate_far(acb_poly(moments),arguments,native_algorithm)
                    for i,(value,z) in enumerate(zip(f,target.forward)):
                        answer[i]+=-q(2,a*a)*(value/z).imag/z.imag
                error=(q(128,9*a*a)*remainder*variations[level-4]).upper()
                for i in range(target.count):
                    answer[i]+=arb(0,error)
            # All source scales b>=16a, hence y>=16a.
            if level+4<len(self.source_groups):
                moments=scaled_coefficients(suffixes[level+4],q(1,16))
                polynomial=arb_poly(moments)
                if transpose:
                    low=[-x for x in target.minus]
                    high=[-x for x in target.plus]
                    f=self._evaluate_far(polynomial,low+high,native_algorithm)
                    for i in range(target.count):
                        answer[i]+=2*(target.plus[i]*f[i+target.count]-target.minus[i]*f[i])/(target.plus[i]-target.minus[i])
                else:
                    f=self._evaluate_far(acb_poly(moments),[-x for x in target.forward],native_algorithm)
                    for i,(value,z) in enumerate(zip(f,target.forward)):
                        answer[i]+=2*(z*value).imag/z.imag
                error=(q(32,9)*remainder*inverse_variations[level+4]).upper()
                for i in range(target.count):
                    answer[i]+=arb(0,error)
            result.extend(w*v for w,v in zip(target.rootweights,answer))
        return result
