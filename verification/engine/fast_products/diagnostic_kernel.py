"""Far remainder and interval polynomial evaluation options."""
from sixth_kernel import SixthKernel
from midpoint_evaluation import evaluate
from kernel import q


class DiagnosticKernel(SixthKernel):
    def __init__(self,*args,far_remainder_base=4,midpoint_far=False,**kwargs):
        if far_remainder_base not in [4,6]:
            raise ValueError('far remainder base must be 4 or 6')
        self.far_remainder_base = far_remainder_base
        self.midpoint_far = bool(midpoint_far)
        super().__init__(*args,**kwargs)

    def _far_remainder(self,terms):
        return q(self.far_remainder_base)**(-terms)*(terms+1)

    def _evaluate_far(self,polynomial,points,algorithm):
        if self.midpoint_far:
            return evaluate(polynomial,points,algorithm)
        return super()._evaluate_far(polynomial,points,algorithm)
