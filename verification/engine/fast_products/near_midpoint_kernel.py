"""Midpoint propagation for near numerators and denominators."""
import time
from flint import acb
from diagnostic_kernel import DiagnosticKernel
from evaluation import EvaluationTree
from kernel import q
from pointwise_evaluation import evaluate, PointwiseEvaluationTree


class NearMidpointKernel(DiagnosticKernel):
    def __init__(self,*args,midpoint_near_numerator=True,
                 midpoint_near_denominator=True,**kwargs):
        self.midpoint_near_numerator = bool(midpoint_near_numerator)
        self.midpoint_near_denominator = bool(midpoint_near_denominator)
        super().__init__(*args,**kwargs)

    def near_coefficients(self,levels):
        values = []
        for level in levels:
            n = self.groups[level].count
            for source_level,forward,real_arguments in self.near_arguments(level):
                source = self.source_groups[source_level]
                low,high = real_arguments[:n],real_arguments[n:]
                if self.midpoint_near_denominator:
                    real_denominators = evaluate(source.denominator,real_arguments)
                    complex_denominators = evaluate(source.complex_denominator,forward)
                else:
                    real_denominators = source.denominator.evaluate(real_arguments,algorithm='fast')
                    complex_denominators = source.complex_denominator.evaluate(forward,algorithm='fast')
                factor = q(2,source.a*source.a)
                real_coefficients = ([factor/((h-l)*d) for l,h,d in zip(low,high,real_denominators[:n])]+
                                     [-factor/((h-l)*d) for l,h,d in zip(low,high,real_denominators[n:])])
                complex_coefficients = [-factor/(d*z.imag) for d,z in zip(complex_denominators,forward)]
                assert all(v.is_finite() for v in real_coefficients+complex_coefficients)
                values.extend(real_coefficients)
                for coefficient in complex_coefficients:
                    values.extend([coefficient.real,coefficient.imag])
        return values

    def set_target_groups(self,groups):
        assert len(groups) == len(self.source_groups)
        assert all(a.a == b.a for a,b in zip(groups,self.source_groups))
        started = time.monotonic()
        self.groups = groups
        self.output_size = sum(g.count for g in groups)
        self.near = []
        self.near_evaluators = []
        if self.workers > 1:
            from parallel import fork_map,ranges_by_count
            ranges = ranges_by_count(self.groups,self.workers)
            parts = fork_map(self.near_coefficients,ranges)
        else:
            ranges = [range(len(self.groups))]
            parts = [self.near_coefficients(ranges[0])]
        for levels,values in zip(ranges,parts):
            offset = 0
            for level in levels:
                n = self.groups[level].count
                blocks = []
                for source_level in range(max(0,level-3),min(len(self.source_groups),level+4)):
                    real_coefficients = values[offset:offset+2*n]
                    offset += 2*n
                    complex_coefficients = [acb(values[offset+2*i],values[offset+2*i+1])
                                            for i in range(n)]
                    offset += 2*n
                    blocks.append((source_level,(),complex_coefficients,(),real_coefficients))
                self.near.append(blocks)
            assert offset == len(values)
        del parts
        near_finished = time.monotonic()
        tree = PointwiseEvaluationTree if self.midpoint_near_numerator else EvaluationTree
        for level,group in enumerate(self.groups):
            maximum = max(self.source_groups[i].count
                          for i in range(max(0,level-3),min(len(self.source_groups),level+4)))-1
            self.near_evaluators.append((tree(group.forward,maximum,complex_values=True),
                                         tree(group.minus+group.plus,maximum)))
        return {'near_cache_seconds':near_finished-started,
                'evaluation_cache_seconds':time.monotonic()-near_finished}
