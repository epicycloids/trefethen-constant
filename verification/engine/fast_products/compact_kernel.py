"""Cached Gaussian products with unused evaluation geometry omitted.

The inherited product never reads the explicit near-field argument lists in
cached mode.  Its denominator coefficients and all far-region arithmetic
are unchanged.  Cache degrees are chosen from the seven actual neighboring
sources rather than the maximum degree anywhere in the section.
"""
import sys
import time
from pathlib import Path
from flint import acb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'gaussian'))
from kernel import FastKernel
from evaluation import EvaluationTree


class CompactKernel(FastKernel):
    def __init__(self, *args, **kwargs):
        kwargs['evaluation'] = 'cached'
        super().__init__(*args, **kwargs)

    def set_target_groups(self, groups):
        assert len(groups) == len(self.source_groups)
        assert all(a.a == b.a for a, b in zip(groups, self.source_groups))
        started = time.monotonic()
        self.groups = groups
        self.output_size = sum(g.count for g in groups)
        self.near = []
        self.near_evaluators = []
        if self.workers > 1:
            from parallel import fork_map, ranges_by_count
            ranges = ranges_by_count(self.groups, self.workers)
            parts = fork_map(self.near_coefficients, ranges)
        else:
            ranges = [range(len(self.groups))]
            parts = [self.near_coefficients(ranges[0])]
        for levels, values in zip(ranges, parts):
            offset = 0
            for level in levels:
                n = self.groups[level].count
                blocks = []
                for source_level in range(max(0, level-3), min(len(self.source_groups), level+4)):
                    real_coefficients = values[offset:offset+2*n]
                    offset += 2*n
                    complex_coefficients = [acb(values[offset+2*i], values[offset+2*i+1])
                                            for i in range(n)]
                    offset += 2*n
                    blocks.append((source_level, (), complex_coefficients, (), real_coefficients))
                self.near.append(blocks)
            assert offset == len(values)
        del parts
        near_finished = time.monotonic()
        for level, group in enumerate(self.groups):
            maximum = max(self.source_groups[i].count
                          for i in range(max(0, level-3), min(len(self.source_groups), level+4)))-1
            self.near_evaluators.append((
                EvaluationTree(group.forward, maximum, complex_values=True),
                EvaluationTree(group.minus+group.plus, maximum)))
        return {'near_cache_seconds': near_finished-started,
                'evaluation_cache_seconds': time.monotonic()-near_finished}

    def product(self, values, transpose=False, fast=None, terms=None):
        assert fast is None, 'CompactKernel supports cached evaluation only'
        return super().product(values, transpose, fast, terms)
