"""Recompute the large products and feature projections from the exact trial."""
import argparse
from pathlib import Path
import sys

from common import HERE, module, read, write, digest

sys.path.insert(0,str(HERE/'engine/gaussian'))
sys.path.insert(0,str(HERE/'engine/fast_products'))
import certify_fast
from near_midpoint_kernel import NearMidpointKernel

projection=module('features','engine/laplace_capture/projections.py')


def replay(source,witness,output,bits=None,workers=1):
    original=read(source)
    if 'witness_sha256' in original:
        assert digest(witness)==original['witness_sha256']
    keys=['order','exponent','head','terms','bits','adaptive','comparison',
          'rho_numerator','rho_denominator','decay_numerator','decay_denominator']
    parameters={k:original[k] for k in keys}
    if bits is not None:
        assert bits>=original['bits'], 'Replay precision must be at least the recorded precision.'
        parameters['bits']=bits
    options=dict(original['residual_resolvent_capture']['options'])
    options.pop('absolute_deadline_epoch',None)
    options['max_capture_seconds']=max(180.0,options.get('max_capture_seconds',180.0))
    def construct(*args,**kwargs):
        return NearMidpointKernel(*args,**kwargs,far_remainder_base=6,
            midpoint_far=True,midpoint_near_numerator=True,midpoint_near_denominator=True)
    original_kernel,original_capture=certify_fast.FastKernel,certify_fast.CAPTURE
    certify_fast.FastKernel=construct
    certify_fast.CAPTURE=lambda *args:projection.capture(*args,options=options)
    try:
        result,_=certify_fast.run(**parameters,candidate_file=str(witness),
            steps=0,threads=1,workers=workers,evaluation='cached',return_witness=False)
    finally:
        certify_fast.FastKernel,certify_fast.CAPTURE=original_kernel,original_capture
    assert result['nodes']==original['nodes']
    assert [tuple(row) for row in result['quadrature_records']]==[tuple(row) for row in original['quadrature_records']]
    assert result['residual_resolvent_capture']['status']=='captured_proof_inputs_no_endpoint_applied'
    result['witness_sha256']=digest(witness)
    write(output,result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('witness',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--bits',type=int)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    replay(args.source,args.witness,args.output,args.bits,args.workers)
