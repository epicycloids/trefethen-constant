"""Recompute a certificate from an untrusted exact dyadic witness.

No eigenvalue search is performed. The quadrature, all final products,
residual, spectral gaps and outward decimal endpoints are recomputed.
"""
import argparse
import hashlib
import json
from pathlib import Path
from certify_fast import run

PARAMETERS=['order','exponent','head','terms','bits','adaptive','comparison',
            'rho_numerator','rho_denominator','decay_numerator','decay_denominator',
            'evaluation']


def replay(source,witness,bits=0,workers=1):
    original=json.loads(source.read_text())
    parameters={key:original[key] for key in PARAMETERS}
    if bits:
        parameters['bits']=bits
    parameters.update(steps=0,threads=1,workers=workers,
                      candidate_file=str(witness),return_witness=False)
    result,_=run(**parameters)
    result['input_result_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    result['replay_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('witness',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--bits',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    result=replay(args.source,args.witness,args.bits,args.workers)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
