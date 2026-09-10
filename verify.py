"""Verify the current Trefethen-constant interval."""
import argparse
from fractions import Fraction
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parent
CERT=ROOT/'certificate'
sys.path.insert(0,str(ROOT/'verification'))
from common import read,write,digest


def integrity():
    manifest=read(CERT/'integrity.json')
    for relative,expected in manifest['files'].items():
        path=ROOT/relative
        assert path.is_file() and digest(path)==expected,relative
    endpoint=read(CERT/'endpoints.json')
    scale=int(endpoint['decimal_denominator'])
    assert scale==10**(len(str(scale))-1)
    lower,upper=[Fraction(int(endpoint['decimal_'+side+'_numerator']),scale)
                 for side in ('lower','upper')]
    assert lower<upper and upper-lower==Fraction(endpoint['decimal_interval_width'])
    assert lower==Fraction(endpoint['decimal_lower']) and upper==Fraction(endpoint['decimal_upper'])
    assert (upper-lower)*scale==int(endpoint['decimal_width_numerator'])
    digits=(CERT/'digits.txt').read_text().strip()
    places=endpoint['common_decimal_places']
    assert len(digits.split('.')[1])==places
    assert endpoint['decimal_lower'].startswith(digits) and endpoint['decimal_upper'].startswith(digits)
    assert endpoint['decimal_lower'][len(digits)]!=endpoint['decimal_upper'][len(digits)]
    witness=read(CERT/'witness.json')
    assert read(CERT/'sampled.json')['witness_sha256']==witness['sha256']
    combined=hashlib.sha256()
    size=0
    for part in witness['parts']:
        path=CERT/part['file']
        assert path.stat().st_size==part['bytes']<50_000_000
        assert manifest['files']['certificate/'+part['file']]==part['sha256']
        with path.open('rb') as handle:
            for chunk in iter(lambda:handle.read(1024*1024),b''):
                combined.update(chunk)
                size+=len(chunk)
    assert size==witness['bytes'] and combined.hexdigest()==witness['sha256']
    return endpoint


def assemble_witness(output):
    manifest=read(CERT/'witness.json')
    if output.exists() and digest(output)==manifest['sha256']:
        return output
    with output.open('wb') as target:
        for part in manifest['parts']:
            with (CERT/part['file']).open('rb') as source:
                shutil.copyfileobj(source,target,1024*1024)
    assert digest(output)==manifest['sha256']
    return output


def arithmetic(endpoint,work,recompute=False,raw_path=None,bits=8192):
    from flint import ctx
    from common import geometry,module
    import computation
    import spectral_compression
    started=time.monotonic()
    ctx.prec,ctx.threads=bits,1
    raw_path=raw_path or CERT/'sampled.json'
    raw,scalar,comp,proxy=[read(path) for path in
        [raw_path,CERT/'scalars.json',CERT/'compression.json',CERT/'resolvent.json']]
    if recompute:
        defects=module('scalar_defects','engine/fast_products/scalar_defects.py')
        scalar=defects.compute(raw_path,scalar['bits'],tuple(scalar['powers']))
        write(work/'scalars.json',scalar)
    ctx.prec,ctx.threads=bits,1
    records=geometry(raw,scalar)
    mass,compression_details=spectral_compression.certify(comp,records,scalar['cells'])
    context,small=computation.prepare(raw,scalar,comp['mass_lower'],proxy['error'],bits)
    if recompute:
        batches=[]
        for start in range(0,len(scalar['cells']),32):
            batch=computation.gram_batch(raw,scalar,context,start)
            batches.append(batch)
            write(work/f'gram-{start}.json',batch)
            print(f"Gram cells {start+1}–{batch['stop']} of {len(scalar['cells'])}",flush=True)
        gram={'context':context,'context_sha256':computation.context_hash(context),'batches':batches}
        write(work/'gram.json',gram)
    else:
        gram=read(CERT/'gram.json')
    result=computation.finish(raw,scalar,context,gram,endpoint['decimal_denominator'],bits)
    key=lambda side: 'decimal_'+side+'_numerator'
    if recompute:
        assert int(result[key('lower')])>=int(endpoint[key('lower')])
        assert int(result[key('upper')])<=int(endpoint[key('upper')])
    else:
        assert all(result[key(side)]==endpoint[key(side)] for side in ('lower','upper'))
    write(work/'verified.json',{'endpoint':result,'small_arithmetic':small,
        'compression':compression_details,'seconds':time.monotonic()-started})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--integrity-only',action='store_true',help='Check file hashes and exact decimal representations.')
    modes.add_argument('--recompute-scalars',action='store_true',help='Also rebuild Gaussian scalar defects and all Peano cells; use saved large products.')
    modes.add_argument('--full',action='store_true',help='Recompute large products and Laplace projections from the exact witness, then every scalar stage.')
    parser.add_argument('--workers',type=int,default=1,help='Worker processes for the large product replay.')
    parser.add_argument('--bits',type=int,default=None,help='Precision for --full large products; defaults to the recorded 6656 bits.')
    parser.add_argument('--work',type=Path,default=ROOT/'work')
    args=parser.parse_args()
    assert args.workers>=1
    if args.bits is not None and not args.full:
        parser.error('--bits changes the precision of the --full product replay.')
    endpoint=integrity()
    if args.integrity_only:
        print('File hashes, witness pieces, and exact endpoint representations agree.')
        return
    args.work.mkdir(parents=True,exist_ok=True)
    raw_path=None
    if args.full:
        witness=assemble_witness(args.work/'witness.json.gz')
        raw_path=args.work/'sampled.json'
        command=[sys.executable,str(ROOT/'verification/replay.py'),str(CERT/'sampled.json'),
            str(witness),'--output',str(raw_path),'--workers',str(args.workers)]
        if args.bits is not None:
            command+=['--bits',str(args.bits)]
        subprocess.run(command,check=True)
    arithmetic(endpoint,args.work,args.full or args.recompute_scalars,raw_path,
               max(8192,args.bits or 0))
    print(f"Verified interval width {endpoint['decimal_interval_width']}; "
          f"{endpoint['common_decimal_places']} common decimal places.")
    if args.full:
        print('The large products, Laplace projections, and scalar stages were recomputed from the saved exact trial.')
    elif args.recompute_scalars:
        print('All scalar stages were recomputed using the saved large-product and Laplace-projection enclosures.')
    else:
        print('The small resolvent, compression, Gram aggregation, lift, and tail were recomputed using saved large-product, scalar-defect, and Peano-cell enclosures.')


if __name__=='__main__':
    main()
