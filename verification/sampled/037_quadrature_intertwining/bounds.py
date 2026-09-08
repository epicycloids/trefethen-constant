"""Outward bounds for the Gaussian intertwining theorem in README.md."""

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'036_gaussian_blocks'))
from certify import q
from flint import arb


def error_bounds(records):
    total=q(0)
    for a,b,p in records:
        if a==b:
            continue
        assert a>=128 and b==2*a-1 and 1<=p<a
        total+=q(1,a*a)*q(5)**(-2*p)
    delta=q(327680,3)*total
    return delta,4*delta,arb.pi()**2/6+q(17,4)*delta


def transfer(lower,upper,last,records):
    delta,gram_error,hs_ceiling=error_bounds(records)
    assert lower*lower>gram_error
    eta=(delta/(lower*lower-gram_error).sqrt()).upper()
    assert lower-eta>q(5,6)
    finite_lower=(lower-eta).lower()
    assert finite_lower>1
    beta=(arb.pi()**2/6-finite_lower*finite_lower).sqrt().upper()
    assert finite_lower>beta
    tail=(q(108)/(finite_lower**2*(finite_lower-beta)*(last-1)**3)).upper()
    return finite_lower,(upper+eta+tail).upper(),{
        'intertwining_delta':delta,'gram_error':gram_error,
        'finite_spectral_error':eta,'finite_section_error':tail,
        'sampled_hs_ceiling':hs_ceiling,
    }
