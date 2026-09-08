"""Certified leading finite-section tail correction; see README.md."""
import importlib.util
from pathlib import Path
from flint import arb

path=Path(__file__).resolve().parent.parent/'039_localized_lifting'/'bounds.py'
spec=importlib.util.spec_from_file_location('localized_bounds',path)
localized=importlib.util.module_from_spec(spec)
spec.loader.exec_module(localized)
q=localized.q


def finite_sums(sampled_lower,finite_lower,residual_squared,mx,my,last,records,rho):
    c,s=localized.constants(records,rho)
    gram=(c*q(103,3)*s[3]/(sampled_lower*sampled_lower)).upper()
    d=(sampled_lower*sampled_lower-gram).lower()
    assert d>0
    root=d.sqrt()
    beta=(arb.pi()**2/6-finite_lower*finite_lower).sqrt().upper()
    assert sampled_lower>beta and sampled_lower>q(1,5)
    delta=c*s[2]/3
    proposal=2*q(last).sqrt()*residual_squared.upper().sqrt()/(sampled_lower-q(1,5))
    projection=2*q(last).sqrt()*delta/(root*(sampled_lower-beta))
    s1=sum((rho**(-2*p)/a for a,b,p in records if a!=b),q(0))
    k=(3-(rho+1/rho)/2)/2
    single_constant=8*rho/((rho-1)*k*k)
    quadrature=single_constant*q(103,3).sqrt()*s1/(sampled_lower*root)
    normalization=q(103,3).sqrt()*gram/(sampled_lower*root*(sampled_lower+root))
    error=(proposal+projection+quadrature+normalization).upper()
    sx=mx+arb(0,error)
    sy=my+arb(0,error)
    assert sx>0 and sy>0
    return sx,sy,{'finite_l1_error':error,'finite_l1_left':sx,'finite_l1_right':sy}


def correct_tail(lower,upper,sx,sy,last):
    assert lower>1 and upper>=lower and sx>0 and sy>0
    n=last
    epsilon=q(2,n*(n+1)).sqrt().upper()
    b=((arb.pi()**2/6-lower*lower).sqrt()+epsilon).upper()
    gap=(lower-b).lower()
    assert gap>0
    harmonic=1+q(n).log()
    moment_x=(2*sy.upper()*harmonic/lower).upper()
    moment_y=(4*sx.upper()*harmonic/lower).upper()
    error=(q(3,n**4)*(sx.upper()*moment_x+sy.upper()*moment_y)
           +q(18,5*n**5)*(moment_x*moment_x+moment_y*moment_y)).upper()
    mass_lower=(q(2,3*(n+1)**3)*(sx.lower()**2+sy.lower()**2)-error).lower()
    mass_lower=max(q(0),mass_lower)
    mass_upper=(q(2,3*n**3)*(sx.upper()**2+sy.upper()**2)+error).upper()
    correction_error=(epsilon*mass_upper/(lower*gap)
                      +mass_upper*mass_upper/(lower*lower*gap)).upper()
    shift_lower=max(q(0),(mass_lower/upper-correction_error).lower())
    shift_upper=(mass_upper/lower+correction_error).upper()
    return (lower+shift_lower).lower(),(upper+shift_upper).upper(),{
        'tail_residual_mass_lower':mass_lower,'tail_residual_mass_upper':mass_upper,
        'tail_resolvent_error':correction_error,'tail_shift_lower':shift_lower,
        'tail_shift_upper':shift_upper,
    }
