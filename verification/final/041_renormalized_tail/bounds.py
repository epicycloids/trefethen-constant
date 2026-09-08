"""A fifth-order finite-section correction with explicit remainders.

The proof and constants are in README.md. This module never infers an
asymptotic expansion from a numerical fit.
"""
import importlib.util
from pathlib import Path
from flint import arb

path=Path(__file__).resolve().parent.parent/'040_corrected_tail'/'bounds.py'
spec=importlib.util.spec_from_file_location('tail_fourth_order',path)
tail040=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tail040)
localized=tail040.localized
q=localized.q


def finite_moments(sampled_lower,finite_lower,residual_squared,mx,my,last,records,rho):
    """Transport the first weighted moments of positive sampled proposals."""
    c,s=localized.constants(records,rho)
    gram=(c*q(103,3)*s[3]/(sampled_lower*sampled_lower)).upper()
    d=(sampled_lower*sampled_lower-gram).lower()
    assert d>0
    root=d.sqrt()
    beta=(arb.pi()**2/6-finite_lower*finite_lower).sqrt().upper()
    assert sampled_lower>beta and sampled_lower>q(1,5)
    functional_norm=q(last*(last+1)*(2*last+1),6).sqrt()
    delta=c*s[2]/3
    proposal=2*functional_norm*residual_squared.upper().sqrt()/(sampled_lower-q(1,5))
    projection=2*functional_norm*delta/(root*(sampled_lower-beta))
    s0=sum((rho**(-2*p) for a,b,p in records if a!=b),q(0))
    k=(3-(rho+1/rho)/2)/2
    single_constant=8*rho/((rho-1)*k*k)
    quadrature=3*single_constant*q(103,3).sqrt()*s0/(sampled_lower*root)
    harmonic=1+q(last).log()
    normalization=(4*q(103,3).sqrt()*harmonic*gram/
                   (sampled_lower*sampled_lower*root*(sampled_lower+root)))
    error=(proposal+projection+quadrature+normalization).upper()
    mx=mx+arb(0,error)
    my=my+arb(0,error)
    assert mx>0 and my>0
    return mx,my,{'finite_first_moment_error':error,
                  'finite_first_moment_left':mx,'finite_first_moment_right':my}


def residual_moments(lower,upper,sx,sy,mx,my,last):
    """Enclose R=<r,r> and J=<r,H*r> for the exact finite singular pair."""
    assert last>=8 and lower>1 and upper>=lower
    assert all(v>0 for v in [sx,sy,mx,my])
    sigma=lower.union(upper)
    n=last
    harmonic=1+q(n).log()
    cu=2*sy/sigma
    cv=2*sx/sigma
    ex=(70*harmonic+6)*cu+40*sx/(sigma*sigma)*(6*harmonic*harmonic+4*harmonic+12)
    ey=(70*harmonic+6)*cv+20*sy/(sigma*sigma)*(6*harmonic*harmonic+4*harmonic+12)
    h1=4*q(2).log()+1
    ay=2*sy-4*my
    ax=6*sx-4*mx
    dy=abs(ay)+cv*h1
    dx=abs(ax)+cu*h1
    z4=q(4).zeta(q(n+1))
    z5=q(5).zeta(q(n+1))
    z6=q(1,5*n**5)
    integral=2*q(2).log()-q(7,12)
    weighted_h=(integral/q(n**4)-h1/q(n**5)).lower().union((integral/q(n**4)).upper())
    assert weighted_h>0
    mass=(2*(sx*sx+sy*sy)*z4+2*(sy*ay+sx*ax)*z5
          +2*(sy*cv+sx*cu)*weighted_h)
    mass_error=((2*(sy*ey+sx*ex)
                 +((dy+ey/(n+1))**2+(dx+ex/(n+1))**2)/2)*z6).upper()
    mass=mass+arb(0,mass_error)
    mass_lower=max(q(0),mass.lower())
    mass_upper=mass.upper()
    assert mass_upper>0
    continuum=q(3,4)-q(2).log()
    hmain=8*sx*sy*continuum/q(n**4)
    herror=(continuum/q(n**5)*(56*sx*sy+48*(sy*mx+sx*my)+144*mx*my/n)).upper()
    h=hmain+arb(0,herror)
    return mass_lower,mass_upper,max(q(0),h.lower()),h.upper(),{
        'tail_residual_mass_lower':mass_lower,'tail_residual_mass_upper':mass_upper,
        'tail_residual_mass_error':mass_error,
        'tail_cubic_moment_lower':max(q(0),h.lower()),'tail_cubic_moment_upper':h.upper(),
        'tail_cubic_moment_error':herror,
        'left_tail_function_remainder_coefficient':ey.upper(),
        'right_tail_function_remainder_coefficient':ex.upper(),
    }


def correct_tail(lower,upper,sx,sy,mx,my,last):
    rlo,rhi,hlo,hhi,errors=residual_moments(lower,upper,sx,sy,mx,my,last)
    epsilon_squared=q(2,last*(last+1))
    b=((arb.pi()**2/6-lower*lower).sqrt()+epsilon_squared.sqrt()).upper()
    gap=(lower-b).lower()
    assert gap>0
    change_error=(rhi/gap*(rhi/(lower*lower)+2*hhi/(lower**3))).upper()
    resolvent_error=(epsilon_squared*rhi/(lower*lower*gap)).upper()
    shift_lower=max(q(0),(rlo/upper+hlo/(upper*upper)-change_error).lower())
    shift_upper=(rhi/lower+hhi/(lower*lower)+resolvent_error).upper()
    return (lower+shift_lower).lower(),(upper+shift_upper).upper(),{
        **errors,'tail_resolvent_error':resolvent_error,
        'tail_denominator_change_error':change_error,
        'tail_shift_lower':shift_lower,'tail_shift_upper':shift_upper,
    }
