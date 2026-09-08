"""Localized Rayleigh/Temple transfer for positive Gaussian samples.

See README.md for all analytic constants. No candidate eigenvector enters
this theorem: it applies to the exact leading singular vectors of B.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'036_gaussian_blocks'))
from certify import q
from flint import arb


def constants(records,rho=q(5)):
    assert list(records[:2])==[(1,1,1),(2,2,1)]
    radius=(rho+1/rho)/2
    k=(3-radius)/2
    assert rho>=5 and k>0
    kernel_constant=16*rho/((rho-1)*k**4)
    sums={2:q(0),3:q(0),'5/2':q(0)}
    next_integer=1
    for a,b,p in records:
        assert a==next_integer
        next_integer=b+1
        if a==b:
            continue
        assert b==2*a-1 and 1<=p<a
        factor=rho**(-2*p)
        sums[2]+=factor/(a*a)
        sums[3]+=factor/(a*a*a)
        sums['5/2']+=factor/(a*a*q(a).sqrt())
    return kernel_constant,sums


def error_bounds(records,rho=q(5)):
    c,s=constants(records,rho)
    # Gaussian rules underestimate every completely monotone test function.
    delta=c*s[2]/3
    return delta,delta,arb.pi()**2/6+2*delta


def transfer(lower,upper,last,records,rho=q(5),sampled_l1_bounds=None):
    assert records[-1][1]==last
    c,s=constants(records,rho)
    l1_squared=q(103,3)
    if sampled_l1_bounds is None:
        gram=(c*l1_squared*s[3]/(lower*lower)).upper()
        energy=(c*l1_squared*s[3]/lower).upper()
        residual_squared=(c*c*l1_squared*s['5/2']*s['5/2']/(3*lower*lower)).upper()
    else:
        sx,sy=sampled_l1_bounds
        assert sx>0 and sy>0 and upper>=lower
        average_square=(sx*sx+sy*sy)/2
        radius=(rho+1/rho)/2
        k=(3-radius)/2
        single_constant=8*rho/((rho-1)*k*k)
        s1=sum((rho**(-2*p)/a for a,b,p in records if a!=b),q(0))
        gram=(c*average_square*s[3]).upper()
        energy=(c*s[3]*(upper*average_square+single_constant*sx*sy*s1)).upper()
        residual_squared=(c*c*average_square*s['5/2']*s['5/2']/3).upper()
    norm_squared=(lower*lower-gram).lower()
    assert norm_squared>0
    shift=(energy/norm_squared).upper()
    finite_lower=(lower-shift).lower()
    assert finite_lower>1
    beta=(arb.pi()**2/6-finite_lower*finite_lower).sqrt().upper()
    assert finite_lower>beta
    temple=(residual_squared/(norm_squared*(finite_lower-beta))).upper()
    finite_upper=(upper+shift+temple).upper()
    tail=(q(108)/(finite_lower*finite_lower*(finite_lower-beta)*(last-1)**3)).upper()
    return finite_lower,(finite_upper+tail).upper(),{
        'ellipse_rho':rho,'kernel_quadrature_constant':c,
        'lift_gram_error':gram,'lift_energy_error':energy,
        'lift_rayleigh_shift':shift,'lift_residual_squared':residual_squared,
        'lift_temple_correction':temple,'finite_section_error':tail,
        'finite_sigma_lower':finite_lower,'finite_sigma_upper':finite_upper,
        'sampled_hs_ceiling':error_bounds(records,rho)[2],
    }
