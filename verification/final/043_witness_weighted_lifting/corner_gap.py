"""Bound spectral mass below the second singular value from an exact corner."""
from flint import arb, arb_mat, ctx


def trailing_mass(records, size=128, rank=8, bits=160):
    """Return a lower bound for sum_{i>=3} sigma_i(B)^2.

    NumPy supplies only a small trial subspace; all inequalities are rebuilt
    with Arb, including the trial basis's lack of exact orthogonality.
    """
    import numpy as np
    assert 3 <= rank <= size <= 128
    assert records[:size] == [(j,j,1) for j in range(1,size+1)]
    saved = ctx.prec
    try:
        ctx.prec = bits
        j = np.arange(1,size+1,dtype=np.float64)[:,None]
        approximate = 2/((j+j.T-1)**2+j-j.T+1)
        u, _, vt = np.linalg.svd(approximate, full_matrices=False)
        def point(value):
            a,b = float(value).as_integer_ratio()
            return arb(a)/b
        basis = arb_mat([[point(vt[k,i]) for k in range(rank)] for i in range(size)])
        corner = arb_mat([[arb(2)/((i+k-1)**2+i-k+1)
                           for k in range(1,size+1)] for i in range(1,size+1)])
        gram = basis.transpose()*basis
        defect = sum(((gram[i,k]-(1 if i==k else 0))**2
                      for i in range(rank) for k in range(rank)), arb(0))
        norm_squared = (1+defect.sqrt()).upper()
        product = corner*basis
        values = (product.transpose()*product).eig()
        assert all(z.is_finite() and z.imag.contains(0) for z in values)
        real = sorted([z.real for z in values], key=lambda z: z.lower(), reverse=True)
        assert all(real[i].lower()>real[i+1].upper() for i in range(rank-1))
        assert real[-1]>0
        mass = (sum((value.lower() for value in real[2:]),arb(0))/norm_squared).lower()
        assert mass>0
        # Extend a small positive trial pair by zero. Only its tail residual
        # needs an estimate; all products inside the corner are enclosed here.
        sign = 1 if vt[0,0]>0 else -1
        x = arb_mat([[point(sign*u[i,0])] for i in range(size)])
        y = arb_mat([[point(sign*vt[0,i])] for i in range(size)])
        x = x/(x.transpose()*x)[0,0].sqrt()
        y = y/(y.transpose()*y)[0,0].sqrt()
        assert all(x[i,0]>0 and y[i,0]>0 for i in range(size))
        cy = corner*y; ctx0 = corner.transpose()*x
        mu = (x.transpose()*cy)[0,0]
        residual = sum(((cy[i,0]-mu*x[i,0])**2+
                        (ctx0[i,0]-mu*y[i,0])**2 for i in range(size)),arb(0))/2
        sx = sum((x[i,0] for i in range(size)),arb(0))
        sy = sum((y[i,0] for i in range(size)),arb(0))
        residual += ((2*sy)**2+(arb(16)/7*sx)**2)*arb(4).zeta(arb(size+1))/2
        assert mu>arb(1)/5
        distance = (2*residual.upper().sqrt()/(mu-arb(1)/5)).upper()
        return mass, {'corner_size':size, 'corner_trial_rank':rank, 'corner_bits':bits,
                      'corner_basis_norm_squared_upper':norm_squared.str(40),
                      'corner_compressed_eigenvalues':[value.str(40) for value in real],
                      'sampled_trailing_squared_singular_mass_lower':mass.str(40),
                      'corner_trial_rayleigh':mu.str(40),
                      'corner_trial_residual_squared_upper':residual.upper().str(40),
                      'corner_trial_half_distance_upper':distance.str(40),
                      'corner_trial_left':[x[i,0].str(40) for i in range(size)],
                      'corner_trial_right':[y[i,0].str(40) for i in range(size)]}
    finally:
        ctx.prec = saved
