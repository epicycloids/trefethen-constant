"""Norm error of the recorded finite Laplace approximation."""
from flint import arb, arb_mat, ctx

from common import module, unpack, pack

features = module('features', 'engine/laplace_capture/projections.py')


def enclose(capture, records, parameters, bits=768):
    with ctx.workprec(bits):
        h = arb(parameters['mesh'][0])/parameters['mesh'][1]
        minus, plus = parameters['minus_terms'], parameters['plus_terms']
        options = capture['options']
        assert h > 0 and (minus,plus)==(options['minus_terms'],options['plus_terms'])
        assert parameters['mesh']==[options['mesh_numerator'],options['mesh_denominator']]
        assert [row['ell'] for row in capture['columns']]==list(range(-minus,plus+1))
        assert capture['rank']==len(capture['columns'])==minus+plus+1
        assert records[0]==(1,1,1) and records[-1][1]==capture['last_integer']
        assert all(a==b and p==1 or b==2*a-1 and 1<=p<a for a,b,p in records)
        assert all(left[1]+1==right[0] for left,right in zip(records,records[1:]))
        boundary = {a for a,b,p in records} | {records[-1][1]+1}
        truncation = arb(0)
        for row in capture['columns']:
            cutoff = row['cutoff_integer']
            assert cutoff in boundary or cutoff>capture['last_integer']
            t = (row['ell']*h).exp()
            nu,nv = features.feature_bounds(t,h)
            if cutoff <= capture['last_integer']:
                eu,ev = features.feature_bounds(t,h,cutoff)
                truncation += eu*nv+nu*ev
        truncation = truncation.upper()
        assert truncation <= unpack(capture['truncation_error']).upper()

        gamma = arb(parameters['gamma'][0])/parameters['gamma'][1]
        angle = arb(parameters['angle'][0])/parameters['angle'][1]
        J = parameters['split_integer']
        assert 0<gamma<2 and 0<angle<arb.pi()/2 and J>=2
        assert records[:J-1]==[(j,j,1) for j in range(1,J)]
        assert J in boundary
        root = (2*arb(J)-arb(7)/4).sqrt()
        alpha, fJ = 1-1/root, J-arb(1)/2-root
        assert alpha>0 and fJ>=0
        U = (arb(2).zeta(1-gamma/2)/4).upper()
        sec = 1/angle.cos()
        prefix = arb(0)
        for i in range(1,J):
            r2 = 2*arb(i)-arb(7)/4
            c = i-arb(1)/2+gamma/2
            denominator = c*c-r2
            assert denominator>0
            prefix += (r2*sec**2/denominator).log1p()/(4*r2)
        tail = (sec**2*arb(2).zeta((gamma+2*fJ)/(2*alpha))/(4*alpha**2)).upper()
        boundary_integral = (2*sec*(U*(prefix+tail)).sqrt()).upper()
        strip = (2*boundary_integral/(2*arb.pi()*angle/h).expm1()).upper()

        epsilon = arb(parameters['epsilon'][0])/parameters['epsilon'][1]
        a,b = 1-epsilon, arb(1)/2+1/(2*epsilon)-7*epsilon/8
        assert 0<epsilon<1 and a>0 and b>0
        q = (-h).exp()
        t0 = (-(minus+1)*h).exp()
        trial = [unpack(value) for value in parameters['negative_gram']['trial']]
        K = len(trial)
        assert K==parameters['negative_gram']['rank'] and K>=1
        assert all(v.is_exact() and v>0 for v in trial)
        powers = [q**i for i in range(K)]
        matrix = arb_mat([[x*y/(x+y) for y in powers] for x in powers])
        product = matrix*arb_mat([[v] for v in trial])
        norm = max((product[i,0]/trial[i]).upper() for i in range(K))
        norm = (norm+q**K/(2*(-(-h).expm1()))).upper()
        negative = (2*h*(b*t0).exp()*t0*norm/a.sqrt()).upper()

        t1 = ((plus+1)*h).exp()
        assert t1>1
        factor = ((1+1/(-(-2*t1/3).expm1()))/(-(-2*t1).expm1())).sqrt()
        positive = (2*h*factor*(t1+1/h)*(-t1).exp()).upper()
        quadrature = (strip+negative+positive).upper()
        total = (quadrature+unpack(capture['truncation_error']).upper()).upper()
        for name,value in [('strip_error_upper',strip),('negative_tail_upper',negative),
                ('positive_tail_upper',positive),('quadrature_error_upper',quadrature),
                ('proxy_error_upper',total)]:
            if name in parameters:
                assert value <= unpack(parameters[name]).upper(), name
        return {'proxy_error_upper':pack(total),'quadrature_error_upper':pack(quadrature),
            'strip_error_upper':pack(strip),'negative_tail_upper':pack(negative),
            'positive_tail_upper':pack(positive),'truncation_error_upper':pack(truncation)}
