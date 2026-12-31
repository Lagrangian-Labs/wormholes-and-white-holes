"""Numerical stress test for the last-direction sensitivity.

These exploratory diagnostics are independent of the sign certificates.
The orbit integral uses u=1-lambda*eps^4*x*cosh(s)^2 with exact metric F0.
A complex step differentiates the regular first seven and critical last ray.
"""
import mpmath as mp
mp.mp.dps = 60
f = mp.mpf
points = [f(a)/100 for a in (12,23,38,56,71,86,96,100)]
alpha0 = f(13)/20
source, observer = f(2), f(1)


def limiting():
    rows = []
    rhs = []
    for r in points[:-1]:
        x = observer-r*r
        def integral(p):
            return sum(x**(f('.5')-p)*mp.betainc(f('.5'),p-f('.5'),0,1-x/a)
                       for a in [source,observer])
        p = f('.75')
        oph = observer**(-p)/mp.sqrt(observer-x)
        sph = source**(-p)/mp.sqrt(source-x)
        fx = (-integral(p)/4-observer*oph-source*sph)/x
        rows.append([-2*r**j*fx for j in (1,2,3)] + [fx+oph,sph,-integral(f('1.25'))/2])
        rhs.append(integral(f('.25')))
    mat = mp.matrix([[v-u for v,u in zip(row,rows[0])] for row in rows[1:]])
    vec = mp.matrix([v-rhs[0] for v in rhs[1:]])
    sol = mp.lu_solve(mat,vec)
    transverse = sol[3]-2*(sol[0]+sol[1]+sol[2])
    print('regular matrix determinant',mp.nstr(mp.det(mat),14))
    print('regular infinity-norm condition',mp.nstr(mp.mnorm(mat,mp.inf)*mp.mnorm(mat**-1,mp.inf),12))
    print('critical variation DL M^-1 U',mp.nstr(transverse,14))
    c3 = 2*mp.beta(f('.5'),f('.25'))
    corr = (4-5*alpha0)/(32*alpha0**3)
    return c3*corr*transverse/4


def physical(eps,values,quadrature,targets=points):
    h0,h1,h2,O,S,beta,alpha = values
    fc = (1+alpha)/6
    lam=1/(128*alpha*fc)
    k=mp.sqrt(2*fc/alpha)
    q0=alpha/fc
    q1=-4*(2*alpha-1)/(1+alpha)
    q2=-3*(1-alpha)/(1+alpha)
    q3=2*eps**3*mp.sqrt(lam)
    p1=mp.sqrt(lam)*eps**2
    p2=lam*eps**4
    p3=eps**2*beta/(4*alpha)
    sqrtfc=mp.sqrt(fc)
    vals=[]
    for target in targets:
        r=(target+h0+h1*target)/(1-h2*target)
        x=(O-r*r)/(1-p2*r*r/2)
        def g(s):
            y=x*mp.cosh(s)**2
            sy=mp.sqrt(y)
            h=p1*sy
            # d = 1-z = h*coef. Solve the exact inversion polynomial.
            coef=k
            for _ in range(4):
                d=h*coef
                val=coef**2*(q0+d*(q1+q2*d))-(2-h*h)
                deriv=coef*(2*q0+d*(3*q1+4*q2*d))
                coef-=val/deriv
            d=h*coef
            z=1-d
            G=d*(2-d)+p3*z*z
            g0=sqrtfc*(1-p2*y)/(z*d*(alpha+(1-alpha)*d)*mp.sqrt(G))
            return q3*sy*g0/mp.sqrt(2-p2*(x+y))
        value=f(0)
        for a in [S,O]:
            end=mp.acosh(mp.sqrt(a/x))
            value+=end*sum(w*g(end*s) for s,w in quadrature)
        vals.append(value)
    return [v-vals[0] for v in vals[1:]]


def test(eps,quadrature):
    params=[f(0),f(0),f(0),observer+eps,source,eps,alpha0]
    step=f('1e-35')
    mat=mp.matrix(7,7)
    for i in range(7):
        row=params.copy()
        row[i]+=1j*step
        vals=physical(eps,row,quadrature)
        for j,val in enumerate(vals):
            mat[j,i]=mp.im(val)/step
    shift=-mp.lu_solve(mat[:6,:6],mat[:6,6])
    # Keep the first six scaled differences fixed. Divide the last by eps.
    return (mat[6,6]+(mat[6,:6]*shift)[0])/eps


def replay(n=50,exponents=(2,4,6,8,12,16)):
    predicted=limiting()
    print('predicted rescaled derivative',mp.nstr(predicted,14))
    nodes,weights=mp.gauss_quadrature(n,"legendre")
    quadrature=[((s+1)/2,w/2) for s,w in zip(nodes,weights)]
    for exponent in exponents:
        eps=f(10)**(-exponent)
        res=test(eps,quadrature)
        val=res*eps**f('.25')
        print('epsilon',mp.nstr(eps,6),'last derivative',mp.nstr(res,12),
              'rescaled',mp.nstr(val,12),'ratio',mp.nstr(val/predicted,12),flush=True)


if __name__=='__main__':
    replay()

