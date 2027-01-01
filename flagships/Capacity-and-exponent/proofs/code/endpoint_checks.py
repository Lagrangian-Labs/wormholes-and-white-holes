"""Endpoint and angular checks for Sections 4, 6 and 8. Python 3.12, ../requirements.txt.

All symbolic checks use exact rational expressions. Quadrature uses floating
point and is diagnostic. No inference of a general PDE result from samples.
"""
import sympy as S
import numpy as np
import mpmath as mp
from scipy.special import roots_legendre, beta as beta_function

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def exact():
    # At a regular point work in a principal frame. k1,k2 are the
    # principal curvatures and g2 is the squared tangential log gradient.
    k1,k2,g2,ric,R,be,z = S.symbols('k1 k2 g2 ric R beta z', real=True)
    H = k1+k2
    nz = -H*z/be
    lap = nz + H*z
    X_dot_gradz = lap*nz - nz**2 - g2*z**2
    assert S.factor(X_dot_gradz+be*nz**2+g2*z**2)==0
    bochner = lap*H/z - (k1**2+k2**2) - g2 - ric
    gauss = R/2-ric+k1*k2
    curv = R/2+(k1-k2)**2/4+g2
    assert S.factor(bochner-gauss+curv+(1/be-S.Rational(1,4))*H**2)==0
    h,r,e = S.symbols("h r epsilon",positive=True)
    b = (h*r**2+e**2)/(r**2+e**2)
    err = 2/b - 2/h
    assert S.factor(err-2*(h-1)*e**2/(h*(h*r**2+e**2)))==0
    b3=b.subs(h,2)
    logerr=(2/b3-1)*S.log(r)+1/b3-S.Rational(1,2)
    assert S.factor(logerr-e**2*(S.log(r)+S.Rational(1,2))/(2*r**2+e**2))==0
    # A real critical point of a harmonic exterior solution.
    X,Y,Z=S.symbols("X Y Z", real=True)
    u=1-sum(1/S.sqrt(X**2+Y**2+(Z-s)**2) for s in (-1,1))/4
    zero={X:0,Y:0,Z:0}
    assert u.subs(zero)==S.Rational(1,2)
    assert all(S.diff(u,q).subs(zero)==0 for q in (X,Y,Z))
    assert S.hessian(u,(X,Y,Z)).subs(zero)==S.diag(S.Rational(1,2),S.Rational(1,2),-1)
    print("Exact: Bochner and cutoff signs, both coefficient errors, harmonic saddle.")
    # Positive half-line, y=e^-t. The weight is even and smooth at zero.
    y=S.symbols('y',positive=True)
    dt=lambda a: -y*S.diff(a,y)
    w=(1+y)**2/(4*y)*(2*S.log(1+y)-2*y*S.log(y)/(1+y))
    dYs=(y-1)/(y+1)
    assert S.simplify(dt(w)+dYs*w-S.log(y)/2)==0
    assert S.simplify(dt(w).subs(y,1))==0
    m=S.symbols("m",positive=True)
    # W^2=m+2cosh(t). For m>=2 this tests both round zero and nonzero defect.
    Wsqr=m+y+1/y
    J=2*dt(Wsqr)/Wsqr
    assert S.factor(1-dt(J)-J**2/4-(m**2-4)/Wsqr**2)==0
    print("Exact: adjoint weight, ground derivative, radial defect.")
    # x=cos(theta), dOmega/(4pi) integrates to dx/2 for axisymmetric fields.
    x,c=S.symbols('x b',real=True)
    A=c*y**2*x
    f=S.Rational(2,3)*c*(y-y**2)*x
    ft=dt(f)
    assert S.factor(2*dt(ft)+S.diff((1-x**2)*S.diff(f,x),x)-2*dt(A))==0
    gradS2=(1-x**2)*S.diff(f,x)**2
    def integrate(q):
        v=S.cancel(S.integrate(S.expand(q),(x,-1,1))/(2*y))
        return S.factor(S.integrate(v,(y,0,1)))
    variance=integrate(A**2)
    projection=integrate(2*(A-ft)**2+gradS2)
    assert variance==c**2/12 and projection==5*c**2/54
    predicted=S.factor(3*projection/4-variance/2)
    assert predicted==c**2/36
    # Direct expansion of independent admissible tests for D, before taking logs.
    a,L=S.symbols('a L',real=True)
    p=(3+a)/(1+a)
    pd=(3+a)/2
    # (-1/(p-1)) times the change of primal energy, and change in dual energy.
    # Derive the a^2 terms via Taylor jets of exp and log with L=log(z_S).
    def coeff(A0,H0,G0,power,primal):
        if primal:
            g1=L-(p-1)*A0
            scale=S.exp(-a*L)
        else:
            g1=L+A0
            scale=S.Integer(1)
        logterm=a*g1+power/2*S.log((1+a*H0*scale)**2+a*a*G0*scale**2)
        rate=-1/(p-1) if primal else S.Integer(1)
        out=rate*(S.exp(logterm)-S.exp(a*L))
        jet1=S.expand(S.diff(out,a).subs(a,0))
        jet2=S.expand(S.diff(out,a,2).subs(a,0)/2)
        assert S.integrate(jet1,(x,-1,1))==0
        return integrate(jet2)
    lo=coeff(A,ft,gradS2,p,True)
    hi=coeff(A,2*(ft-A),gradS2,pd,False)
    assert lo==hi==-predicted
    print("Exact: angular P =",projection,"; primal and dual D coefficients =",lo,hi)
    print("Exact: angular log(d_p) coefficient =",predicted)


def sharp_tests():
    # Compare two direct trial integrals using shifted Legendre quadrature.
    # The finite integral [0,55] and quadrature errors are not interval certified.
    for b in (1.,-1.5):
        print("Angular check, b =",b,"target",b*b/36)
        for a in (0.1,0.02,0.004,0.0008,0.00016):
            p=(3+a)/(1+a)
            pd=(3+a)/2
            I=beta_function(a,a)/2
            def intervals(order):
                pts, weights=roots_legendre(order)
                t=27.5*(1+pts[:,None])
                x=pts[None,:]
                y=np.exp(-t)
                w=np.exp(-a*(t+2*np.log1p(y)))
                X=b*y*y*x
                ft=(2*b/3)*(-y+2*y*y)*x
                g2=(1-x*x)*((2*b/3)*(y-y*y))**2
                def excess(rad,g,shift,power):
                    logterm=shift+power/2*np.log1p(2*a*rad+a*a*(rad**2+g))
                    return 27.5/2*(weights @ (w*np.expm1(logterm)) @ weights)
                du=excess(2*(ft-X),g2,a*X,pd)
                pr=excess(ft/w,g2/(w*w),-(p-1)*a*X,p)
                return -np.log1p(np.array([du,-pr/(p-1)])/I)/a**3
            est=intervals(108)
            assert np.max(np.abs(est-intervals(72)))<1e-8
            assert est[0] <= est[1]+1e-9
            print(f"a={a:.5g}   direct trial log(d_p)/a^2   {est[0]:.10f}  {est[1]:.10f}")
        assert np.max(abs(est-b*b/36))<0.0001


def endpoint_tests():
    mp.mp.dps=52
    exp=mp.exp
    def adjoint(t):
        t=abs(t)
        y=exp(-t)
        return (1+y)**2/(2*y)*(mp.log1p(y)+t*y/(1+y))
    def S0(t):
        return 2*mp.cosh(t/2)
    def Fprime(t):
        return mp.tanh(t/2)-2*mp.sinh(t)/(mp.mpf('2.5')+2*mp.cosh(t))
    N=100
    # Smooth radial metric. Measured on half-line, same normalized slope on double.
    half=[0,1,4,12,35,N]
    Fint=mp.quad(lambda t:mp.log1p(mp.mpf('0.5')/S0(t)**2),half)
    rhs=mp.quad(lambda t:adjoint(t)*(Fprime(t)**2+mp.mpf('2.25')/
                     (mp.mpf('2.5')+2*mp.cosh(t))**2),half)
    assert abs(Fint-rhs)<mp.mpf('1e-38')
    assert abs(Fint/2-mp.log(2)**2/4)<mp.mpf('1e-38')
    print("Smooth radial case, slope magnitude",mp.nstr(Fint/2,16))
    # Distributional model, not claimed realizable by a manifold.
    # W''=W/4-b delta_s. The image enforces W'(0)=0 on the half-line.
    b=mp.mpf('0.4')
    s=mp.mpf('1.3')
    for exterior in (False,True):
        poles=[s,-s] if exterior else [s]
        cuts=([0] if exterior else [-N,-35,-12,-4,0])+[s,4,12,35,N]
        def D(t):
            return b*sum(exp(-abs(t-j)/2) for j in poles)
        def F(t):return 2*mp.log1p(D(t)/S0(t))
        def Fp(t):
            Q=-b*sum(mp.sign(t-j)*exp(-abs(t-j)/2) for j in poles)
            return (Q-mp.tanh(t/2)*D(t))/(S0(t)+D(t))
        integral=mp.quad(F,cuts)
        bulk=mp.quad(lambda t: adjoint(t)*Fp(t)**2,cuts)
        atom=adjoint(s)*4*b/(S0(s)+D(s))
        err=abs(integral-bulk-atom)
        print("Half-line" if exterior else "Full line", "integral, bulk, atom, residual",
              *(mp.nstr(x,13) for x in (integral,bulk,atom,err)))
        assert err<mp.mpf('1e-38') and atom>mp.mpf('0.5')
    # Euclidean unit-ball exterior violates minimality. Directly differentiate
    # log(a*I_p)/a with respect to p using stable high precision.
    q=mp.mpf(3)-mp.mpf('1e-12')
    a=(3-q)/(q-1)
    slope=mp.log(a*mp.beta(a,a)/2)/a/(q-3)
    assert abs(slope-mp.pi**2/12)<mp.mpf('1e-11')
    print("Nonminimal Euclidean ground, positive slope",mp.nstr(slope,14))


if __name__=="__main__":
    exact()
    sharp_tests()
    endpoint_tests()
    print("All exact identities and numerical diagnostics passed.")
