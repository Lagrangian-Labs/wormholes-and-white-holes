"""Corollary 6. Algebraic identities and radial checks, without solving a PDE.
Run without -O. Numerical integration is diagnostic and uses no interval bounds.
"""
import sympy as s
import mpmath as mp
if not __debug__:
    raise RuntimeError("Enable assertions")


def exact():
    x, r, L, eta, xi, A, t = s.symbols('x r L eta xi A t', positive=True)
    xp = (1-x*x)/2
    # W = W_S G, derivative in t is xp*d/dx
    G = s.Function("G")(x)
    dt = lambda v: xp*s.diff(v,x)
    ws = 2*s.sqrt(xi)/s.sqrt(1-x*x)
    W = ws*G
    assert s.simplify(dt(dt(W))-W/4 - ws*xp**2*s.diff(G,x,2))==0
    assert s.simplify(ws**2*xp-2*xi)==0
    # Explicit superharmonic smoothing on the Schwarzschild reference.
    q = (s.sqrt(1+eta**2)-s.sqrt(x**2+eta**2))/(s.sqrt(1+eta**2)-eta)
    assert s.simplify(q.subs(x,0)-1)==s.simplify(q.subs(x,1))==0
    assert s.simplify(s.diff(q,x,2)+eta**2/(s.sqrt(1+eta**2)-eta)/(x*x+eta**2)**s.Rational(3,2))==0
    # Check J on the positive side of the centered limiting profile.
    w = 2*s.sqrt(xi)*(s.cosh(t/2)+A*s.exp(-t/2))
    assert s.simplify((4*s.diff(w,t)/w).subs(t,0)+2*A/(1+A))==0
    # Psi' after r=exp(-t), integrating from zero to one.
    E=s.exp(L/2)
    slope=E*(L/2+s.log(2))/(2*E-1)
    assert s.simplify(s.diff(s.log(1+2*(E-1)*r/(1+r)),L)/r-E/(1+(2*E-1)*r))==0
    assert s.simplify(slope.subs(L,0)-s.log(2))==0
    assert s.simplify(s.diff(slope,L).subs(L,0)-(1-s.log(2))/2)==0
    assert s.simplify(s.diff(t*s.coth(t),t,2)-2*(t*s.coth(t)-1)/s.sinh(t)**2)==0
    print('Exact: concavity transformation, smooth profiles, jump sign and tangent constants.')


def radial():
    mp.mp.dps=42
    for A in (mp.mpf('0.05'),mp.mpf(1),mp.mpf(10)):
        L=2*mp.log1p(A)
        lower=mp.log(2)*L+(1-mp.log(2))*L**2/4
        target=mp.quad(lambda r: mp.log1p(2*A*r/(1+r))/r,[0,1])
        assert lower < target
        print("A =",float(A),"quadratic bound",mp.nstr(lower,14),"sharp infimum",mp.nstr(target,14))
        def tent(c):
            def integrand(x):
                h=(1+x)/(1+c) if x<c else (1-x)/(1-c)
                return mp.log1p(A*h)/(1-x*x)
            return mp.quad(integrand,[-1,c,1])
        assert abs(tent(0)-target)<mp.mpf('1e-36')
        assert target<tent(mp.mpf('.35'))<tent(mp.mpf('.8'))
        prev=mp.inf
        for eta in (mp.mpf('.2'),mp.mpf('.01'),mp.mpf('.0001')):
            def logG(x):
                h=mp.sqrt(1+eta*eta)
                q=(1-x*x)*(h+eta)/(h+mp.sqrt(x*x+eta*eta))
                return mp.log1p(A*q)
            cuts=[0,eta,mp.mpf('.5'),mp.mpf('.999'),1]
            slope=mp.quad(lambda x:2*logG(x)/(1-x*x),cuts)
            assert target < slope < prev
            prev=slope
            # Independently use D_p = integral (4 cosh^2(t/2) G^2)^(-a) dt.
            # Subtract the beta integral analytically. Both integrals double
            # on a bridge, so their ratio is exactly the exterior ratio.
            a=mp.mpf('1e-10')
            I=mp.beta(a,a)/2
            diff=mp.quad(lambda x:2*((1-x*x)/4)**a *
                         mp.expm1(-2*a*logG(x))/(1-x*x),cuts)
            quotient=-mp.log1p(diff/I)*(1+a)/(2*a*a)
            assert abs(quotient-slope)<mp.mpf('1e-8')*(1+slope)
            print("  eta",float(eta),"slope magnitude",mp.nstr(slope,14),
                  "radial difference quotient",mp.nstr(quotient,14))
        assert prev-target<mp.mpf('0.002')*target
    print("All profile diagnostics passed.")


if __name__=="__main__":
    exact()
    radial()
