"""Dimensionless fixed-background scattering in the two-ended test family.

X=x/M, q=omega M, s in (0,1), p=s(1-s), d/dX=p^2 d/ds.
The ERN exterior and the wormhole have the same optical metric.
On the right y=1-s goes from 0 at infinity to 1/2 at the centre.
Only the minimally coupled massless scalar sees the transition term.
Time convention exp(-i omega t), unit incoming amplitude from the right.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import cos, exp, log, pi, sin
import cmath
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import expit

def transition(t: float, steep: float = 1.) -> tuple[float,float,float]:
    """C-infinity cutoff and its first two derivatives, supported on [0,2]."""
    if t <= 1.:
        return 1., 0., 0.
    if t >= 2.:
        return 0., 0., 0.
    a, b = 1./(t-1.), 1./(2.-t)
    h = steep*(a-b)
    if abs(h) >= 140.:
        return float(h > 0.), 0., 0.
    p = float(expit(h))
    d = p*float(expit(-h))
    hp, hpp = -steep*(a*a+b*b), 2.*steep*(a**3-b**3)
    return p, d*hp, d*(hpp+(1.-2.*p)*hp*hp)

def profile(t: float, steep: float = 1.) -> tuple[float,float,float]:
    """F=t chi(t)."""
    c, d, dd = transition(t, steep)
    return t*c, c+t*d, 2*d+t*dd

def lapse(y: float, eps: float, steep: float=1.) -> tuple[float,float,float]:
    """w, dw/dy, d2w/dy2, on 0 <= y <= 1/2."""
    if eps==0. or y>=2.*eps:
        return 1.,0.,0.
    a,b,c = profile(y/eps,steep)
    return 1.-eps*a, -b, -c/eps

def X(y: float) -> float:
    """Right-side optical coordinate X, extended oddly about y=1/2."""
    return (1.-2.*y)/(y*(1.-y)) + 2.*log((1.-y)/y)

def potential(y: float, ell: int=0, scalar: bool=True, eps: float=0.,
              steep: float=1.) -> float:
    """Dimensionless potential M^2 V. eps=0 denotes the uncut common potential."""
    u=min(y,1.-y)
    p=u*(1.-u)
    g=ell*(ell+1.)
    if not scalar:
        if ell < 1:
            raise ValueError("no radiative Maxwell monopole")
        return g*p*p
    w,_,ddy=lapse(u,eps,steep)
    return g*p*p+2*p**3 + p**4*ddy/w

def integrate(fn, a=1., b=2., tol=2e-12):
    return quad(fn, a,b, epsabs=tol,epsrel=tol,limit=350)[0]

def crossover(z: float, steep: float=1.) -> float:
    """Predicted limit of (R_worm-R_hole)/(2 i q) at fixed z=q/eps."""
    def kernel(t):
        u=z/t
        sinc=sin(u)/u if u else 1.
        return -transition(t,steep)[1]*sinc*(2.*cos(u)-sinc)
    return integrate(kernel)

def crossover_second_form(z: float, steep: float=1.) -> float:
    def raw(t):
        return -profile(t,steep)[2]*(sin(z/t)/(z/t) if z else 1.)**2
    return integrate(raw)

def capacity(eps: float, steep: float=1.) -> float:
    """C/M=(integral w^{-2} ds)^{-1}. End lapses both one."""
    return 1./(1.-4*eps+2*eps*(1./(1.-eps)+integrate(
        lambda t: (1.-eps*profile(t,steep)[0])**(-2))))

def geodesic_cost(eps: float, steep: float=1.) -> float:
    """M times -4 pi G times the affine radial ANEC integral."""
    def de(t):
        y=eps*t
        w,dy,_=lapse(y,eps,steep)
        return ((1-2*y)/w-y*(1-y)*dy/w**2)**2
    return (1.-4*eps)**3/3.+2*eps*(1.+integrate(de))

def complex_jost_start(y: float, q: float, ell: int, scalar: bool, order: int=14):
    """Outgoing f=exp(i q X) m; return m and m_X/q.

    Use the large-radius asymptotic series at finite positive q.  In y,
    (p^2 m_y)_y - 2 i q m_y -(ell(ell+1)+2*scalar*p)m=0.
    Recur for b_n=c_n y^n directly to avoid forming large c_n.
    """
    g=ell*(ell+1)
    terms=[1.+0j]
    for n in range(order):
        a=(n*(n+1)-g)*terms[-1]
        if n>=1:
            a-=2.*(n*n-1.+int(scalar))*terms[-2]*y
        if n>=2:
            a+=((n-2)*(n+1)+2*int(scalar))*terms[-3]*y*y
        terms.append(a*y/(2j*q*(n+1)))
    return sum(terms), -y*(1-y)**2/q*sum(j*t for j,t in enumerate(terms))

@dataclass
class Pair:
    R: complex
    T: complex
    dR: complex
    dT: complex
    current_error: float
    flux_error: float
    calls: int

def scatter(q: float, eps: float=0., ell: int=0, scalar: bool=True,
            steep: float=1., tol: float=2e-11, start: float=48.,
            order: int=14, compare: bool=True) -> Pair:
    """Shoot from the right. Return the RN coefficients and the WH differences.

    The sector potentials are even. Integrate the common Jost wave and a
    separately scaled difference. Never obtain small contrasts by subtracting
    almost identical reflection amplitudes. Boundary errors can be audited
    by increasing start, order and integration accuracy.
    """
    if not (q>0. and 0.<=eps<.25 and steep>0. and ell>=0 and (ell>=1 or scalar)):
        raise ValueError('invalid parameters')
    paired=compare and scalar and eps>0.
    y0=min(.0125, q/start, .9*eps if paired else 1.)
    m,n=complex_jost_start(y0,q,ell,scalar,order)
    state=np.array([m,n,0j,0j] if paired else [m,n],dtype=complex)
    g=ell*(ell+1)
    calls=0
    # Work in log(y), which avoids a long mesh near spatial infinity.
    segments=[y0,eps,2.*eps,.5] if paired else [y0,.5]
    for j,(lo,hi) in enumerate(zip(segments,segments[1:])):
        in_layer=(j==1)
        def rhs(v,a):
            y=exp(v)
            p=y*(1-y)
            fac= -y/(p*p)
            k=fac*q
            b=-y*(g+2.*scalar*p)/q
            if paired:
                m,n,dm,dn=a
                dv=0.
                if in_layer:
                    w,_,wyy=lapse(y,eps,steep)
                    dv= -y*p*p*wyy/(q*w*eps)
                return k*n,b*m-2j*k*n,k*dn,b*dm-2j*k*dn+dv*(m+eps*dm)
            return k*a[1],b*a[0]-2j*k*a[1]
        res=solve_ivp(rhs,(log(lo),log(hi)),state,method='DOP853',
                      atol=tol*.05,rtol=tol,max_step=.07 if in_layer else np.inf)
        if not res.success:
            raise RuntimeError(res.message)
        calls+=res.nfev
        state=res.y[:,-1]
    f=state[0]
    df=1j*f+state[1]  # f_X/q at the symmetry sphere
    a=f.conjugate()/f
    b=df.conjugate()/df
    # Unit outgoing Wronskian gives T = i/(f*df).  Evaluating (a-b)/2
    # would erase tiny transmissions in low-frequency higher multipoles.
    R,T=-.5*(a+b),1j/(f*df)
    cw=abs((f.conjugate()*df).imag-1.)
    dR=dT=0j
    if paired:
        h,dh=state[2],1j*state[2]+state[3]
        def phase_diff(F,H):
            return eps*(H.conjugate()*F-F.conjugate()*H)/(F*(F+eps*H))
        da,db=phase_diff(f,h), phase_diff(df,dh)
        dR=-.5*(da+db)
        dT=-eps*T*(f*dh+df*h+eps*h*dh)/((f+eps*h)*(df+eps*dh))
        cw=max(cw,abs(((f+eps*h).conjugate()*(df+eps*dh)).imag-1.))
    flux=max(abs(abs(R)**2+abs(T)**2-1.),abs(abs(R+dR)**2+abs(T+dT)**2-1.))
    return Pair(R,T,dR,dT,cw,flux,calls)

def direct_check(q:float, eps:float, ell:int=0, scalar:bool=True, steep:float=1.,
                 tol=3e-12, start=80.,order=17):
    """Independent full-line transfer check in log((1-s)/s).

    March a unit outgoing solution from the left across BOTH layers and project
    onto the incident and outgoing basis on the right. This uses neither the
    parity formula nor the difference ODE. To test asymptotic initialization,
    pass order=0 and a large start for plain plane-wave boundary data.
    """
    y0=min(.01,q/start,.85*eps if eps else 1.)
    m,n=complex_jost_start(y0,q,ell,scalar,order)
    f=cmath.exp(1j*q*X(y0))
    outgoing=np.array([f*m,f*(1j*m+n)])
    state=np.array([outgoing[0],-outgoing[1]])
    v0=log((1.-y0)/y0)
    pos=[v0]
    if eps:
        pos+=[log((1.-z)/z) for z in (eps,2*eps)]
    bound=pos+[0.]+[-v for v in reversed(pos)]
    def rhs(v,a):
        y=float(expit(-abs(v)))
        p=y*(1-y)
        val=potential(y,ell,scalar,eps,steep)
        return -q*a[1]/p,(q*q-val)*a[0]/(q*p)
    for start_v,stop_v in zip(bound,bound[1:]):
        sol=solve_ivp(rhs,(start_v,stop_v),state,method="DOP853",
                      atol=.03*tol,rtol=tol,max_step=.055)
        if not sol.success:
            raise RuntimeError(sol.message)
        state=sol.y[:,-1]
    A,B=np.linalg.solve(np.column_stack((outgoing.conjugate(),outgoing)),state)
    return B/A,1./A
