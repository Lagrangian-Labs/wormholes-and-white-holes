"""Dimensionless scalar-power bounds and two smooth one-throat realizations.

We set the horizon radius r_h=1 and move the matching point to x=0.
r_h=2M in Schwarzschild (nu=1), r_h=M in extremal RN (nu=2).
The optical coordinate is x. On the interior use t=-x >= 0, and
h(x) = f'(x,0)/f(x,0) for the Jost solution from the *left*.
No measured data, assumed matter theory, or fitting to a sky observation.
"""
from __future__ import annotations
from functools import lru_cache
import math
from math import exp, log, sqrt, asinh, sinh, cosh, tanh
from dataclasses import dataclass
import mpmath as mp
import numpy as np
from scipy.special import beta, betainc, expit
from scipy.integrate import solve_ivp, quad, quad_vec
from scipy.optimize import brentq
from compute import save

def cost(H,D):
    """Best lower bound on integral of Q^2 in the interior."""
    if D <= 0.:
        return math.inf
    if D>=H:
        return 4*H**3/3
    return (2*H**3/3+H**4/(4*D)+H*H*D/2-D**3/12)

@dataclass(frozen=True)
class Values:
    z:float
    nu:int
    alpha:float
    I:float
    g:float
    H:float
    D:float
    J:float
    m:float

    @property
    def lower(self):
        return cost(self.H,self.D)

    @property
    def slack(self):
        return self.J - self.lower

def spec(z,nu=1,alpha=1.):
    """Targets for matching three summaries of the scalar s wave."""
    if z<=1 or nu not in (1,2) or alpha<=0:
        raise ValueError('requires z>1, nu=1 or 2, alpha>0')
    u=1.-1./z
    I=-math.log1p(-1./z) if nu==1 else 1./(z-1.)   # exterior, NOT the same for nu=1 and 2
    if alpha*I>=1.:
        raise ValueError('exterior alone exhausts the scalar inverse capacity')
    g=1./(1./alpha-I)
    H=u**nu/z+g/z**2
    D=u**(nu+1)/(nu+1)-g/z**2
    J=nu**2*beta(3*nu-1,5)*betainc(3*nu-1,5,u)
    return Values(z,nu,alpha,I,g,H,D,J,log(alpha*z/g))

def roots(nu,alpha=1.):
    z0=1./(-math.expm1(-1./alpha)) if nu==1 else 1.+alpha
    z1=brentq(lambda z:spec(z,nu,alpha).D,z0+1e-9,100*(1.+alpha),xtol=1.e-14)
    z2=brentq(lambda z:spec(z,nu,alpha).slack,z1+1.e-8,100*(1.+alpha),xtol=1.e-14)
    return z0,z1,z2

def original_coordinate(z,nu):
    """Independent high-precision integration in r. No incomplete beta function,
    logarithm, or substituted polynomial for computing the background moments."""
    z=mp.mpf(z)
    F=lambda r:(1-1/r)**nu
    Q=lambda r:nu*(1-1/r)**(2*nu-1)/r**3
    F0=F(z)
    I=mp.quad(lambda r:1/(r*r*F(r)),[z,mp.inf])
    P=mp.quad(lambda r:F(r)/(r*r),[1,z])
    J=mp.quad(lambda r:Q(r)**2/F(r),[1,z])
    g=1/(1-I)
    H=F0/z+g/z**2
    D=P-g/z**2
    if D<=0:
        return I,g,H,D,J,mp.inf
    # Independently integrate the optimized lower bound over the value of h.
    s=max(mp.mpf(0),(H**2-D**2)/(2*D))
    minimum=mp.quad(lambda h:2*h*mp.sqrt(h*h+s*s)+2*h*h,[0,H])-s*s*D
    return I,g,H,D,J,minimum

def high_precision(nu):
    with mp.workdps(50):
        z0,z1,z2=roots(nu)
        first=mp.findroot(lambda z:original_coordinate(z,nu)[3],(z1-.01,z1+.01))
        def f(z):
            *_,j,low=original_coordinate(z,nu)
            return j-low
        third=mp.findroot(f,(z2-.01,z2+.01))
        I,g,H,D,J,low=original_coordinate(third,nu)
        assert abs(third-z2)<mp.mpf('1e-11') and abs(first-z1)<mp.mpf('1e-11')
        c=2 if nu==1 else 1
        row=dict(nu=nu,rh_over_M=c,z0=z0,z1=first,z2=third,first_b_over_M=first*c,
                 second_b_over_M=third*c,I=I,g=g,H=H,D=D,J=J,lower=low,
                 slopelog=mp.log((H+D)/(H-D))-mp.log(third/g),
                 slack_minus=f(third-mp.mpf('1e-9')),slack_plus=f(third+mp.mpf('1e-9')))
        return {key:mp.nstr(v,30) if isinstance(v,mp.mpf) else v for key,v in row.items()}

def step(z):
    """A smooth unit step with all derivatives zero at 0 and 1."""
    if z<=0.:return 0.,0.
    if z>=1.:return 1.,0.
    v=1/(1-z)-1/z
    a=expit(v)
    return a,a*expit(-v)*(1/z**2+1/(1-z)**2)

def bump(z):
    if z<=0 or z>=1:return 0.,0.
    a=exp(4.-1./(z*(1-z)))
    return a,a*(1./z**2-1./(1-z)**2)

def integral(fn,a,b):
    return quad(fn,a,b,epsabs=5e-14,epsrel=2e-13,limit=300)[0]

@lru_cache(None)
def bump_moments():
    return tuple(integral(fn,0.,1.) for fn in (
        lambda x:bump(x)[0],lambda x:bump(x)[0]**2,
        lambda x:bump(x)[0]**4,lambda x:bump(x)[1]**2))

class Matched:
    """A smooth positive-radius geometry with exactly one throat.

    The left logarithmic derivative has a prescribed exterior continuation,
    an almost optimal decreasing-in-t core, a taper, and a negative bump.
    One negative bump is sufficient for the numerical examples.
    """
    def __init__(self,nu,z,eta=.07,N=6.):
        self.v=v=spec(z,nu)
        self.nu=nu; self.z=z; self.eta=eta; self.N=N
        assert v.D<v.H and v.slack>0.
        def rhs(t,a):
            r,h=a
            y=1./r
            return [-(1-y)**nu,h*h-nu*y**3*(1-y)**(2*nu-1)]
        self.ext=solve_ivp(rhs,(0,eta),[z,v.H],dense_output=True,method='DOP853',
                           rtol=2.e-13,atol=1.e-14).sol
        # Vary the core norm. The negative bump supplies the log and norm
        # differences. Its width and amplitude are fixed by those differences.
        self.cache={}
        def mismatch(dc):return self.parts(dc)['J']-v.J
        dc_hi=brentq(lambda d:self.moments(d)[1]-v.D,.75*v.D,1.02*v.D)
        dc_lo=brentq(lambda d:self.moments(d)[0]-v.m,.002*v.D,dc_hi)
        # Both bounds are open. Work a small distance away from each.
        lo=dc_lo+.01*(dc_hi-dc_lo)
        hi=dc_hi-.0001*(dc_hi-dc_lo)
        if mismatch(hi)>=0:
            raise ValueError("outer join consumes the available slack, decrease eta")
        self.dc=brentq(mismatch,lo,hi,xtol=1.e-15,rtol=1.e-14)
        self.values=self.parts(self.dc)
        self.s=self.rate(self.dc)
        self.t1=N/self.s; self.t2=(N+1.)/self.s
        self.end=self.t2+self.values['width']
        self.nodes=[0.,self.eta,self.t1,self.t2,self.end]
    def rate(self,dc):
        return (self.v.H**2-dc**2)/(2*dc)
    def core(self,t,s):
        z=asinh(s/self.v.H)+s*t
        h=s/sinh(z)
        return h,-s*h/tanh(z)
    def core_join(self,t,s):
        V,D=self.core(t,s)
        if t<self.eta:
            r,h=self.ext(t)
            y=1./r
            d=h*h-self.nu*y**3*(1-y)**(2*self.nu-1)
            a,b=step(t/self.eta)
            return h+a*(V-h), d+a*(D-d)+b*(V-h)/self.eta
        if s*t>self.N:
            a,b=step(s*t-self.N)
            return (1-a)*V,(1-a)*D-s*b*V
        return V,D
    def moments(self,dc):
        if dc in self.cache:
            return self.cache[dc]
        s=self.rate(dc)
        def f(t):
            h,d=self.core_join(t,s)
            return np.array([h,h*h,(h*h-d)**2])
        pts=[0,self.eta,self.N/s,(self.N+1)/s]
        ans=sum(quad_vec(f,l,r,epsabs=1.e-13,epsrel=3.e-13)[0] for l,r in zip(pts,pts[1:]))
        self.cache[dc]=ans
        return ans
    def parts(self,dc):
        m,d,j=self.moments(dc)
        c1,c2,c4,cd=bump_moments()
        mass=m-self.v.m
        norm=self.v.D-d
        width=mass*mass*c2/(norm*c1*c1)
        amp=mass/(width*c1)
        J=j+width*amp**4*c4+amp**2/width*cd
        return dict(core_log=m,core_norm=d,core_J=j,mass=mass,norm=norm,
                    width=width,amplitude=amp,J=J)
    def profile(self,t):
        if t<=self.t2:
            return self.core_join(t,self.s)
        a,b=bump((t-self.t2)/self.values['width'])
        return -self.values['amplitude']*a,-self.values['amplitude']*b/self.values['width']
    def Q(self,t):
        h,d=self.profile(t)
        return h*h-d
    def verify(self):
        """Directly evolve r and moments of Q, bypassing the design formulas."""
        v=self.v
        def rhs(t,state):
            r,u,I,P,J=state
            q=self.Q(t)
            return u,q*r,1./r**2,q,q*q
        def event(t,state):
            return state[1]
        state=[self.z,-(1-1/self.z)**self.nu,0.,0.,0.]
        crossings=[]
        rows=[]
        for l,r in zip(self.nodes,self.nodes[1:]):
            span=np.linspace(l,r,321)
            sol=solve_ivp(rhs,(l,r),state,t_eval=span,events=event,method='DOP853',
                        rtol=1.2e-13,atol=2.e-15,max_step=(r-l)/70)
            assert sol.success
            crossings.extend(zip(sol.t_events[0],sol.y_events[0]))
            state=sol.y[:,-1]
            for t,rad,dr in zip(sol.t,*sol.y[:2]):
                rows.append(dict(nu=self.nu,z=self.z,x=-t,r=rad,rx=-dr,Q=self.Q(t)))
        assert len(crossings)==1
        rt,alpha,I,P,J=state
        I+=1/(rt*alpha)   # integrate the exact linear end
        C=1/(v.I+I)
        first=P-(1-1/v.z)**self.nu/v.z-(1-1/v.z)**(self.nu+1)/(self.nu+1)
        second=J-v.J
        x,y=crossings[0]
        row=dict(nu=self.nu,z=self.z,join=self.eta,N=self.N,dc=self.dc,rate=self.s,
             t1=self.t1,t2=self.t2,end=self.end,**self.values,exterior_I=v.I,
             alpha=alpha,C=C,threshold_length=C/alpha,first_error=first,
             second_error=second,throat_x=-x,throat_r=y[0],throat_curvature=self.Q(x))
        assert max(abs(alpha-1),abs(C-1),abs(first),abs(second))<2.e-9
        return row,rows

def examples():
    return [Matched(1,4.,eta=.13),Matched(2,5.6,eta=.22)]

def generate():
    bh=[]; curves=[]
    for nu in [1,2]:
        row=high_precision(nu)
        print(row)
        bh.append(row)
        z0,z1,z2=roots(nu)
        for z in np.linspace(z1+.0002,z2+1.6,400):
            r=spec(z,nu)
            curves.append(dict(nu=nu,z=z,D=r.D,H=r.H,J=r.J,lower=r.lower,slack=r.slack))
    save('thresholds',bh);save('threshold_curves',curves)
    rows=[];grids=[]
    for v in examples():
        a,b=v.verify()
        print(a)
        rows.append(a);grids.extend(b)
    save('matched_geometries',rows)
    save('matched_profiles',grids)

if __name__=='__main__':generate()
