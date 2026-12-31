"""Scarcity of information in finitely many waves on a compact frequency interval.

Reference is the c=1 ultrastatic member of the classified wormhole family.
Each deformation preserves the whole Maxwell potential. The scalar is
integrated in divergence form through the narrow region, including q=0.
All lengths are in units of M.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from compute import save
from five_modes import outside

def cut(t):
    return math.exp(-t*t/(1.-t*t)) if abs(t)<1. else 0.

def coord(x):
    # x = 2*(y+sinh y). Newton is well conditioned in the tiny central region.
    y=.25*x
    for _ in range(3):
        y-=(2.*(y+math.sinh(y))-x)/(2.*(1.+math.cosh(y)))
    return y

def frame(x):
    y=coord(x)
    return 2.*(1.+math.cosh(y)),math.tanh(.5*y)

def incoming_at_edge(delta,q,ell):
    # Right outgoing wave. A constant phase cancels in the ratio.
    y=coord(delta)
    r,rp=frame(delta)
    if q==0.:
        nu=ell+.5
        phi=math.exp(-nu*y)/math.sqrt(r)
        return np.array([phi,-(.5*rp+nu)*phi*r])
    v,vp=outside(q,1.,1./(1.+math.exp(y)),ell,True,2.e-13,65.)
    return np.array([v/r,r*vp-rp*v])

def core(t,state,eps,q,ell):
    delta=eps**4
    r=frame(delta*t)[0]
    a=1.+(1./eps-1.)*cut(t)
    h=(r/a)**2
    g=ell*(ell+1)
    return delta*np.array([state[1]/h, (g/r**2-q*q)*h*state[0]])

def transfer(eps,q,ell,tol=3.e-13,step=.035):
    delta=eps**4
    initial=incoming_at_edge(delta,q,ell)
    def propagate(change):
        def eq(t,u):
            if change:return core(t,u,eps,q,ell)
            h=frame(delta*t)[0]**2
            return delta*np.array([u[1]/h,(ell*(ell+1)-q*q*h)*u[0]])
        sol=solve_ivp(eq,(1.,0.),initial,method="DOP853",
                      rtol=tol,atol=tol*.005,max_step=step)
        if not sol.success:raise ArithmeticError(sol.message)
        return sol.y[:,-1]
    a,b=propagate(False)
    c,d=propagate(True)
    if q==0.:assert abs(a*b+ell+.5)<1.e-11
    return abs((a*b)/(c*d))**2

def energy(eps):
    # Inside use (h' - h R'/R)^2, h=1/Omega. Outside subtract the reference core.
    delta=eps**4
    def integrand(t):
        r,rp=frame(delta*t)
        h=1.+(1./eps-1.)*cut(t)
        hp=-(1./eps-1.)*2*t*cut(t)/(1-t*t)**2 if t<1. else 0.
        return (hp-h*delta*rp/r)**2-(delta*rp/r)**2
    return 1./3+2*quad(integrand,0.,1.,epsabs=1.e-12,epsrel=3.e-13)[0]/delta

def generate():
    rows=[]
    norm=quad(lambda t:cut(t)**2,0.,1.,epsabs=1.e-14,epsrel=1.e-13)[0]
    for eps in (.3,.1,.03,.01,.003,.001):
        cost=energy(eps)
        assert cost>2.*(1./eps-1.)**2/eps**4
        for ell in range(4):
            for q in (0.,.03,.3,1.,3.):
                ratio=transfer(eps,q,ell)
                pred=1.-.5*(ell+.5)*norm*eps**2
                if q==0. and eps==.001:assert abs(pred-ratio)<3.e-9
                if ell==0 and q==0.:
                    def inv(t):
                        r=frame(eps**4*t)[0]
                        return ((1.+(1./eps-1.)*cut(t))**2-1.)/r**2
                    exact=(1.+2.*eps**4*quad(inv,0.,1.,epsrel=1.e-13)[0])**-2
                    assert abs(exact-ratio)<1.e-12
                rows.append(dict(epsilon=eps,delta=eps**4,throat_over_M=4*eps,
                    energy_times_M=cost,ell=ell,q=q,ratio=ratio,
                    error=abs(ratio-1.),scaled_error=abs(ratio-1.)/eps**2))
        print(eps, max(t['error'] for t in rows if t['epsilon']==eps),cost)
    save("shrinking_throat",rows)
if __name__=="__main__":generate()

