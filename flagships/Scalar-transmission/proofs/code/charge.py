"""All Reissner–Nordström charge ratios and the sharp summary distance.

Set horizon radius r_+=1. xi=r_-/r_+ lies in [0,1].
delta is the common relative tolerance on (threshold length, trace 1, trace 2).
"""
import math
from math import log1p,sqrt
import numpy as np
from scipy.special import betainc,beta
from scipy.optimize import brentq
from scipy.integrate import quad
from compute import save
from thresholds import cost

def bg(z,xi):
    u=(z-1.)/z
    c=1.-xi
    F=u*(c+xi*u)
    I=log1p(c/(z-1.))/c if c else 1./(z-1.)
    P=c/2.+xi/3.
    PIN=.5*c*u**2+xi*u**3/3.
    # (c+xi t)(c+2xi t)^2 = c^3+5c^2 xi t+8c xi^2 t^2+4 xi^3 t^3
    co=(c**3,5*c*c*xi,8*c*xi**2,4*xi**3)
    J=0.
    JIN=0.
    for j,a in enumerate(co):
        J+=a*beta(2+j,5)
        JIN+=a*beta(2+j,5)*betainc(2+j,5,u)
    return F,I,P,PIN,J,JIN

def test(z,xi,alpha=1.,delta=0.):
    F,I,P,PIN,J,JIN=bg(z,xi)
    cap=alpha*(1.-delta)
    if 1<=cap*I:return 1.-cap*I,-math.inf,-math.inf
    g=cap/(1.-cap*I)
    D=PIN+delta*P-g/z**2
    H=F/z+g/z**2
    return 1.-cap*I,D,JIN+delta*J-cost(H,D)

def crossing(xi,which=2,alpha=1.):
    # For alpha=1 only one zero occurs for each of the three constraints.
    return brentq(lambda z:test(z,xi,alpha)[which],1+1.e-12,30.+10.*alpha,xtol=1.e-14)

def distance(z,xi,alpha=1.,which=2):
    """Infimal relative tolerance, not necessarily attained."""
    if test(z,xi,alpha)[which]>=0:return 0.
    return brentq(lambda d:test(z,xi,alpha,d)[which],0,1.,xtol=2.e-14)

def check(z,xi):
    # Cross-check all expressions using dr integrals away from either end.
    F=lambda r:(1-1/r)*(1-xi/r)
    dF=lambda r:((1+xi)-2*xi/r)/(r*r)
    Q2=lambda r:F(r)*(dF(r)/r)**2
    g=lambda r:F(r)/r**2
    a=lambda fn,l,h:quad(fn,l,h,epsabs=1.e-13,epsrel=1.e-13)[0]
    computed=(F(z),a(lambda r:1/(F(r)*r*r),z,np.inf),a(g,1.,np.inf),a(g,1,z),
              a(Q2,1,np.inf),a(Q2,1,z))
    return max(abs(x-y) for x,y in zip(computed,bg(z,xi)))

def generate():
    rows=[]
    for theta in np.linspace(0,.5*np.pi,201):
        e=math.sin(theta)
        xi=float(np.clip(math.tan(.5*theta)**2,0.,1.)) if e<1. else 1.
        m=2./(1+xi)
        z0,z1,z2=[crossing(xi,j) for j in range(3)]
        rows.append(dict(xi=xi,charge_over_M=e,rh_over_M=m,
                length_only=z0*m,length_and_first=z1*m,all_three=z2*m,
                z0=z0,z1=z1,z2=z2,direct_check=check(z2,xi)))
    save('charge_thresholds',rows)
    print('largest cross-check error',max(x['direct_check'] for x in rows))
    curves=[]
    for xi in (0.,.5,1.):
        m=2./(1+xi)
        for z in np.linspace(1.01,5.51,301):
            curves.append(dict(xi=xi,z=z,b_over_M=m*z,
                         tolerance_one=distance(z,xi,which=0),
                         tolerance_two=distance(z,xi,which=1),
                         tolerance_three=distance(z,xi)))
    save('tolerance_curves',curves)
    cases=[]
    for xi in (0.,.5,1.):
        for bM in (2.5,3.,4.,5.,6.,7.,7.5,8.):
            z=bM*(1.+xi)/2.
            cases.append(dict(xi=xi,b_over_M=bM,z=z,
                    one=distance(z,xi,which=0),two=distance(z,xi,which=1),
                    three=distance(z,xi)))
    save('tolerance_cases',cases)
    for t in cases[:8]:print(t)
    clocks=[]
    for xi in (0.,1.):
        for z in np.linspace(1.005,6.005,251):
            c=1/bg(z,xi)[1]
            v=brentq(lambda a:test(z,xi,a)[2],0,c,xtol=1e-15)
            clocks.append(dict(xi=xi,z=z,b_over_M=2*z/(1+xi),sup_alpha=v))
    save('clock_thresholds',clocks)
if __name__=='__main__':generate()
