"""Check the two sharp rates and the energy limit of the large-throat family.

Uncapped example with a smooth switch h. All observables are theoretical.
The static auxiliary Riccati equation and the physical finite-frequency
equation are solved separately. Log frequencies avoid exponent underflow.
"""
from __future__ import annotations
from math import pi,exp,log,sinh,cosh,tanh,sqrt
import os
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.special import expit
from compute import save
from scattering import transition

def cutoff(t):
    """h(t)=chi(|t|) and derivatives one through three."""
    u=abs(t)
    if u<=1.:return 1.,0.,0.,0.
    if u>=2.:return 0.,0.,0.,0.
    a=1./(u-1.)
    b=1./(2.-u)
    z=a-b
    sign=1. if t>0. else -1.
    if abs(z)>120.:return float(z>0.),0.,0.,0.
    h=1./(1.+exp(-z))
    g=1./(1.+exp(z))
    c=h*g
    zp=-(a*a+b*b)
    zpp=2.*(a**3-b**3)
    zppp=-6.*(a**4+b**4)
    return h,sign*c*zp,c*(zpp+(1.-2*h)*zp**2),sign*c*(
        zppp+3*(1.-2*h)*zp*zpp+(1.-6*c)*zp**3)

A_H=2*quad(lambda t:cutoff(t)[1]**2,1.,2.,epsabs=1.e-13,epsrel=2.e-13)[0]

def potential(Y,N,d):
    if abs(Y)<=N or abs(Y)>=2*N or d==0.:return 0.
    h,hp,hpp,hppp=cutoff(Y/N)
    b=-d/N*hp
    c=-d/N**2*hpp
    f=-d/N**3*hppp
    return b*(2.+b)*.25-.5*f/(1.+b)+.75*(c/(1.+b))**2

def cost(d,N):
    def integrand(y):
        h,hp,hpp,_=cutoff(y/N)
        z=y-d*h
        m=1.-d/N*hp
        v=-d/N**2*hpp
        p=.5*(tanh(.5*y)+m*tanh(.5*z)-v/m)
        return p*p*m*exp(-abs(z))/(1.+exp(-abs(z)))**2
    # Tails past |y|=2N coincide with the reference. Integrate using
    # a finite maximum step in y to avoid losing the mass near y=d.
    points=list(range(-2*N,2*N+1,8))
    if points[-1]<2*N:points.append(2*N)
    out=sum(quad(integrand,a,b,epsabs=1.e-15,epsrel=2.e-13)[0]
        for a,b in zip(points[:-1],points[1:]))
    a=exp(-2*N)/(1.+exp(-2*N))
    return out+2*a*(1.-2.*a+4.*a*a/3.)

def static(d,N,ells=(0,1,2,5,10)):
    """Auxiliary Jost log derivative propagated across the two switches.

    The Riccati ODE is stiff for large N, so use an implicit solver.
    Track integral P^2 independently for an accuracy check.
    """
    a=np.array(ells,dtype=float)+.5
    def eq(t,u):
        P=u.reshape(3,-1)[0]
        rhs=2*a*P+P*P-potential(t*N,N,d)
        return N*np.stack([rhs,-P,-P*P]).ravel()
    def step(ini,upper,lower):
        sol=solve_ivp(eq,(upper,lower),ini.ravel(),method="Radau",rtol=3.e-10,
                      atol=7.e-14,max_step=.023)
        if not sol.success:raise ArithmeticError(sol.message)
        return sol.y[:,-1].reshape(3,-1)
    def free(vals,gap):
        p,h,j=vals
        v=np.exp(-2.*a*gap)
        r=p*(1.-v)/(2.*a)
        m=p*v/(1.+r)
        # Integrating P'=2 nu P+P² gives the integral of P².
        return np.stack([m,h+np.log1p(r),j+p-m-2.*a*np.log1p(r)])
    u=step(np.zeros((3,len(ells))),2.,1.)
    u=free(u,2*N)
    u=step(u,-1.,-2.)
    p,l,j=free(u,np.inf)
    def extra(t):
        _,hp,hpp,_=cutoff(t)
        return (hpp/(1.-d/N*hp))**2
    add=sum(quad(extra,t,t+1,epsabs=1.e-11,epsrel=3.e-12)[0] for t in (-2.,1.))
    integ=.25*(d*d/N)*(A_H+add/N**2)
    err=max(abs(2*a*l-integ+j))
    if err>2.e-9 or abs(l[0])>2.e-9:raise AssertionError((d,N,l,err))
    approx=-A_H/(4.*a)*(1.-.25/a**2)
    return [dict(d=d,N=N,r_min=4*cosh(.25*d)**2,ell=ell,ratio=exp(-2*L),
              logratio=-2*L,scaled=-2*L*N/d**2,limit=b,trace_error=err,
              W_integral=integ) for ell,L,b in zip(ells,l,approx)]

def outer(Y0,g,N,d):
    """First two inverse-kX transport terms for the far outgoing wave.

    At the starting y=Y0 the corrections from x/e^y != 1 and Q_* are
    exponentially small. b1,b2 are propagated backwards from Y0+38.
    """
    def V(y):return g+potential(y,N,d)
    def eq(Y,u):
        a=V(Y)
        ap=(V(Y+.001)-V(Y-.001))/.002
        return [u[0]+a,2.*u[1]+a*(u[0]+2.)-ap]
    sol=solve_ivp(eq,(Y0+38.,Y0),[-g,.5*g*(g-2.)],method="DOP853",
                  rtol=3.e-11,atol=1.e-13,max_step=1.)
    if not sol.success:raise ArithmeticError(sol.message)
    p,q=sol.y[:,-1]
    a,b=eq(Y0,[p,q])
    return p,q,a-p,b-2*q

def wave(d,N,ell=0,turn=1.5,start=135.,tol=1.4e-12):
    """Solve the physical scalar equation, scaled so no tiny powers are formed.

    Let f be the outgoing unit-amplitude solution in physical coordinate X.
    On either end set m=e^(nu Y) k^ell f/(2 cosh(Y/2)), Y=|y|.
    Integrate to the center. Combine scaled Wronskians and their conjugates.
    """
    assert start>=30. and N>=32
    logk=-turn*N
    Y0=log(start)-logk
    g=ell*(ell+1.)
    a=ell+.5
    v=1./(2j*start)
    phase=np.exp(1j*(start+(2.*Y0-exp(-Y0))*exp(logk)))
    slopes=(d,-d,0.)
    initial=np.empty((2,3),complex)
    for col,h in enumerate(slopes):
        b1,b2,c1,c2=outer(Y0,g,N,h)
        u=1.+b1*v+b2*v*v
        du=c1*v+c2*v*v
        e=exp(-Y0)
        m=start**ell/(1.+e)*phase
        initial[:,col]=m*u, m*(du+u*(ell+e/(1.+e)+1j*start*(1.+e)**2))
    def eq(Y,state):
        z,h=state.reshape(2,3)
        u=exp(logk+Y)*(1.+exp(-Y))**2
        V=np.array([potential(Y,N,d),potential(Y,N,-d),0.])
        return np.concatenate([h,2.*a*h+(V-u*u)*z])
    sol=solve_ivp(eq,(Y0,0.),initial.ravel(),method="DOP853",
                  rtol=tol,atol=tol*.01,max_step=min(6.,N/24))
    if not sol.success:raise ArithmeticError(sol.message)
    z,h=sol.y[:,-1].reshape(2,3)
    h-=a*z
    def wr(i,j):
        w=z[i]*h[j]+z[j]*h[i]
        r=-(z[i].conjugate()*h[j]+z[j]*h[i].conjugate())/w
        return w,r
    w,r=wr(0,1);w0,r0=wr(2,2)
    return w0/w,r-r0

def job(key):
    d,N=key
    T,R=wave(d,N)
    U,S=wave(d,N,start=290.,tol=3.e-13)
    return dict(d=d,N=N,log_k=-1.5*N,ell=0,T_real=U.real,T_imag=U.imag,
        dR_real=S.real,dR_imag=S.imag,scaled_R_imag=S.imag*N/d,limit=pi,
        delta_T=abs(U-T),delta_R=abs(S-R))

def generate():
    from concurrent.futures import ProcessPoolExecutor
    cases=[(d,N) for d in (1.,4.,8.) for N in (32,64,128,256,512,1024,2048) if N>=d*d]
    print("A_h",A_H,"dipole", -4*A_H/27.,flush=True)
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1,4)) as pool:
        rows=[r for group in pool.map(static,*zip(*cases)) for r in group]
        save('large_thresholds',rows)
        waves=list(pool.map(job,[case for case in cases if case[0]!=4.]))
        save('large_waves',waves)
    costrows=[]
    for d in (1.,4.,8.,12.,16.):
        for N in (64,128,256):
            if 4*d>N:continue
            costrows.append(dict(d=d,N=N,throat_over_M=4*cosh(.25*d)**2,
                             deficit=cost(d,N)))
    save('large_cost',costrows)
    for r in waves:print(r["d"],r["N"],r["scaled_R_imag"],max(r["delta_T"],r["delta_R"]))
    assert max(max(r["delta_T"],r["delta_R"]) for r in waves)<2.e-6
    assert max(abs(c['deficit']-1/3) for c in costrows)<2.e-11
    assert max(abs(t['scaled_R_imag']-pi) for t in waves if t["N"]==2048)<.01
if __name__=="__main__":generate()

