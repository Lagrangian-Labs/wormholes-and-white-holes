"""Four-agree / fifth-disagrees test of the two-field rigidity note.

Dimensionless M=1. The wormhole is reflection symmetric and has equal
asymptotic clock rates. Construction in auxiliary optical coordinate y,
cross-check by integration of the physical wave equation at real frequency.
"""
from __future__ import annotations
from math import exp,log,sqrt,pi,tanh,cosh
from functools import lru_cache
import numpy as np
from scipy.integrate import quad,solve_ivp
from scipy.optimize import root
from compute import save
from scattering import complex_jost_start,scatter

L=3.0
def bump(y):
    return exp(1.-1./(1.-(y/L)**2)) if abs(y)<L else 0.

area=2.*quad(bump,0.,L,epsabs=1.e-14,epsrel=1.e-13)[0]
variance=2.*quad(lambda y:bump(y)*y*y,0.,L,epsabs=1.e-14,epsrel=1.e-13)[0]/area
def basis(y):
    g=bump(y)/area
    return (variance-y*y)*g,g

def loga_all(pars,nus,tol=6.e-13):
    """Use evenness at y=0. Also integrate the two parameter derivatives."""
    a,b=pars
    nu=np.asarray(nus)
    def eq(y,A):
        m,p,f,q,g,r=A.reshape(6,-1)
        F,G=basis(y)
        W=a*F+b*G
        return np.array([p,2*nu*p+W*m,q,2*nu*q+W*f+F*m,r,2*nu*r+W*g+G*m]).ravel()
    state=np.zeros((6,len(nus)));state[0]=1.
    sol=solve_ivp(eq,(L,0.),state.ravel(),method='DOP853',rtol=tol,atol=.015*tol)
    if not sol.success:raise RuntimeError(sol.message)
    m,p,f,q,g,r=sol.y[:,-1].reshape(6,-1)
    val=m*(m-p/nu)
    F=f*(2*m-p/nu)-m*q/nu
    G=g*(2*m-p/nu)-m*r/nu
    return np.log(val), np.stack([F/val,G/val],axis=-1)

@lru_cache(None)
def Cnu(nu):
    # C_nu = <f,(-d²+4nu²)^-1 f>
    def eq(y,A):
        F,G=basis(y)
        return [F-2*nu*A[0],2*F*A[0]]
    sol=solve_ivp(eq,(-L,L),[0,0],rtol=1.e-12,atol=2.e-15,method="DOP853")
    return sol.y[1,-1]/(4*nu)

def match(nus,k):
    a,b=nus
    ca,cb=Cnu(a),Cnu(b)
    coef=(ca*b*b-cb*a*a)/(b*b-a*a)
    t=sqrt(2.*a*a*k/(coef-ca))
    def residual(p):
        y,jac=loga_all(p,nus)
        return y-k*np.array(nus),jac
    res=root(residual,[t,t*t*coef],jac=True,method="hybr",tol=3.e-12)
    if max(abs(res.fun))>1.e-11:raise ValueError(res)
    return tuple(res.x)

class Component:
    def __init__(self,pars,k):
        self.pars=pars
        self.a=exp(k/4.)
        def eq(y,Z):
            return Z[1],(.25+self.W(y))*Z[0]
        sol=solve_ivp(eq,(0.,L),[1.,0.],rtol=2.e-13,atol=5.e-15,method='DOP853',
                      dense_output=True,max_step=.05)
        A,D=sol.y[:,-1]
        self.scale=self.a/((A/2+D)*exp(-L/2))
        self.b=self.scale*(A/2-D)*exp(L/2)
        self.sol=sol.sol
    def W(self,y):
        f,g=basis(y)
        return self.pars[0]*f+self.pars[1]*g
    def vals(self,y):
        yp=abs(y)
        if yp<=L:
            v,d=self.scale*self.sol(yp)
        else:
            t=exp(.5*yp)
            v=self.a*t+self.b/t
            d=.5*(self.a*t-self.b/t)
        return v,d if y>=0 else -d

class Geometry:
    def __init__(self,k=.001):
        self.k=k
        self.w=Component(match((1.5,2.5),k),k)
        self.v=Component(match((.5,1.5),k),k)
    def items(self,y):
        w,dw=self.w.vals(y)
        v,dv=self.v.vals(y)
        we=self.w.W(y)
        vs=self.v.W(y)
        r=w*v
        ry=dw*v+w*dv
        ryy=(.5+we+vs)*r+2*dw*dv
        B=1./w**4
        Q=(.5+we+vs-2*(dw/w)**2)*B
        return dict(y=y,w=w,v=v,We=we,Ws=vs,r=r,ry=ry,ryy=ryy,A=(v/w)**2,B=B,Q=Q)
    def inspect(self,n=601):
        grid=[self.items(y) for y in np.linspace(-L,L,n)]
        summary=dict(eta=self.k,em_t=self.w.pars[0],em_c=self.w.pars[1],sc_t=self.v.pars[0],
              sc_c=self.v.pars[1],a=self.w.a,b_w=self.w.b,b_v=self.v.b,
              min_r=min(v['r'] for v in grid),min_ryy=min(v['ryy'] for v in grid),
              min_w=min(v['w'] for v in grid),min_v=min(v['v'] for v in grid),
              min_A=min(v['A'] for v in grid))
        return summary,grid
    def predicted(self,scalar=True):
        ell=np.arange(0 if scalar else 1,7)
        nu=ell+.5
        c=self.v if scalar else self.w
        la=loga_all(c.pars,nu)[0]
        ratio=np.exp(2*(self.k*nu-la))
        return dict(zip(ell,ratio))

def outside(q,m,yb,ell,scalar,tol=1.e-12,far=55.):
    """Physical outgoing solution in the exact RN-like tail, at y=+L.
    Tail potential has effective mass m=a*b_w. Phase convention immaterial.
    """
    qeff=q*m
    y0=min(.008,qeff/far,.8*yb)
    init=complex_jost_start(y0,qeff,ell,scalar,18)
    def eq(t,a):
        y=exp(t);p=y*(1-y)
        k=-y*qeff/(p*p)
        b=-y*(ell*(ell+1)+2.*int(scalar)*p)/qeff
        return k*a[1],b*a[0]-2j*k*a[1]
    sol=solve_ivp(eq,(log(y0),log(yb)),init,rtol=tol,atol=.03*tol,method="DOP853")
    if not sol.success:raise RuntimeError(sol.message)
    v,d=sol.y[:,-1]
    return [v,q*(1j*v+d)]

def physical_power(geo,q,ell,scalar,tol=1.e-12):
    """Integrate in y with state (psi,psi_x), without auxiliary determinants."""
    a,b=geo.w.a,geo.w.b
    if b<=0:raise ValueError("choose smaller deformation to retain positive tail mass")
    init=outside(q,a*b,b/(a*exp(L)+b),ell,scalar,tol)
    def eq(y,u):
        w,dw=geo.w.vals(y)
        B=w**(-4)
        V=ell*(ell+1)*B
        if scalar:V+=B*(.5+geo.w.W(y)+geo.v.W(y)-2*(dw/w)**2)
        return [w*w*u[1], w*w*(V-q*q)*u[0]]
    sol=solve_ivp(eq,(L,0.),init,rtol=tol,atol=tol*.02,method='DOP853',max_step=.07)
    if not sol.success:raise RuntimeError(sol.message)
    z,d=sol.y[:,-1]
    return (q/abs(z*d))**2


def benchmark_power(ell,scalar):
    """ERN leading coefficient for k^(4*ell+2)."""
    nu=ell+.5
    double=math_prod(range(1,2*ell,2))
    a=1. if scalar else ell/(ell+1.)
    return 1./(nu*nu*double**4*a*a)
from math import prod as math_prod

def one_run(job):
    """Worker for a single real frequency. Geometry passed as a solved ODE interpolant."""
    geo,q,ell,s,target=job
    wh=physical_power(geo,q,ell,s)
    rn=abs(scatter(q,ell=ell,scalar=s,tol=7.e-13,order=18,start=57.).T)**2
    coeff=benchmark_power(ell,s)
    return dict(eta=geo.k,sector="scalar" if s else "Maxwell",ell=ell,omegaM=q,
                power_WH=wh,power_ERN=rn,ratio=wh/rn,limit=target,
                diff=wh/rn-target,reference_scaled=rn/(q**(4*ell+2)*coeff))

def generate():
    from concurrent.futures import ProcessPoolExecutor
    import os
    grids=[];rows=[];pars=[];limits=[];jobs=[]
    for eta in (.001,.005,.010):
        geo=Geometry(eta)
        p,a=geo.inspect(1201)
        p['min_ry_over_y']=min(t['ry']/t['y'] for t in a if t['y']>0)
        pars.append(p)
        grids+=[dict(eta=eta,**t) for t in a]
        assert p['min_ry_over_y']>0. and min(p['b_v'],p['b_w'])>0
        print("profile",eta,"min r",p['min_r'],"min r_yy",p['min_ryy'],flush=True)
        for scalar in (True,False):
            pred=geo.predicted(scalar)
            val=[]
            for ell in pred:
                nu=ell+.5
                F=-.5*nu*log(pred[ell])
                val.append((nu*nu,F))
                limits.append(dict(eta=eta,sector="scalar" if scalar else "Maxwell",
                     ell=ell,nu=nu,ratio=pred[ell],F=F))
                if ell<=(2 if scalar else 3):
                    for q in [1.e-2,1.e-3,1.e-4,1.e-5,1.e-6,1.e-7,1.e-8,1.e-9,1.e-10,1.e-11]:
                        jobs.append((geo,q,ell,scalar,pred[ell]))
            slopes=np.diff([a[1] for a in val])/np.diff([a[0] for a in val])
            assert max(np.diff(slopes))<0. and max(abs(a[1]) for a in val[:2])<1.e-12
            print("next coefficient",scalar,val[2],pred[2 if scalar else 3],flush=True)
    with ProcessPoolExecutor(max_workers=min(4,os.cpu_count() or 1)) as pool:
        rows=list(pool.map(one_run,jobs,chunksize=3))
    save('four_parameters',pars)
    save('four_profiles',grids)
    save('five_limits',limits)
    save('five_waves',rows)
    for scale in (.001,.005,.010):
        direct=[t for t in rows if t['omegaM']==1e-11 and t['eta']==scale]
        err=max(abs(t['diff']) for t in direct)
        print('max difference from leading approximation',scale,err)
        assert err<3.e-8

if __name__=='__main__': generate()
