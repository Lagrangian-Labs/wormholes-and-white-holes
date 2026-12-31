"""Direct s-wave spectra of the single-throat geometries from thresholds.py.

Real frequencies k=omega r_h, x in r_h, normalized incident amplitude from
the common exterior on the right. No use of the trace identities to set the
scattering amplitudes. An independent adaptive integration checks the
fourth-order commutator-free transfer method.
"""
from __future__ import annotations
import os
import math
import cmath
from math import log, exp, sqrt, comb, pi, ceil
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit
from thresholds import spec, Matched, examples
from compute import save

def outer_terms(k,y,nu,order):
    """Outgoing Jost expansion e^(ikx)*m in y=1/r, including dy/dx.
    Solve (y²(1−y)^nu m_y)'−2ik m_y−nu y(1−y)^(nu−1)m=0.
    Return m, m_x; accuracy is tested by moving the initial point outward.
    """
    c=[1.+0j]
    for n in range(order):
        a=(n+1)*sum((-y)**j*comb(nu,j)*(n-j)*c[n-j] for j in range(min(nu,n)+1))
        a-=nu*y*sum((-y)**j*comb(nu-1,j)*c[n-j-1] for j in range(min(nu,n)))
        c.append(a*y/(2j*k*(n+1)))
    return sum(c),-y*(1-y)**nu*sum(j*v for j,v in enumerate(c))

def radial_x(y,nu):
    a=1/y-1
    return a+nu*math.log(a)-(1/a if nu==2 else 0.)

def outer(k,yb,nu,far=42.,order=20,tol=3.e-12):
    """Outgoing solution at yb, with plane wave reference phase zero there."""
    y0=min(yb,k/far)
    init=outer_terms(k,y0,nu,order)
    if y0==yb:
        m,d=init
    else:
        def eq(t,a):
            y=exp(t)
            inv=-1./(y*(1.-y)**nu)
            return inv*a[1],-nu*y*y*(1.-y)**(nu-1)*a[0]-2j*k*inv*a[1]
        sol=solve_ivp(eq,(log(y0),log(yb)),init,method="DOP853",rtol=tol,atol=tol*.005)
        if not sol.success: raise RuntimeError(sol.message)
        m,d=sol.y[:,-1]
    return np.array([m,d+1j*k*m])

def horizon(k,z,nu,far=42.,order=20,tol=3.e-12):
    """Ingoing BH solution at b.  ERN is symmetric.  For Schwarzschild
    use a convergent Frobenius expansion at u=1-1/r=0 and integrate outwards.
    """
    u=1-1/z
    if nu==2:
        m,d=outer(k,u,2,far,order,tol)
        return np.array([m,-d])
    u0=.08
    c=[1.+0j]
    for n in range(order):
        a=(2*n*(n+1)+1)*c[n]-(n*n*u0*c[n-1] if n else 0)
        c.append(a*u0/((n+1)*(n+1-2j*k)))
    init=[sum(c),(1-u0)**2*sum(j*v for j,v in enumerate(c))]
    def eq(t,a):
        inv=1/(t*(1-t)**2)
        return inv*a[1],(1-t)*a[0]+2j*k*inv*a[1]
    sol=solve_ivp(eq,(u0,u),init,method="DOP853",rtol=tol,atol=tol*.006)
    if not sol.success: raise RuntimeError(sol.message)
    m,d=sol.y[:,-1]
    return np.array([m,d-1j*k*m])

def coefficients(k,right,left):
    """Return normalized complex reflection, transmission modulus and flux residual."""
    wr=right[0]*left[1]-right[1]*left[0]
    rv=-(right[0].conjugate()*left[1]-right[1].conjugate()*left[0])/wr
    tv=2*k/abs(wr)
    return rv,tv,abs(abs(rv)**2+tv*tv-1.)

def direct(model,k,tol=3.e-12):
    """Direct physical-coordinate shooting, no core formula or propagator mesh."""
    init=np.array([1.+0j,-1j*k])
    def eq(t,a):
        return -a[1],(k*k-model.Q(t))*a[0]
    for r,l in zip(reversed(model.nodes),reversed(model.nodes[:-1])):
        sol=solve_ivp(eq,(r,l),init,method='DOP853',rtol=tol,atol=tol*.01,
                      max_step=(r-l)/15.)
        if not sol.success:
            raise RuntimeError(sol.message)
        init=sol.y[:,-1]
    right=outer(k,1/model.z,model.nu,80.,28,tol=.4*tol)
    other=horizon(k,model.z,model.nu,80.,28,tol=.4*tol)
    return coefficients(k,right,init),coefficients(k,right,other)

def _right(job):
    nu,z,k=job
    right=outer(k,1/z,nu)
    if k<4.25:
        left=horizon(k,z,nu)
        a,b,c=coefficients(k,right,left)
    else:
        a=b=c=None
    return right[0],right[1],a,b,c

def core_matrix(model,t,k):
    """Basis for the exactly soluble interior where h=s*csch(st+t0).
    Here Q=2 lambda² csch²(lambda*t+t0/2), lambda=s/2.
    Derivative in the second row is with respect to x, NOT t.
    """
    l=.5*model.s
    c=l/math.tanh(l*t+.5*math.asinh(model.s/model.v.H))
    ep=np.exp(1j*k*t)
    a=ep*(1j*k-c)
    b=-1j*k*a-(c*c-l*l)*ep
    return a,b

def core_step(model,k,state):
    a,b=core_matrix(model,model.t1,k)
    X,Y=state
    wr=a*b.conjugate()-a.conjugate()*b
    pos=(b.conjugate()*X-a.conjugate()*Y)/wr
    neg=(a*Y-b*X)/wr
    u,v=core_matrix(model,model.eta,k)
    return np.array([pos*u+neg*u.conjugate(),pos*v+neg*v.conjugate()])

def matrix_for_t(model,t):
    """Evaluate Q at two Gauss nodes for each step. Values are in order of increasing x."""
    if t.min()>=model.t2-1e-10:
        z=(t-model.t2)/model.values['width']
        b=np.exp(4.-1./(z*(1-z)))
        h=-model.values['amplitude']*b
        d=h*(1/z**2-1/(1-z)**2)/model.values['width']
        return h*h-d
    if t.min()>=model.t1-1e-10:
        z=model.s*(t-model.t1)
        w=1./(1-z)-1./z
        a=expit(w)
        da=a*expit(-w)*(1./z**2+1./(1-z)**2)
        y=math.asinh(model.s/model.v.H)+model.s*t
        V=model.s/np.sinh(y)
        D=-model.s*V/np.tanh(y)
        return ((1-a)*V)**2-((1-a)*D-model.s*da*V)
    r,h=model.ext(t)
    d=h*h-model.nu*(1-1/r)**(2*model.nu-1)/r**3
    z=t/model.eta
    w=1./(1-z)-1./z
    a=expit(w)
    da=a*expit(-w)*(1./z**2+1./(1-z)**2)
    y=math.asinh(model.s/model.v.H)+model.s*t
    V=model.s/np.sinh(y)
    D=-model.s*V/np.tanh(y)
    return (h+a*(V-h))**2-(d+a*(D-d)+da*(V-h)/model.eta)

def propagator(k,V,dt):
    """Product tree for exp(A*dt), A=[[0,1],[V-k²,0]]."""
    d=V[:,None]-k[None,:]**2
    v=dt*np.sqrt(abs(d))
    mask=d>0
    a=np.cos(v); b=dt*np.sinc(v/pi)
    a[mask]=np.cosh(v[mask]); b[mask]=dt*np.sinh(v[mask])/v[mask]
    c=d*b;f=a
    while len(a)>1:
        l=slice(None,None,2);r=slice(1,None,2)
        a,b,c,f=(a[r]*a[l]+b[r]*c[l],a[r]*b[l]+b[r]*f[l],
                 c[r]*a[l]+f[r]*c[l],c[r]*b[l]+f[r]*f[l])
    return a[0],b[0],c[0],f[0]

def transport(model,k,state,lo,hi,nmin,scale):
    """Fourth order commutator-free Magnus propagation from t=hi to t=lo."""
    n=2**int(math.ceil(math.log2(max(nmin,(hi-lo)*max(k)*1.7)*scale)))
    h=(hi-lo)/n
    nodes=(.5+np.array([-1.,1.])/(2*sqrt(3)))
    t=hi-(np.arange(n)[:,None]+nodes[None,:])*h
    v=matrix_for_t(model,t.reshape(-1)).reshape(n,2)
    a=.5+1/sqrt(3)
    w=(v@np.array([[a,1-a],[1-a,a]])).reshape(-1)
    chunk=2**max(2,int(math.log2(150000./len(k))))
    x,y=state
    for i in range(0,len(w),chunk):
        A,B,C,D=propagator(k,w[i:i+chunk],.5*h)
        x,y=A*x+B*y,C*x+D*y
    return np.array([x,y])

def interior(model,k,scale=1.):
    init=np.array([np.ones(len(k),complex),-1j*k])
    p=transport(model,k,init,model.t2,model.end,256,scale)
    p=transport(model,k,p,model.t1,model.t2,128,scale)
    p=core_step(model,k,p)
    return transport(model,k,p,0.,model.eta,192,scale)

def loss(r,t):
    if t<.7:return -2*math.log(t)
    return -math.log1p(-abs(r)**2)

def node_table(model,k,pool,scale=1.):
    params=list(pool.map(_right,[(model.nu,model.z,u) for u in k],chunksize=4))
    left=interior(model,k,scale)
    right=np.array([[v[0],v[1]] for v in params]).T
    rw,tw,fw=coefficients(k,right,left)
    out=[]
    for j,u in enumerate(k):
        a,b,c=params[j][2:]
        rho=loss(rw[j],tw[j])
        out.append(dict(nu=model.nu,z=model.z,k=u,
                Rw_real=rw[j].real,Rw_imag=rw[j].imag,Tw_abs=tw[j],
                Rb_real=None if a is None else a.real,Rb_imag=None if a is None else a.imag,
                Tb_abs=b,flux_w=fw[j],flux_b=c,loss_W=rho,
                loss_B=None if a is None else loss(a,b),
                abs_contrast=None if a is None else abs(rw[j]-a)))
    return out


def frobenius_block(model,lo,hi,pool,n=20):
    """Smooth common exterior data interpolated locally in log(k)."""
    from scipy.interpolate import BarycentricInterpolator
    y=np.cos(np.arange(n)*np.pi/(n-1))
    w=(-1.)**np.arange(n);w[[0,-1]]*=.5
    qvals=np.exp(.5*((1-y)*log(lo)+(1+y)*log(hi)))
    params=list(pool.map(_right,[(model.nu,model.z,u) for u in qvals],chunksize=2))
    arr=np.array([[a,b,0 if c is None else c,0 if d is None else d] for a,b,c,d,_ in params])
    f=BarycentricInterpolator(y,arr,wi=w)
    def interpolate(k):
        return f((2*np.log(k)-log(lo)-log(hi))/(log(hi)-log(lo))).T
    return interpolate

def right_data(model,intervals,pool):
    return [frobenius_block(model,l,r,pool) for l,r in intervals]

def quad_grid(a,b,step,n,logarithmic=False):
    # Gauss–Legendre on a uniform linear or log grid.
    z,w=np.polynomial.legendre.leggauss(n)
    if logarithmic: a,b=log(a),log(b)
    edges=np.linspace(a,b,ceil((b-a)/step)+1)
    dt=np.diff(edges)
    v=edges[:-1,None]+.5*dt[:,None]*(z[None,:]+1)
    wt=.5*dt[:,None]*w[None,:]
    if logarithmic: return np.exp(v).ravel(),(np.exp(v)*wt).ravel()
    return v.ravel(),wt.ravel()

def accurate_spectra(model,blocks,approx,level,preserve):
    """Integrals of log-transmission. Numerical, not interval enclosures.
    Above k=48, keep the analytic inner core and the actual exterior join.
    Dropping reflection from the remote smooth taper and bump is checked near
    the switch. The last interval [1024,2048] tests high-k truncation.
    """
    cols=[];contrib=[]
    qmin=blocks[0][0]
    # threshold T ~ -2ik, add analytic leading contribution below qmin
    low=qmin*(2-2*log(2*qmin))
    IW=np.array([low,0.])
    IB=IW.copy()
    for (a,b),f in zip(blocks,approx):
        if b<=.002:
            k,wt=quad_grid(a,b,1.6,10+level*4,True)
        elif b<=1.6:
            step=pi/model.end*(.27 if a<.09 else .7 if a<.5 else 1.)
            k,wt=quad_grid(a,b,step,14+level*8)
        elif a<5:
            k,wt=quad_grid(a,b,.72*pi/model.end,10+level*4)
        elif a<48:
            k,wt=quad_grid(a,b,2*pi/model.end,8+level*3)
        else:
            k,wt=quad_grid(a,b,16.,12+level*4)
        right=np.array(f(k))
        if a<48:
            chunks=[]
            for ix in range(0,len(k),550):
                chunks.append(interior(model,k[ix:ix+550],scale=2**level))
            left=np.column_stack(chunks)
        else:
            c,d=core_matrix(model,model.eta,k)
            start=np.array([c,d])/np.sqrt(k*k+(.5*model.s)**2)
            left=transport(model,k,start,0.,model.eta,256,2**level)
        rw,tw,fw=coefficients(k,right[:2],left)
        rb,tb=right[2],right[3].real
        lw=np.array([loss(r,t) for r,t in zip(rw,tw)])
        lb=np.array([loss(r,t) for r,t in zip(rb,tb)]) if b<=4. else np.zeros_like(lw)
        dw=np.array([sum(lw*wt),sum(lw*k*k*wt)])
        db=np.array([sum(lb*wt),sum(lb*k*k*wt)])
        IW+=dw
        IB+=db
        contrib.append(dict(nu=model.nu,level=level,a=a,b=b,nodes=len(k),
                first_w=dw[0]*2/pi,second_w=dw[1]*8/pi,
                first_b=db[0]*2/pi,second_b=db[1]*8/pi,max_flux_W=max(fw)))
        if preserve:
            for j,q in enumerate(k):
                if q>2.5 and j%max(1,int(len(k)/40)):continue
                cols.append(dict(nu=model.nu,z=model.z,k=q,
                        reflected_W=abs(rw[j])**2,transmitted_W=tw[j]**2,
                        reflected_B=abs(rb[j])**2 if b<=4 else None,
                        transmitted_B=tb[j]**2 if b<=4 else None,
                        dR_abs=abs(rw[j]-rb[j]) if b<=4 else None,
                        flux_W=fw[j]))
    nu=model.nu
    expected=np.array([1/(nu+1),nu**2*math.factorial(3*nu-2)*24/math.factorial(3*nu+3)])
    IW*=np.array([2/pi,8/pi]);IB*=np.array([2/pi,8/pi])
    summary=dict(nu=model.nu,level=level,nodes=sum(t['nodes'] for t in contrib),
                 first_target=expected[0],second_target=expected[1],
                 first_W=IW[0],second_W=IW[1],first_B=IB[0],second_B=IB[1],
                 max_error_W=max(abs(IW-expected)),max_error_B=max(abs(IB-expected)),
                 max_flux_W=max(t['max_flux_W'] for t in contrib),
                 correction_first=low*2/pi)
    return summary,cols,contrib

def verify(model,pool,blocks,approx):
    ks=np.array([.0001,.003,.011,.028,.049,.09,.11,.16,.2,.25,.35,.5,1.,1.35,2.,3.])
    rows=node_table(model,ks,pool,2)
    if model.nu==1: tests=[.0001,.028,.09,.2,.35,.5,1.,2.,3.]
    else: tests=[.0001,.011,.049,.09,.16,.2,.5,1.35,2.]
    for r in rows:
        k=r['k']
        f=next(f for (a,b),f in zip(blocks,approx) if a<=k<=b)
        rw=complex(r['Rw_real'],r['Rw_imag'])
        rb=complex(r['Rb_real'],r['Rb_imag'])
        y=f(np.array([k]))
        x=interior(model,np.array([k]),scale=2.)
        wr,wt,wf=coefficients(k,y[:2],x)
        r.update(interp_err_Rw=abs(wr[0]-rw),interp_err_Rb=abs(y[2,0]-rb),
                 direct_err_Rw=None,direct_err_Rb=None,direct_err_Tw=None)
        if any(abs(k-u)<1.e-12 for u in tests):
            a,b=direct(model,k,8.e-13)
            r.update(direct_err_Rw=abs(a[0]-rw),direct_err_Rb=abs(b[0]-rb),
                     direct_err_Tw=abs(a[1]-r['Tw_abs']))
    high=np.array([40.,47.,48.,49.,56.,63.,79.,100.])
    x=interior(model,high,scale=2)
    j,l=core_matrix(model,model.eta,high)
    y=transport(model,high,np.array([j,l])/np.sqrt(high**2+(.5*model.s)**2),0.,model.eta,256,2)
    right=np.array([outer(k,1/model.z,model.nu) for k in high]).T
    rx=coefficients(high,right,x)[0]
    ry=coefficients(high,right,y)[0]
    withhigh=[dict(nu=model.nu,k=k,full_R_abs=abs(a),short_R_abs=abs(b),
                   dropped_R=abs(a-b)) for k,a,b in zip(high,rx,ry)]
    return rows,withhigh

def generate():
    import time
    start=time.time()
    edges=[1.e-7*2.**n for n in range(14)]+[.0016,.0032,.0064,.0128,.0256,.0512,.1,.2,.4,.8,
           1.6,2.5,4.,6.,9.,14.,22.,32.,48.,64.,96.,128.,192.,256.,384.,512.,768.,1024.,1536.,2048.]
    blocks=list(zip(edges,edges[1:]))
    plots=[];sums=[];bands=[];checks=[];hi=[]
    with ProcessPoolExecutor(max_workers=min(4,os.cpu_count() or 1)) as pool:
        for m in examples():
            approx=right_data(m,blocks,pool)
            print("exterior",m.nu,time.time()-start,flush=True)
            for level in [0,1]:
                summary,cols,contrib=accurate_spectra(m,blocks,approx,level,level==1)
                sums.append(summary);plots.extend(cols);bands.extend(contrib)
                print(summary,time.time()-start,flush=True)
            rows,wh=verify(m,pool,blocks,approx)
            checks.extend(rows);hi.extend(wh)
            print("pointwise comparison",m.nu,max(r["direct_err_Rw"] or 0 for r in rows),
                  max(r["interp_err_Rw"] for r in rows),max(r["dropped_R"] for r in wh),flush=True)
    save("scalar_spectrum",plots)
    save("scalar_moments",sums)
    save("scalar_quadrature",bands)
    save("scalar_cross_checks",checks)
    save("scalar_tail_checks",hi)
    print("elapsed",time.time()-start)

if __name__=="__main__":
    generate()
