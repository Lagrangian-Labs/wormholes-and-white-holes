"""Numerical test of the sharp quadratic coefficient at both Vaidya extrema.
Corrections solve three moment equations. Escape thresholds are integrated
directly, separately from computing the limiting comparison kernel.
"""
import numpy as np
from math import exp
from scipy.integrate import solve_ivp
from scipy.optimize import root,brentq
if not __debug__:raise RuntimeError("Assertions required.")
T,w,ep=6.,2.,.1
def blocks(sw,left,spans=None):
    cuts=[0.]
    if spans is None:cuts.extend(sw)
    else:
        for x,l in zip(sw,spans):cuts.extend([x-l,x,x+l])
    cuts.append(T)
    assert np.all(np.diff(cuts)>0)
    return [(a,b,(left+i)%2/w) for i,(a,b) in enumerate(zip(cuts,cuts[1:]))]
def moments(p):
    return sum((np.array([b-a,(b*b-a*a)/2,exp(-a)-exp(-b)])*u for a,b,u in p))
def val(p,s):
    return next(r for a,b,r in p if a<=s<=b)
def l1(p,q):
    cut=sorted(set(a for a,b,u in p+q)|{T})
    return sum((b-a)*abs(val(p,(a+b)/2)-val(q,(a+b)/2)) for a,b in zip(cut,cut[1:]))
def shoot(p,calc=False):
    # K(T) set equal to 1 temporarily, then normalized by K(0).
    z=[1+ep,1.,0.] if calc else [1+ep]
    c=1.
    data=[]
    for a,b,r in reversed(p):
        def ode(s,z):
            h=z[0]
            rate=1-(1+ep*(c+r*(s-b)))/h
            return [rate,-z[1]/h,-z[1]] if calc else [rate]
        sol=solve_ivp(ode,[b,a],z,method='DOP853',rtol=3e-14,atol=3e-15)
        assert sol.success
        z=sol.y[:,-1]; c-=r*(b-a)
        if calc and a>0:data.append((a,z[1],z[2]))
    if not calc:return z[0]
    # A common additive constant in g cancels on interpolation.
    xs,K,g=np.array(data[::-1]).T
    V=np.column_stack([np.ones(3),xs,np.exp(-xs)])
    _,lin,co=np.linalg.solve(V,g/z[1])
    slopes=abs(-K/z[1]-lin+co*np.exp(-xs))
    return z[0],slopes
def check(xs,left):
    ref=blocks(xs,left)
    h0,slopes=shoot(ref,True)
    C=ep*w/(4*h0*sum(1/slopes))
    start=shoot(ref)
    assert abs(start-h0)<2e-13
    print('Left end occupied',bool(left),'slopes',slopes,'limit',C)
    ratios=[]
    for r in (.04,.02,.01,.005,.0025):
        spans=r*w/(2*slopes*sum(1/slopes))
        def law(v):return blocks(v,left,spans)
        def mismatch(v):return moments(law(v))-moments(ref)
        adj=root(mismatch,xs,tol=1.e-12).x
        assert max(abs(mismatch(adj)))<1.e-13
        trial=law(adj)
        d=l1(trial,ref)
        gap=(shoot(trial)-start)*(1 if left else -1)
        assert gap>0
        ratios.append(gap/(d*d*C))
        print('r %.6f   d %.10f   gap %.9g   gap/(d^2 C) %.8f'%(r,d,gap,ratios[-1]))
    assert abs(ratios[-1]-1)<.01 and abs(ratios[-1]-1)<abs(ratios[0]-1)
if __name__=='__main__':
    xs=np.array([.5,19/6,14/3])
    target=moments(blocks(xs,1))
    def reflected(a):
        v=4/(2-a)
        return np.array([T-w-v,T-a-v,T-a])
    a=brentq(lambda z:moments(blocks(reflected(z),0))[2]-target[2],.8,.9,xtol=1e-15)
    assert max(abs(moments(blocks(reflected(a),0))-target))<1.e-13
    check(xs,1)
    check(reflected(a),0)
