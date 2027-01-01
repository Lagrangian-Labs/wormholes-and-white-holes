"""Checks for the bridge comparison, exact logarithmic deficit and flow jumps.
Use the versions in ../requirements.txt, with assertions enabled.
Quadrature and ODE integration are diagnostics without interval enclosures.
"""
import math
import mpmath as mp
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.special import expit

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def algebra():
    x,r,n,Q,c,d,z,k = sp.symbols("x r n Q c d z k",positive=True)
    beta2=Q**2/(n*r**2)
    target=n*(1-x)*(1-beta2*x)
    assert sp.factor(-x*target.diff(x)+target-n+(Q*x/r)**2)==0
    # Proper-distance radial equation. The additional trace-free shape term
    # is minus one fourth the squared norm of the derivative of the unit metric.
    R=sp.symbols("R",positive=True)
    rl2=(1-r/R)*(1-Q**2/(r*R))
    rll=rl2.diff(R)/2
    assert sp.simplify(2/R**2-4*rll/R-2*rl2/R**2-2*Q**2/R**4)==0
    # c=|A|, z=|B|, d=|A-B|.
    h=c**3+2*z**3-3*z*(c*c+z*z-d*d)/2
    assert sp.expand(h-(c-z)**2*(c+z/2)-3*z*d*d/2)==0
    assert sp.expand((k-1)**2*(k+2)+k*(1-k*k)-2*(1-k))==0
    # Reference formulas with y=exp(-t), r=1, Q=b.
    y,b=sp.symbols("y b",positive=True)
    f=(1-b*b)*(1+y*y)/(4*y)+(1+b*b)/2
    B=-y*sp.diff(f,y)/f
    assert sp.factor(B**2-(1-1/f)*(1-b*b/f))==0
    assert sp.factor(1+2*y*sp.diff(B,y)-B*B-b*b/f**2)==0
    # Exact formula for the growth inequality with a downward atom of size eta.
    # e^{t/2}(Z*-Z) is a positive step at the atom, constant to its right.
    eta,x0=sp.symbols("eta x0",positive=True)
    Z=target-eta*x/x0
    assert sp.factor(-x*Z.diff(x)+Z-n+(Q*x/r)**2)==0
    assert sp.factor((Z-target).subs(x,x0)+eta)==0
    print("Exact: curvature, integrating factor, defect, reference metric, jump sign.")


def resistance():
    mp.mp.dps=44
    count=0
    largest=mp.mpf(0)
    # x=exp(-t/2) in the flow integral. Instead of a singular power integral
    # evaluate it as a beta integral times Gauss' hypergeometric function.
    for n0 in (1,3,9):
        n=mp.mpf(n0)
        r=mp.sqrt(n)*mp.mpf("2.7")
        for b in map(mp.mpf,("0","0.4","0.98","0.99999")):
            R=r/mp.sqrt(n)
            Q=r*mp.sqrt(n)*b
            xi=R*(1-b*b)/4
            for p in map(mp.mpf,("1.2","1.7","2","2.5","2.98")):
                a=(3-p)/(p-1)
                B=mp.beta(a,mp.mpf(".5"))*mp.hyp2f1(.5,a,a+.5,b*b)
                D=2*r**(-a)*B/mp.sqrt(n)
                rn=2*mp.quad(lambda t:(2*xi*mp.cosh(t)+R*(1+b*b)/2)**(-a),
                             [0,1,6,16,64,mp.inf])
                err=abs(rn/(n**(1/(p-1))*D)-1)
                if p==2:
                    val=4/(r*mp.sqrt(n)) if not b else 4*mp.atanh(b)/Q
                    assert abs(D/val-1)<mp.mpf("1e-35")
                assert err<mp.mpf("1e-30")
                count+=1
                largest=max(largest,err)
    print("Reference resistance pairs",count,"largest relative discrepancy",mp.nstr(largest,4))


def ramp(u):
    # Smooth increase from zero to one, flat at both endpoints.
    if u<=0:return 0.
    if u>=1:return 1.
    return expit(1/(1-u)-1/u)


def experiment(b,L,tol):
    # Radius one, charge b, plateau of conformal width L on each side.
    # Solve the radial metric and both defect integrals in t, the coordinate
    # in which U=t. Start at t=1, where the geometry is still exactly RN.
    A=(1-b*b)/2
    m=(1+b*b)/2
    ref=lambda u: A*math.cosh(u)+m
    speed=lambda u: A*math.sinh(u)/ref(u)
    # y follows t up to 1, decreases to 0 by 2, holds for L, and rises.
    # Work in the shifted variable after the plateau. On the plateau the
    # solution is constant in f, and h(0,grad U) adds exactly 2L per side.
    start=[0,math.log(ref(1.)),0.,0.]
    def equations(t,U,mode,check=False):
        y,lf,vol,cuts=U
        if mode==0:
            y=t*ramp(2-t)
            yp=0.
        else:yp=ramp(t) if mode==1 else 1.
        b0=speed(y)
        inv=math.exp(-lf)
        k=b0/math.sqrt((1-inv)*(1-b*b*inv))
        if check: assert -1e-10<=k<=1+1e-8,(mode,t,y,lf,k,tol)
        return [yp,b0,(k-1)**2*(k+2),k*(1-k*k)]
    for mode,(a,end) in enumerate(((1,2),(0,1),(1,50))):
        sol=solve_ivp(equations,(a,end),start,args=(mode,),method="DOP853",rtol=tol,
                      atol=tol/10,max_step=.025 if mode<2 else .25)
        assert sol.success
        # Check accepted states. Internal trial stages include Euler predictors.
        for t,state in zip(sol.t,sol.y.T):equations(t,state,mode,check=True)
        start=sol.y[:,-1]
        if mode==0:
            jump=2*start[1]
            assert jump>0
            start[2]+=2*L
        if mode==1:
            # Tail f=constant*ref(y), y=t-(2+L)-1/2. This is independent of
            # computing k and the two defect integrals.
            assert abs(start[0]-.5)<1e-9
            logratio=2+L+1-start[0]-(start[1]-math.log(ref(start[0])))
    I,J=2*start[2],2*start[3]
    assert J>0 and I>=4*L and L<logratio
    assert abs(4*logratio-I-J)<2e-8
    return np.array([jump,I,J,logratio])


def plateaus():
    print("b    L      label      volume       cut      log(xi*/xi)  fraction    residual")
    for b in (0.,.65,.97):
        prev=0
        base=None
        for L in (.25,2.,20.,200.):
            out=experiment(b,L,2e-12)
            assert np.max(abs(out-experiment(b,L,1e-10)))<1e-7
            t,I,J,logratio=out
            frac=L/logratio
            if base is not None:assert abs(base-(logratio-L))<1e-10
            base=logratio-L
            assert prev<frac<1
            prev=frac
            print(f"{b:.2f} {L:6.2f} {t:9.6f} {I:11.6f} {J:10.6f} {logratio:11.6f} {frac:10.6f} {abs(4*logratio-I-J):9.2g}")
        assert prev>.98
    print("All diagnostics passed. Fractions compare plateau energy with its upper bound.")


def tuned():
    # Fix r=1 and log(xi*/xi)=1 for each of three prescribed charges.
    # The ramp is symmetric, so y at the end of the second transition is delta/2.
    print("Fixed data: b delta L achieved_log_ratio jump_label plateau_energy")
    for b in (0.,.65,.97):
        A=(1-b*b)/2
        m=(1+b*b)/2
        ref=lambda u:A*math.cosh(u)+m
        speed=lambda u:A*math.sinh(u)/ref(u)
        previous=0.
        for delta in (.3,.06,.01,.001):
            def evolution(v,state):
                ypost,lfpre,lfpost,correction=state
                # Both transition intervals parametrized by v in (0,1).
                S=ramp(v)
                deriv=(S*(1-S)*(v**(-2)+(1-v)**(-2))) if 0<v<1 else 0
                ypre=delta*(1+v)*(1-S)
                spre=1-S-(1+v)*deriv
                bp,bt=speed(ypre),speed(ypost)
                return [delta*S,delta*bp,delta*bt,delta*((1-bp)*(1-spre)+(1-bt)*(1-S))]
            start=[0.,math.log(ref(delta)),0.,0.]
            sol=solve_ivp(evolution,(0,1),start,method='DOP853',rtol=1e-12,atol=1e-14,max_step=.01)
            assert sol.success
            y,lfpre,lfpost,eps=sol.y[:,-1]
            assert 0<eps<=3*delta and abs(y-delta/2)<1e-12
            L=1-eps
            # Independent check from the leading coefficient of the exact tail.
            logA=lfpre+lfpost-math.log(ref(y))
            achieved=L+3*delta-y-logA
            assert abs(achieved-1)<1e-11
            assert lfpre>0 and previous<L<1
            print(f"{b:.2f} {delta:.3f} {L:.9f} {achieved:.11f} {2*lfpre:.6g} {2*L:.9f}")
            previous=L
        assert previous>.997
    print("All fixed-data diagnostics passed.")



if __name__=="__main__":
    algebra()
    resistance()
    plateaus()
    tuned()
