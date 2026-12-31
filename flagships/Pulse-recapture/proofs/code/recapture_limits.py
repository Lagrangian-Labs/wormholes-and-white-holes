"""Audit the sign regions, duration threshold, and finite-mass correction.

Run with --save for the vector figure and threshold CSV. Symbolic equalities
and rational checks are exact. Root values in the CSV are illustrative.
"""
import argparse
import csv
from datetime import datetime, timezone
from fractions import Fraction
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sympy as sp
from mpmath import mp

ROOT = Path(__file__).resolve().parents[1]


def algebra():
    x, y, d, u, ep = sp.symbols("x y d u ep")
    slope = (-6*x**2+8*x-1)/((1+x)**2*(2*x-1))
    def dot(f):
        return sp.factor(x*sp.diff(f, x)/(1+x))

    def difference(f, den):
        return sp.cancel((f-f.subs(x, y))/(x-y)*den*den.subs(x, y))

    quartic = 144*x**4-24*x**3+74*x**2-254*x+29
    P = difference(slope, (1+x)**2*(2*x-1))
    Q = difference(dot(slope), (1+x)**4*(2*x-1)**2)
    res = sp.resultant(P, Q, y)
    assert sp.expand(res - 28800*(x+1)**12*(2*x-1)**4*quartic) == 0
    assert sp.count_roots(quartic, -sp.oo, sp.oo) == 2
    for a, b in [(11819,11820),(106753,106754)]:
        assert sp.count_roots(quartic, sp.Rational(a,10**5), sp.Rational(b,10**5)) == 1
    H = (1+u)*(x*x+ep)/(x-ep)+x-3*(x-ep)/(1+x)
    k = H.subs({ep:0,u:0})/(1+x)**4
    assert sp.cancel(dot(k)/k-slope) == 0
    U = (x*x+5*x+1)/(x*x*(2*x-1))
    V = (1+x)**2/(2*x-1)
    assert sp.cancel(sp.diff(H,ep).subs({ep:0,u:0})/((1+x)**4*k)-U) == 0
    assert sp.cancel((1+x)*sp.diff(H,u).subs(ep,0)/((1+x)**4*k)-V) == 0
    A = H.subs(u,0)
    assert sp.cancel(A-2*x-ep+3-ep*(1+ep)/(x-ep)-3*(1+ep)/(1+x)) == 0
    assert sp.cancel(A*(x-ep)*(1+x) -
                     (2*x**3-(1+ep)*x**2+6*ep*x+ep-3*ep**2)) == 0
    assert sp.factor(A.subs({ep:sp.Rational(1,100), x:sp.Rational(9,50)})) == -sp.Rational(14,5015)
    assert sp.factor(A.subs({ep:sp.Rational(1,100), x:sp.Rational(99,250)})) == -sp.Rational(11342,8419625)
    r = Fraction(98,125)
    assert (sum(r**i/math.factorial(i) for i in range(8))
            + r**8/math.factorial(8)/(1-r/9) < Fraction(11,5))
    # Check the identity H_0(Y-r+log r) dr = d[(1-x)/(1+ux)]
    # after the substitution u=r+d, x=d/u, and x'=-x(1-x).
    f = (1-x)/(1+u*x)
    assert sp.cancel(sp.diff(f,u)-x*(1-x)*sp.diff(f,x)-u*x*(1-x)/(1+u*x)**2) == 0
    print("Exact identities, resultant and rational T=1 class test passed.")
    return [sp.lambdify(x, f, "mpmath") for f in
            [quartic,slope,dot(slope),dot(dot(slope)),dot(U),dot(V)]]


def local(fr):
    mp.dps = 72
    quartic, slope, dotL, ddL, dotU, dotV = fr
    p = mp.findroot(quartic, mp.mpf('.1182'))
    q = mp.findroot(quartic, mp.mpf('1.0675'))
    Tc = q-p+mp.log(q/p)
    c = -dotL(q)
    assert abs(slope(p)-slope(q))+abs(dotL(p)-dotL(q)) < mp.mpf('1e-64')
    assert ddL(p) < 0 < ddL(q) and c>0 and slope(q)>0
    J = 1/p-1/q
    I = J+mp.log(q/p)
    dM = dotU(p)-dotU(q)-c*I-slope(q)*J
    assert dM>160 and dotU(q)>-10
    assert dotV(p)<0 and (1+p)/(p*(1-2*p))<16
    print("p, q, T*, slope in epsilon:",
          *[mp.nstr(t, 24) for t in (p, q, Tc, -dM/c)])
    # Independent differentiation along the exact implicit stationary branch.
    def post(ep):
        def psi(d): return d+(1+ep)*mp.log(d-ep)
        def A(d): return (d*d+ep)/(d-ep)+d-3*(d-ep)/(1+d)
        def B(d): return (mp.diff(A,d)/A(d)-4/(1+d))*(d-ep)/(1+d)
        def C(d): return mp.diff(B,d)*(d-ep)/(1+d)
        a,b = mp.findroot(lambda a,b:(B(a)-B(b),C(a)-C(b)),(p,q))
        return psi(b)-psi(a)
    t = mp.mpf('1e-21')
    assert abs((post(t)-post(-t))/(2*t)+dM/c) < mp.mpf('1e-30')
    return float(Tc)


def boundaries():
    import numpy as np
    from scipy.optimize import brentq
    from scipy.special import lambertw

    def vacuum(a,T): return lambertw(a*np.exp(a+T)).real

    def last(a,b):
        f = (1-2*a)*(1+b)
        return b*f/((1+a)**2+f)

    def upper(d):
        m = 1+6*d-d*d
        b = d*d*(1-2*d)
        return 2*b/(m+np.sqrt(m*m-12*b))

    def limits(T):
        def station(a):
            b = vacuum(a,T)
            bp = b*(1+a)/(a*(1+b))
            h = ((1+a)**2)/((1-2*a)*b*(1+b))
            return -bp/b**2+h*(2/(1+a)+2/(1-2*a)-bp*(1/b+1/(1+b)))
        a = brentq(station,1.e-8,.5-1.e-8,xtol=5.e-16)
        ub = vacuum(.5,-T)
        y = brentq(lambda a: upper(a)-upper(vacuum(a,T)),1.e-10*ub,ub,
                   xtol=1.e-26, rtol=1.e-15)
        b = vacuum(y,T)
        assert 0<y<b<.5 and abs(upper(b)-upper(y))<3.e-15
        return T,a,last(a,vacuum(a,T)),y,b,upper(y)
    t = np.linspace(.025,6,240)
    rows = np.array([limits(tt) for tt in t])
    assert np.all(np.diff(rows[:,2])>0) and np.all(np.diff(rows[:,-1])<0)
    assert abs(rows[39,2]-.17005601901)<1.e-9
    assert abs(rows[39,5]-.01029079758504)<1.e-12
    print("At T=1:",rows[39])
    return rows,vacuum,last,upper



def plot(save, rows, vacuum, last, upper):
    import numpy as np
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    ink,muted,teal,rust="#102D41","#425D6A","#006B64","#9C3918"
    pos,neg,mix,dead="#D7F1ED","#F9DED0","#F6F5ED","#D2DCE4"
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8.1,
        "text.color":ink,"axes.labelcolor":ink,"axes.labelsize":8.8,
        "xtick.color":muted,"ytick.color":muted,"xtick.labelsize":7.8,
        "ytick.labelsize":7.8,"mathtext.fontset":"dejavusans",
        "pdf.fonttype":42,"path.simplify":False,"pdf.compression":9})
    fig=plt.figure(figsize=(7.1,2.35))
    fig.text(.092,.927,r"Energy order at $T=1$",weight="bold",size=10)
    fig.text(.595,.927,"Thresholds across windows",weight="bold",size=10)
    L,R=[fig.add_axes([x,.218,.628*.60,.628]) for x in (.092,.595)]
    for ax in [L,R]:
        ax.set_yscale('log')
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(length=0,pad=4)
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_facecolor(mix)
    a=np.linspace(.000001,.61,2400)
    b=vacuum(a,1)
    lo=np.where(a<.5,last(a,b),0)
    hi=np.where(b<.5,np.minimum(upper(a),upper(b)),0)
    L.fill_between(a,np.maximum(lo,1.e-6),b,color=pos,linewidth=0)
    L.fill_between(a,b,2,color=dead,linewidth=0)
    L.fill_between(a,1.e-6,np.maximum(hi,1.e-6),color=neg,linewidth=0)
    L.plot(a,b,color=muted,lw=1.)
    L.plot(a,lo,color=teal,lw=1.15)
    L.plot(a,hi,color=rust,lw=1.15)
    L.axhline(.01,color=ink,dashes=(3,2),lw=.62)
    L.scatter([.18],[.01],s=13,ec="white",lw=.45,c=ink,zorder=9)
    L.set(xlim=(0,.6),ylim=(1.e-3,.8),xlabel=r"Excess radius  $a=z-1$",
          xticks=[0,.15,.3,.45,.6],xticklabels=["0",".15",".30",".45",".60"])
    L.set_yticks([1.e-3,1.e-2,.1,.5],["0.001","0.01","0.1","0.5"])
    L.text(.073,.505,"Trapped",ha="center",va="center",size=7.1)
    L.text(.405,.292,"Positive",ha="center",color=teal,weight="bold")
    L.text(.28,.034,"Either sign",ha="center",weight="bold")
    L.text(.144,.002,"Negative",ha="center",color=rust,weight="bold")
    L.set_ylabel(r"Added mass ratio  $\varepsilon$",labelpad=2)
    t,_,E,_,_,e=rows.T
    R.fill_between(t,E,10,color=pos,linewidth=0)
    R.fill_between(t,1.e-7,e,color=neg,linewidth=0)
    R.plot(t,E,color=teal,lw=1.2)
    R.plot(t,e,color=rust,lw=1.2)
    R.set(xlim=(.025,6),ylim=(1.e-6,6),xticks=range(1,7),
          xlabel=r"Duration  $T$ in units of $4M$")
    R.set_yticks([1.e-6,1.e-4,1.e-2,1],["$10^{-6}$","$10^{-4}$","$10^{-2}$","1"])
    R.text(.2,1.13,"No reversal",color=teal,weight="bold")
    R.text(3.79,.0102,"Some pair reverses",ha="center",weight="bold")
    R.text(1.74,.000012,"All pairs reverse",ha="center",color=rust,weight="bold")
    R.text(4.93,.255,r"$E_*$",color=teal,size=9.0)
    R.text(4.83,.00013,r"$E_{\rm all}$",color=rust,size=9.0)
    if save:
        figdir=ROOT/"figures"
        figdir.mkdir(exist_ok=True)
        stamp=datetime(2026,12,28,tzinfo=timezone.utc)
        fig.savefig(figdir/"recapture_limits.pdf",metadata={
            "CreationDate":stamp,"ModDate":stamp,"Creator":"recapture_limits.py",
            "Title":"Energy order and duration thresholds for escape"})
        data=ROOT/"data"
        data.mkdir(exist_ok=True)
        with open(data/"recapture_limits.csv","w",encoding="ascii",newline="") as fh:
            wr=csv.writer(fh,lineterminator="\n")
            wr.writerow(["T","a_last","E_last","a_all","b_all","E_all"])
            for row in rows:
                wr.writerow([format(x, ".12g") for x in row])
        print("Wrote data/recapture_limits.csv and figures/recapture_limits.pdf.")
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save",action="store_true")
    args=ap.parse_args()
    local(algebra())
    with TemporaryDirectory(prefix="recapture-limits-") as cache:
        os.environ.setdefault("MPLCONFIGDIR",cache)
        os.environ.setdefault("XDG_CACHE_HOME",cache)
        plot(args.save,*boundaries())

