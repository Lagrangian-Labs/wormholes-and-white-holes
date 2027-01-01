"""Compute two smooth bridges from Proposition 16. Run with Python 3.
To export a CSV of the underlying radii and jump regions pass --csv.
With --export FONTDIR also save data/jump-profiles.csv and figures/jump-profiles.svg.
The plotted t is centered on the even reflection plane in both examples.
"""
import sys
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
from math import exp,cosh,sinh,log
# Use the same centered conformal coordinate for both profiles.
m=(1+.65**2)/2
k=1-m
def ref(t):return m+k*cosh(t)
def B(t):return k*sinh(t)/ref(t)
def step(t):return 0. if t<=0 else 1. if t>=1 else expit(1/(1-t)-1/t)
def segment(d):
    def rhs(x,v):return [B(x*step(2-x/d))]
    s=solve_ivp(rhs,(d,2*d),[log(ref(d))],rtol=1e-12,atol=1e-14,method='DOP853',dense_output=True,max_step=d/30)
    assert s.success
    return lambda t:ref(t) if t<=d else exp(s.sol(min(t,2*d))[0])
D=1.6
bulge=segment(.70)
def initial(t):
    u=D-abs(t)
    return bulge(u) if u>=0 else ref(-u)
delta=.38
s0=segment(delta)
L=.55
C=s0(2*delta)
def release(l):
    def rhs(t,v):return [step(t/l),B(v[0])]
    s=solve_ivp(rhs,(0,l),[0.,log(C)],rtol=1e-12,atol=1e-14,method='DOP853',dense_output=True,max_step=l/50)
    assert s.success
    y,lf=s.y[:,-1]
    return (2*delta+L+l-y-lf+log(ref(y)),s.sol,y,exp(lf)/ref(y))
ell=brentq(lambda l:release(l)[0]-D, .01,6.)
gap,after,yend,scale=release(ell)
assert abs(gap-D)<1e-10
def later(t):
    t=abs(t)
    u=t-2*delta-L
    if u<=0:return s0(t)
    if u<=ell:return exp(after(u)[1])
    return scale*ref(u-ell+yend)


def samples():
    for t in np.linspace(-2.6,2.6,501):
        yield t,initial(t),later(t),int(abs(t)<D),int(2*delta<abs(t)<2*delta+L)


def write_csv(stream, rows):
    print("t,initial_radius,positive_time_radius,initial_plateau,positive_time_plateau",file=stream)
    for t,a,b,i,j in rows:
        print(f"{t:.8g},{a:.12g},{b:.12g},{i},{j}",file=stream)


def export(fontdir, rows):
    from pathlib import Path
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties

    for d in ("data","figures"):
        Path(d).mkdir(exist_ok=True)
    with open("data/jump-profiles.csv","w",encoding="utf-8") as f:
        write_csv(f, rows)

    def font(size,weight="Regular"):
        return FontProperties(fname=Path(fontdir)/f"SourceSerif4-{weight}.otf",size=size)

    ink="#303929"
    plt.rcParams.update({"svg.hashsalt":"Proposition16","svg.fonttype":"path",
                         "text.color":ink,"axes.labelcolor":ink})
    fig,axes=plt.subplots(1,2,figsize=(10,3.25))
    fig.subplots_adjust(left=.085,bottom=.22,right=.985,top=.84,wspace=.19)
    pos=2*delta
    specs=[
        (1,-D,[(-D,D)],f"Initial jump   ·   Energy {2*D:.2f}"),
        (2,0,[(-pos-L,-pos),(pos,pos+L)],f"Positive-time jumps   ·   Energy {2*L:.2f}")
    ]
    for ax,(column,separator,regions,title) in zip(axes,specs):
        ax.set(xlim=(-2.6,2.6),ylim=(.98,1.23),xticks=[-2,-1,0,1,2],yticks=[1,1.1,1.2])
        for a,b in regions:
            ax.axvspan(a,b,color="#ECAE76",alpha=.42,lw=0)
        ax.grid(axis="y",color="#A5A79B",lw=.5,alpha=.65)
        ax.plot([row[0] for row in rows],[row[column] for row in rows],color=ink,lw=2)
        ax.plot(separator,1,"o",ms=7,color="#8C3D16",mec="white",mew=1,zorder=4)
        ax.set_title(title,fontproperties=font(14,"Bold"),pad=10)
        ax.set_xlabel("Conformal coordinate t",fontproperties=font(11))
        ax.spines[["top","right"]].set_visible(False)
        for s in ("left","bottom"):
            ax.spines[s].set_color("#A5A79B")
        ax.tick_params(colors=ink,length=3)
        for tick in ax.get_xticklabels()+ax.get_yticklabels():
            tick.set_fontproperties(font(10))
    axes[0].set_ylabel("Area radius f / r",fontproperties=font(11))
    fig.savefig("figures/jump-profiles.svg",metadata={"Date":None,
                "Title":"Two bridges with the same critical deficit in Proposition 16"})
    plt.close(fig)
    svg = Path("figures/jump-profiles.svg")
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("".join(line.rstrip()+"\n" for line in lines), encoding="utf-8")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",action="store_true")
    parser.add_argument("--export",metavar="FONTDIR")
    args=parser.parse_args()
    assert 0<2*log(C)<.1 and abs(2*L-1.1)<1e-12 and 2*D==3.2
    assert abs(initial(-D)-1)<1e-12 and abs(later(0)-1)<1e-12
    if args.csv or args.export:
        rows=list(samples())
        assert min(min(r[1:3]) for r in rows)>=1
    if args.export:
        export(args.export,rows)
    if args.csv:
        write_csv(sys.stdout,rows)
    else:
        print("Common r=1, Q=0.65, Gamma_3=3.2")
        print(f"Initial jump energy = {2*D:.3f}")
        print(f"Positive-time jump energy = {2*L:.3f}")
        print(f"Release length = {ell:.10f}, jump label = {2*log(C):.10f}")
