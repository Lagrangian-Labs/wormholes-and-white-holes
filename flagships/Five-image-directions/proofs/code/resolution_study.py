"""Numerical distant-observer sky positions, brightness ratios and chart.

The exact bounds use resolution_bounds.py and resolution_rays.py.
This script is independent of their integrators and sign tests.
"""
from itertools import combinations
from math import pi, sqrt, asin
import csv
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre
from scipy.optimize import brentq

from resolution_rays import DATA,params

BASE=Path(__file__).resolve().parents[1]


class Geometry:
    def __init__(self,a,c,x,n=96):
        self.a,self.c,self.x=a,c,x
        self.xi=(2-a)/3
        self.fc=self.F(c)
        self.sigma=x*sqrt(self.F(c*x)/self.fc)
        y,w=roots_legendre(n)
        self.nodes=(y+1)/2
        self.weights=w/2

    def F(self,z):
        return 1-2*self.xi*z+.5*(1-self.a)*z*z

    def direct(self,rho):
        limit=asin(self.x)
        y=np.sin(limit*self.nodes)
        den=self.fc-rho**2*y*y*self.F(self.c*y)
        return (limit*np.sum(self.weights*rho/np.sqrt(den)),
                limit*np.sum(self.weights*self.fc/den**1.5))

    def returning(self,k):
        z=self.c*k
        def kernel(th):
            y=np.sin(th)
            p=(1+y+y*y)/(1+y)
            h=1-2*self.xi*z*p+.5*(1-self.a)*z*z*(1+y*y)
            g=1-k*k*y*y
            f=1/np.sqrt(h*g)
            slope=k*y*y/g+self.c*(2*self.xi*p-(1-self.a)*z*(1+y*y))/(2*h)
            return f,f*slope
        angle,slope=0,0
        for x in (0.,self.x):
            start=asin(x/k)
            width=pi/2-start
            v,d=kernel(start+width*self.nodes)
            angle+=width*np.sum(self.weights*v)
            slope+=width*np.sum(self.weights*d)
            if x>0:
                slope+=kernel(start)[0]*x/(k*sqrt(k*k-x*x))
        return angle,slope

    def solve(self,order,phase):
        theta=2*pi*(order+phase)
        if order==0:
            fn=self.direct
            par=brentq(lambda r:fn(r)[0]-theta,0,1,xtol=1e-15)
            rho,slope=par,1.
        else:
            fn=self.returning
            par=brentq(lambda k:fn(k)[0]-theta,self.x+1.e-12,1-1.e-9,xtol=1e-15)
            z=self.c*par
            rho=sqrt(self.fc/self.F(z))/par
            slope=-rho*(1-z)*(1-(1-self.a)*z)/(par*self.F(z))
        val,der=fn(par)
        eps=1.e-7
        finite=(fn(par+eps)[0]-fn(par-eps)[0])/(2*eps)
        assert abs(finite/der-1)<1.e-5, (der,finite)
        assert abs(val-theta)<1.e-9
        sensitivity=abs(slope/der)
        flux=rho*sensitivity/sqrt(1-(self.sigma*rho)**2)
        return rho,sensitivity,flux


def statistic(x):
    points=sorted(x)
    values=[]
    for a,b,c,d in combinations(points,4):
        q=(b-a)*(d-c)/((c-a)*(d-b))
        values.extend([q,1-q])
    return min(values),min(np.diff(points))


def table():
    rows=[]
    with (BASE/'data/resolution.csv').open('w',newline='') as handle:
        out=csv.writer(handle)
        out.writerow(['case','alpha','c','x','phase','sense','order','selected',
                      'signed_impact_over_critical','abs_impact_slope_per_rad',
                      'ideal_bolometric_flux_over_brightest_selected'])
        for row in DATA:
            name=row[0]
            a,c,x,d,m=map(float,params(row))
            m=int(m)
            def compute(n):
                L=Geometry(a,c,x,n)
                rays=np.array([L.solve(k,d) for k in range(m+2)]+[L.solve(0,1-d)])
                rays[-1,0]*=-1
                return rays
            rays=compute(128)
            low=compute(64)
            agreement=np.max(abs(low/rays-1))
            assert agreement<1.e-7
            chosen=(0,1,2,m,len(rays)-1)
            rays[:,2]/=max(rays[list(chosen),2])
            h,g=statistic(rays[list(chosen),0])
            print(name,'H',round(h,8),'gap',round(g,10),'next',round(rays[m,0]-rays[m+1,0],10),
                  'weakest flux',round(min(rays[list(chosen),2]),9),'quadrature disagreement',agreement)
            for k,v in enumerate(rays):
                sign=-1 if k==len(rays)-1 else 1
                out.writerow([name,a,c,x,d,sign,k if sign==1 else 0,int(k in chosen),*v])
            rows.append((name,m,h,g,rays))
    return rows


def plot(rows):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    ink,teal,rust,muted='#102d41','#006b64','#9c3918','#425d6a'
    mpl.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','axes.spines.top':False,
        'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False,
        'text.color':ink,'axes.labelcolor':ink,'ytick.color':ink,'xtick.color':muted,'pdf.fonttype':42})
    fig,(a,b)=plt.subplots(1,2,figsize=(7.4,2.64),gridspec_kw={'width_ratios':[1.32,1]})
    fig.subplots_adjust(top=.76,bottom=.19,left=.055,right=.99,wspace=.18)
    for ax,title in [(a,'Selected gap and next gap'),(b,'Weakest selected image')]:
        ax.set_title(title,color=ink,fontweight='bold',loc='left',pad=12)
        ax.tick_params(length=0,pad=5)
        ax.set_yticks(range(6),list('FEDCBA'))
        ax.set_ylim(-.53,5.51)
    a.set_xlim(0,4.65)
    a.set_xticks([0,1,2,3,4])
    a.set_xlabel('Gap / critical-angle sine  (× 10$^{-3}$)',labelpad=6)
    b.set_xlim(0,1.63)
    b.set_xticks([0,.5,1,1.5])
    b.set_xlabel('Percent of brightest selected flux',labelpad=6)
    for j,(name,m,h,g,rays) in enumerate(rows):
        i=5-j
        nxt=1000*(rays[m,0]-rays[m+1,0])
        a.plot([nxt,1000*g],[i,i],lw=2.1,color='#b9d0d4',zorder=1)
        a.scatter(1000*g,i,color=teal,s=26,zorder=3)
        a.scatter(nxt,i,color=rust,s=17,zorder=3,marker='D')
        a.text(1000*g+.10,i,f'{1000*g:.2f}',va='center',fontsize=7.8)
        weak=100*min(rays[[0,1,2,m,-1],2])
        b.barh(i,weak,color=teal,height=.46)
        b.text(weak+.045,i,f'{weak:.3f}',va='center',fontsize=7.8)
    fig.savefig(BASE/'figures/resolution.pdf',bbox_inches='tight',pad_inches=.04,
                metadata={'CreationDate':None,'ModDate':None})


if __name__=='__main__':
    (BASE/'data').mkdir(exist_ok=True)
    (BASE/'figures').mkdir(exist_ok=True)
    plot(table())

