"""Check the ten distances of the three-sky minimax examples.
Only the bracketing of the tolerance for h=0.379 uses exact rationals.
"""
import itertools as it
from math import sqrt,sin,cos,asin,pi,dist
from fractions import Fraction as Q
from scipy.optimize import brentq
if not __debug__: raise RuntimeError('Assertions required.')
def cutoff(h):
    g=((1-h)/(3*h))**.25
    return (1-g)/(1+g)
def lower(h,e):
    t=((1-e)/(1+e))**4*h
    return t/(1-h+t)
def ratios(angles,R):
    z=sqrt(1-R**2)
    v=[(R*cos(t),R*sin(t),z) for t in angles]
    d={(i,j):dist(v[i],v[j])/2 for i,j in it.combinations(range(5),2)}
    ratios=[]
    for i,j,k,l in it.combinations(range(5),4):
        p=[d[i,j]*d[k,l],d[i,k]*d[j,l],d[i,l]*d[j,k]]
        ratios.append(min(p)/max(p))
    return d,min(ratios)
def verify(h,e):
    q=(1-e)/(1+e);L=(1-h)/(1+h)
    def odds(b):
        a=asin(L*sin(b))
        return ((1-L)/(2*cos((a+b)/2)))**2/L
    targets=[v*h/(1-h) for v in [1,q**2,q**4]]
    B=[pi/2]+[brentq(lambda b:odds(b)-t,0,pi/2,xtol=1e-15) for t in targets[1:]]
    D0=.7*min(sin(b)/f for b,f in zip(B,[1,1+e,1/q]))
    sets=[]
    for b,f,t in zip(B,[1,1+e,1/q],targets):
        a=asin(L*sin(b))
        d,H=ratios([-b,-a,0,a,b],D0*f/sin(b))
        assert abs(H-t/(1+t))<2.e-14
        sets.append(d)
    for j in (0,2):
        diff=[sets[1][key]/sets[j][key]-1 for key in sets[1]]
        assert len(diff)==10 and abs(min(diff)+e)<3.e-14 and abs(max(diff)-e)<3.e-14
    return lower(h,e)
if __name__=='__main__':
    h=Q(379,1000)
    assert lower(h,Q('0.07545'))>Q(1,4)>lower(h,Q('0.07546'))
    for h in [.251,.335,.354,.355,.379,(3-sqrt(5))/2]:
        c=cutoff(h)
        v=[verify(h,e) for e in (.8*c,c,1.02*c)]
        assert v[0]>.25>v[2] and abs(v[1]-.25)<1e-14
        print(h,c,v)
