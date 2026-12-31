"""Independent example checks. Needs Python, numpy, scipy and mpmath.
The assertions test examples and identities. They do not establish global extremality."""
import math as m
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
import mpmath as mp
mp.mp.dps=60
# Pulse-recapture, section 7. Two piecewise-constant histories with identical moments.
def parts(a,reverse=False):
    t=4/(2-a)
    I=[(0,a),(a+t,2+t)]
    return sorted([(6-r,6-l) for l,r in I]) if reverse else I
def lap(I):
    return sum(m.exp(-l)-m.exp(-r) for l,r in I)/2
def crit(I,e):
    h=1+e
    edges=sorted(set([0,6]+[t for pair in I for t in pair]))
    for l,r in reversed(list(zip(edges,edges[1:]))):
        def rhs(s,h):
            F=sum(max(0,min(s,b)-a) for a,b in I)/2
            return 1-(1+e*F)/h
        res=solve_ivp(rhs,[r,l],[h],rtol=1e-12,atol=1e-14,method="DOP853")
        assert res.success
        h=res.y[0,-1]
    return h
A=parts(.5)
B=parts(brentq(lambda a:lap(parts(a,True))-lap(A),0,1),True)
for I in (A,B):
    assert abs(sum((r*r-l*l)/4 for l,r in I)-3)<1e-12
    assert abs(lap(I)-lap(A))<1e-12
a,b=crit(A,.1),crit(B,.1)
print("Pulse recapture, limiting thresholds",a,b,"common moment",lap(A))
assert 1.021692980<a<1.021698993 and 1.022073300<b<1.022079325
assert a+.0001<1.02188<b-.0001
print("Independent checks passed.")
