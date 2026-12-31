"""Independent example checks. Needs Python, numpy, scipy and mpmath.
The assertions test examples and identities. They do not establish global extremality."""
import math as m
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
import mpmath as mp
mp.mp.dps=60
# Five directions. Integrate one leg and solve separately for five turning points.
from itertools import combinations
def witness(e,d,orders):
    p=(1-e)*m.sqrt(1+2*e)
    def angle(q):
        h=(e-q)/(1-q)
        def f(v):
            y=1-h*v*v
            return (12*h/((1-.999*(1-q)**2*y*y)*(3*(1+y)-2*(1-q)*(1+y+y*y))))**.5
        return quad(f,0,1,epsabs=1e-11,epsrel=1e-11)[0]
    q=[brentq(lambda x: angle(x)-m.pi*(n+d),.0002*e,e,xtol=1.e-14) for n in orders]
    theta=[m.asin(p/((1-x)*m.sqrt(1+2*x))) for x in q]
    def gap(i,j):return abs(m.sin((theta[i]-theta[j])/2))
    def H(i,j,k,l):
        products=[gap(i,j)*gap(k,l),gap(i,k)*gap(j,l),gap(i,l)*gap(j,k)]
        return min(products)/max(products)
    return min(H(*z) for z in combinations(range(5),4)),min(gap(*z) for z in combinations(range(5),2))
for e,d,orders,a,b in [(.001,.25,[0,1,2,3,4],.102,9e-5),(.01,.9,[1,6,7,8,12],.379,5e-5),(.95,.9,[0,8,9,10,14],.355,2e-7)]:
    h,g=witness(e,d,orders)
    assert h>a and g>b
    print("Five directions", e, "H",h,"min half chord",g)
# Single perturbation and the conservative test after measurement.
print("Five percent worst-case certified margin",.379*(.95/1.05)**4-.25)
assert .379*(.95/1.05)**4>.25
assert .999/2.002>.43 and 1.001*7.190<7.205<7.255<.999*7.265
assert .0053/.052>.095665
print("Independent checks passed.")
