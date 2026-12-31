"""Independent example checks. Needs Python, numpy, scipy and mpmath.
The assertions test examples and identities. They do not establish global extremality."""
import math as m
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
import mpmath as mp
mp.mp.dps=60
# Radial p-capacity. Isotropic RN area radius = 2 cosh(t)+M for xi=1.
# Remove the endpoint singularity by integrating the pure power term exactly.
def length(p,M):
    a=(3-p)/(p-1)
    D=2*(1/a+mp.quad(lambda z: z**(a-1)*mp.expm1(-a*mp.log1p(M*z+z*z)),[0,1]))
    return (mp.beta(a,a)/D)**(1/a)
M=mp.mpf('2.5')
Q=mp.mpf('1.5')
powers=list(map(mp.mpf,['1.2','1.5','2','2.5','2.8','2.95','2.99']))
values=[length(p,M) for p in powers]
print("p-capacity, RN",list(zip(map(float,powers),map(float,values))))
assert all(x>y for x,y in zip(values,values[1:]))
assert all(abs(length(p,mp.mpf(2))-1)<1e-20 for p in powers)
assert abs(Q*mp.coth(Q/(2*values[2]))-M)<1e-25
k=mp.mpf('1e-7')
slope=mp.log(length(3-k,M))/k
print("RN left log slope magnitude",float(slope),"expected",float(mp.log(2)**2/4))
assert abs(slope-mp.log(2)**2/4)<1e-7
print("Independent checks passed.")
