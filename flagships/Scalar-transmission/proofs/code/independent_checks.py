"""Independent example checks. Needs Python, numpy, scipy and mpmath.
The assertions test examples and identities. They do not establish global extremality."""
import math as m
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
import mpmath as mp
mp.mp.dps=60
# Scalar transmission, Table 1. Direct r integrals, without the polynomial antiderivatives.
def margin(z,xi):
    F=lambda r:(1-1/r)*(1-xi/r)
    Fp=lambda r:(1+xi)/r**2-2*xi/r**3
    I=quad(lambda r:1/(r*r*F(r)),z,np.inf)[0]
    g=1/(1-I)
    H=F(z)/z+g/z**2
    D=quad(lambda r:F(r)/r**2,1,z)[0]-g/z**2
    J=quad(lambda r:F(r)*Fp(r)**2/r**2,1,z)[0]
    assert D>0
    sigma=max((H**2-D**2)/(2*D),0)
    return J-(2*H**3/3+2*((H**2+sigma**2)**1.5-sigma**3)/3-sigma**2*D)
for xi,left,target in [(0,3.2,7.67974786),(1,4,5.39978518)]:
    val=2*brentq(lambda z:margin(z,xi),left,10)/(1+xi)
    print("Transmission threshold",xi,val)
    assert abs(val-target)<1e-8
print("Independent checks passed.")
