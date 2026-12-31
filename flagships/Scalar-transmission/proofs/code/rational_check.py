"""Exact-arithmetic checks of scalar radius thresholds.
Python 3.10+ with no third-party dependencies. All signs use fractions.
"""
from fractions import Fraction as R
from math import comb
if not __debug__:
    raise RuntimeError("Assertions are required.")
def inverse_capacity(z,xi):
    if xi==1:
        return (1/(z-1),)*2
    assert xi==0 and z>1
    y=1/(2*z-1)
    N=40
    lo=2*sum(y**(2*j+1)/(2*j+1) for j in range(N))
    return lo,lo+2*y**(2*N+1)/((2*N+1)*(1-y**2))
def J(u,xi):
    # F F_u^2 = u for xi=0 and 4u^4 for xi=1
    d=1+3*xi
    return d*sum((-1)**j*comb(4,j)*u**(d+1+j)/(d+1+j) for j in range(5))
def sign(I,z,xi,level,delta,alpha):
    u=1-1/z
    C=alpha*(1-delta)
    if level==0:return 1-C*I
    assert C*I<1
    g=C/(1-C*I)
    H=u**(1+xi)/z+g/z**2
    D=(u**(2+xi)+delta)/(2+xi)-g/z**2
    if level==1:return D
    assert D>0
    B=4*H**3/3 if D>=H else 2*H**3/3+H**4/(4*D)+H**2*D/2-D**3/12
    return J(u,xi)+delta*J(R(1),xi)-B
def bracket(label,val,half,xi,level,alpha=None):
    a,b=R(val)-half,R(val)+half
    for X,direction in [(a,-1),(b,1)]:
        if alpha is None:
            z,delta,clock=X*(1+xi)/2,R(0),R(1)
        else:
            z,delta,clock=R(3),X,R(alpha)
        for I in inverse_capacity(z,xi):
            v=sign(I,z,xi,level,delta,clock)
            assert direction*v>0,(label,X,float(v))
    print(label, 'strictly in', a,b)
if __name__=='__main__':
    for xi,vals in enumerate([('3.16395341','5.74077398','7.67974786'),('2','3.59867451','5.39978518')]):
        for level,x in enumerate(vals):
            bracket(f'b/M xi={xi} level={level}',x,R(5,10**9),xi,level)
    for a,x in [('1','0.34499794'),('0.5','0.022627'),('1.3','0.462512')]:
        bracket('delta alpha='+a,x,R(5,10**(len(x)-1)),0,2,a)
    print("All scalar brackets passed.")
