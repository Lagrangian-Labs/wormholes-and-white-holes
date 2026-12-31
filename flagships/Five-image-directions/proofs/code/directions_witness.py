"""Finite configurations in a strict uncharged throat.

Run with ordinary Python and assertions enabled. All inequalities use integers
and fractions. The printed decimal intervals are for convenient reading.
"""
if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

from fractions import Fraction as F
from itertools import combinations
from math import isqrt


def atan_inv(n):
    a = sum(F((-1)**k, (2*k+1)*n**(2*k+1)) for k in range(14))
    return a, a + F(1, 29*n**29)


a, b = atan_inv(5)
c, d = atan_inv(239)
PI = (16*a - 4*d, 16*b - 4*c)
D = 10**11
U = 10**24


def rtsqrt(x, upper=False):
    w = isqrt(U*U*x.numerator//x.denominator)
    return F(w + int(upper), U)


def angle_bounds(e, q, n, orbit=False):
    """One leg. Inputs are integers representing fractions with denominator D.

    e=1-3M/R_e is common to source and observer, q=1-3M/R_turn.
    b=B/(3M)^2 = 999/1000. Use v in [0,1], y=1-(e-q)/(1-q)*v^2.
    The integrand is sqrt[12 (e-q)/(1-q) / (G H)].
    G=1-b(1-q)^2 y^2, H=3(1+y)-2(1-q)(1+y+y^2).
    For the counter-rotating source at R=102M the extra factor is
    1+t/(34^(3/2) u^2), with u^2=z^2(3-2z), z=(1-q)y.
    """
    assert 0 < q < e < D
    scale=e.denominator
    den=scale*D
    q,e=scale*q,int(scale*e)
    s, l = den-q, e-q
    Y = s*n*n
    gd, hd = 1000*(den*n*n)**2, den*Y*Y

    def gh(y):
        return gd - 999*y*y, 3*den*Y*(Y+y) - 2*s*(Y*Y+Y*y+y*y)

    y0 = Y
    g0, h0 = gh(y0)
    num = U*U*12*l*gd*hd
    lo, hi = 0, 0
    if orbit:
        assert 34*e==33*den
        radius=den*n*n
        rho=isqrt(U*U*s*s*(den+2*q)//((34*den)**3))
        rlo,rhi=rho*radius**3,(rho+1)*radius**3
        prev=Y*Y*(3*radius-2*Y)
    for i in range(1, n+1):
        y1 = Y-l*i*i
        g1, h1 = gh(y1)
        # Concave quadratic H. The chord error is at most
        # (1-q) * (change in y)^2 / 2. Convert that to units of hd.
        hmin = min(h0,h1)
        hmax = max(h0,h1)+(s*(y0-y1)**2+1)//2
        assert g1 > g0 > 0 and hmin > 0
        bot = isqrt(num//(s*g1*hmax))
        top = isqrt(num//(s*g0*hmin)) + 1
        if orbit:
            nxt=y1*y1*(3*radius-2*y1)
            assert prev > nxt > 0
            bot += (bot*(rlo//prev))//U
            top += (top*(rhi//nxt+1))//U + 1
            prev=nxt
        lo += bot
        hi += top
        y0, g0, h0 = y1, g1, h1
    return F(lo,n*U), F(hi,n*U)


def y_value(e,q,upper=False):
    # u^2=(1-e)^2(1+2e) and t^2=(1-q)^2(1+2q).
    e, q = F(e,D), F(q,D)
    sin2 = (1-e)**2*(1+2*e)/((1-q)**2*(1+2*q))
    si = rtsqrt(sin2,not upper)
    return rtsqrt((1-si)/(1+si),upper)


def direction(e,q,slack,n,d,panels,orbit=False):
    low_q, high_q = q-slack,q+slack
    alo = angle_bounds(e,low_q,panels,orbit)[0]
    ahi = angle_bounds(e,high_q,panels,orbit)[1]
    assert ahi < (n+d)*PI[0] < (n+d)*PI[1] < alo, (
        e,n,panels,slack,float((n+d)*PI[0]-ahi),float(alo-(n+d)*PI[1]))
    return y_value(e,high_q), y_value(e,low_q,True)


def check(e,d,orders,centers,slack,panels,limit,sep,err,orbit=False):
    print('e',e/D,'phase in turns',float(d),'panels',panels)
    rays = []
    for n,q,rad in zip(orders,centers,slack,strict=True):
        interval = direction(e,q,rad,n,d,panels,orbit)
        print(n,*(round(float(v),13) for v in interval))
        rays.append(interval)
    def gap(i,j,upper):
        return rays[j][int(upper)] - rays[i][int(not upper)]
    smallest = min(gap(i,i+1,False)/(1+rays[i+1][1]**2) for i in range(4))
    assert smallest > sep > 0, float(smallest)
    tests = []
    for i,j,k,l in combinations(range(5),4):
        denom = gap(i,k,True)*gap(j,l,True)
        tests += [gap(i,j,False)*gap(k,l,False)/denom, gap(i,l,False)*gap(j,k,False)/denom]
    hmin = min(tests)
    print('lower H',float(hmin),'lower half chord',float(smallest))
    cutoff=F(14 if orbit else 9,100)
    assert hmin > limit and limit*((1-err)/(1+err))**4 > cutoff, float(hmin)
    if orbit:
        assert limit*F(96,104)**4 > F(1,4)


CASES = [
    (D//1000,F(1,4),[0,1,2,3,4],
     [99907766,97757171,93162313,86917603,79843179],
     [100,100,100,100,100],2**15,F(102,1000),F(9,100000),F(1,100)),
    (D//100,F(9,10),[1,6,7,8,12],
     [754202309,247389151,206099133,173606511,94899361],
     [50000,30000,30000,30000,30000],2**16,F(379,1000),F(5,100000),F(15,100)),
    (95*D//100,F(9,10),[0,8,9,10,14],
     [30899672969,404436550,323802228,264104983,132804963],
     [1000000,200000,200000,200000,200000],2**17,F(355,1000),F(2,10**7),F(15,100))
]


ORBIT=(D*F(33,34),F(9,10),[0,8,9,10,14],
       [34007363503,412870698,330301900,269250107,135236486],
       [3000000,200000,200000,200000,200000],2**17,F(354,1000),F(1,10**7),F(10,100),True)



def remote():
    # Retarded phase held at 0.9 turns for all static observers R_O >= 102 M.
    e,d,orders,centers,slack,panels,*_=ORBIT
    outer=[34800000000,414100000,331300000,270000000,135700000]
    v2=F(1,34**2)*F(100,34)
    tmin=F(84,100)
    gamma=rtsqrt(F(1,34**3),True)
    # Direct radial tail after subtracting its zero-impact time.
    extra=(1+gamma/tmin)*rtsqrt(F(3,34**2)/((1-F(1,34**2))*(tmin*tmin-v2)),True)
    assert extra<F(65,1000)
    def t2(q):
        a=F(q,D)
        return (1-a)**2*(1+2*a)
    assert t2(max(outer))>tmin*tmin
    y=[]
    inv=[]
    for n,q,slack_i,hi in zip(orders,centers,slack,outer,strict=True):
        lo=q-slack_i
        assert lo<hi
        assert 2*angle_bounds(e,hi,panels,True)[1]+F(65,1000)<2*(n+d)*PI[0], n
        y.append((y_value(e,hi),y_value(e,lo,True)))
        inv.append((rtsqrt(1/t2(lo)),rtsqrt(1/t2(hi),True)))
    # Lower q brackets were verified already for equal radii.
    def ygap(i,j,upper):
        return y[j][int(upper)]-y[i][int(not upper)]
    def invgap(i,j,upper):
        return inv[i][int(upper)]-inv[j][int(not upper)]
    tests=[]
    for i,j,k,l in combinations(range(5),4):
        tests.append(invgap(i,j,False)*invgap(k,l,False)/(invgap(i,k,True)*invgap(j,l,True)))
        tests.append(ygap(i,l,False)*ygap(j,k,False)/(ygap(i,k,True)*ygap(j,l,True)))
    lo=min(invgap(i,i+1,False) for i in range(4))
    hi=min(invgap(i,i+1,True) for i in range(4))/rtsqrt(1-v2/tmin**2)
    print('all remote observers, lower H',float(min(tests)),'min angle/v interval',float(lo),float(hi))
    assert F(539,10**8)<lo<hi<F(560,10**8)
    assert F(8,10**8)<lo*F(3,200)
    assert min(tests)>F(335,1000)
    assert F(335,1000)*F(97,103)**4>F(1,4)


if __name__ == '__main__':
    for case in CASES:
        check(*case)
    check(*ORBIT)
    remote()

