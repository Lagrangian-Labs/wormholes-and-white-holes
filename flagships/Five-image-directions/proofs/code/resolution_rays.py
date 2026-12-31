"""Rational enclosure of mixed-sense low-order examples at every 0<v<=10^-5.

Here v is the sine of the true critical angle. Variable c is R_ph / sqrt(B)
for these examples, x = sqrt(B)/R_S, and y = sqrt(B)/R along a ray.
The source is static. The two primaries are direct and the other three rays
return on the same side. Integers in the centers column use units of 1e-8.
"""
from fractions import Fraction as F
from itertools import combinations, product
from resolution_bounds import direct,leg,inverse_square,root,PI_LOW,PI_HIGH,verify_pi

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

# name, 100*a, 100*c, 1000*x, 1000*phase, final order, centers
DATA=[
 ("A",50,96,850,520,6,[99176478,90997229,96180810,99855157,97209401]),
 ("B",50,96,900,660,5,[99468200,93296409,97005448,99733709,78585034]),
 ("C",50,96,950,942,3,[99821989,96133409,98136385,99143314,15021815]),
 ("D",60,98,950,966,4,[99843569,96020942,97850220,99361833,8957345]),
 ("E",100,98,960,880,4,[99867124,97143280,98672812,99720328,33371445]),
 ("F",100,98,965,930,5,[99874973,97421451,98783290,99886745,19616791])
]

# Endpoint trials over independent ranges of c, x and phase with alpha fixed.
# These are proposed rational brackets. The inequalities below validate them.
BOX=[
 ([98931485,90913887,96124422,99845245,96914562],[99417783,91080348,96236813,99864532,97500180]),
 ([99309114,93218350,96952314,99718745,78065937],[99624706,93374239,97058135,99748000,79100271]),
 ([99795616,96109793,98120942,99133136,14746668],[99848176,96157005,98151776,99153421,15297304]),
 ([99819633,95996754,97832619,99351171,8681876],[99867336,96045111,97867768,99372382,9233251]),
 ([99841767,97121088,98657631,99713069,33071571],[99892273,97165443,98687913,99727461,33671354]),
 ([99852037,97399293,98768298,99882312,19316398],[99897714,97443582,98798202,99891068,19917500])
]
# Nominal H, gap in parts per million, H for the whole tail, joint H for
# the whole tail, and gap in parts per million in the joint parameter box.
CLAIMS=[
 (290,4180,290,269,4020),
 (319,2920,319,279,2780),
 (282,1020,282,256,980),
 (357,1110,302,269,1070),
 (322,835,322,276,800),
 (359,837,341,295,810)
]


def params(row):
    name,a,c,x,d,m,centers=row
    return F(a,100),F(c,100),F(x,1000),F(d,1000),m


V=F(1,10**5)
D=10**8
STEREO=F(1,10**9)
N=2**15


def root_box(row,index,wide=False):
    name=row[0]
    centers=row[-1]
    a,c,x,d,m=params(row)
    orders=[d,1+d,2+d,m+d,1-d]
    # Direct rho for indices 0 and 4. Turning fraction k otherwise.
    widths=[2000 if name in "AB" else 600,1200,1000,800,4000]
    lo,hi=[F(centers[index]+sgn*widths[index],D) for sgn in [-1,1]]
    dc=dd=F(0)
    if wide:
        dc,dd=(F(1,1000),F(25,10000)) if name in "AB" else (F(3,10000),F(1,1000))
        A,B=BOX[ord(name)-ord('A')]
        lo,hi=F(A[index],D),F(B[index],D)
    cm,cp=c-dc,c+dc
    xm,xp=x-dc,x+dc
    assert 0<lo<hi<1 and 0<cm<=cp<1 and 0<xm<=xp<1
    if index in (0,4):
        left=direct(a,cp,lo,F(0),xp,N,True)
        right=direct(a,cm,hi,V,xm,N,False)
        R=(lo,hi)
    else:
        assert lo>xp
        left=leg(a,cp*lo,lo,F(0),N,True)+leg(a,cp*lo,lo,xm/lo,N,True)
        right=leg(a,cm*hi,hi,V/hi,N,False)+leg(a,cm*hi,hi,xp/hi,N,False)
        R=(root(1/inverse_square(a,cp,hi)),root(1/inverse_square(a,cm,lo),True))
    assert left<2*(orders[index]-dd)*PI_LOW<2*(orders[index]+dd)*PI_HIGH<right,(
        name,index,float(2*(orders[index]-dd)*PI_LOW-left),float(right-2*(orders[index]+dd)*PI_HIGH))
    assert 0<R[0]<R[1]<F(11,10)
    return R


def corners(intervals):
    assert all(p[1]<q[0] for p,q in zip(intervals,intervals[1:]))
    h=F(1)
    for seq in combinations(intervals,4):
        for a,b,c,d in product(*seq):
            r=(b-a)*(d-c)/((c-a)*(d-b))
            h=min(h,r,1-r)
    return h


def check(row,wide=False):
    name=row[0]
    boxes=[root_box(row,i,wide) for i in range(5)]
    a,b=boxes[4]
    ordered=[(-b,-a),boxes[0],boxes[3],boxes[2],boxes[1]]
    g=min(q[0]-p[1] for p,q in zip(ordered,ordered[1:]))
    assert g>0
    print(name,'signed rho intervals',[(round(float(a),11),round(float(b),11)) for a,b in ordered])
    # X=2 tan(theta/2)/v. For |rho|<1.1 this differs from rho by <1e-9.
    assert F(11,10)*(2/(1+root(1-(V*F(11,10))**2))-1)<STEREO
    # If a measured angular bin is enlarged by tau*v on each side, the
    # normalized stereographic enlargement is bounded by 1.001*tau.
    assert 1+F(1,4)*(V*F(12,10))**2<F(1001,1000)
    def values(tau,tail=True):
        p=ordered.copy()
        if tail:p[2]=(F(1),p[2][1])
        e=STEREO+F(1001,1000)*tau
        return [(l-e,h+e) for l,h in p]
    hs=corners(values(F(0),False))
    ht=corners(values(F(0)))
    min_h,min_g,min_tail,wide_h,wide_g=CLAIMS[ord(name)-ord('A')]
    if wide:
        print(name,'joint gap',float(g),'joint H for entire tail',float(ht))
        assert ht>F(wide_h,1000) and g>F(wide_g,10**6)
        return ht,g
    assert hs>F(min_h,1000) and ht>F(min_tail,1000) and g>F(min_g,10**6)
    T=dict(A=265,B=285,C=50,D=65,E=80,F=100)[name]
    he=corners(values(F(T,10**6)))
    print(name,'H',float(hs),'gap',float(g),'tail',float(ht),'margin',T,'ppm, H',float(he))
    assert he>F(1,4)
    return hs,g,ht


if __name__=='__main__':
    verify_pi()
    for row in DATA:
        check(row,False)
        check(row,True)

