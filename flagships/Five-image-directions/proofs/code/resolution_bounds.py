"""Rational enclosures for the remote-observer angular bands.

No floating-point result enters a proof decision. Run with assertions enabled.
The change of integration variable is y = sin(theta) = 2 s / (1+s^2).
All panel factors other than 2 / (1+s^2) increase in y on the outer branch.
"""
from fractions import Fraction as F
from math import isqrt, lcm

if not __debug__:
    raise RuntimeError("Run with Python assertions enabled.")

Q = 10**18
PI_LOW = F(31415926,10**7)
PI_HIGH = F(31415927,10**7)


def verify_pi():
    def arc(n):
        lower=sum(F((-1)**k,(2*k+1)*n**(2*k+1)) for k in range(12))
        return lower,lower+F(1,25*n**25)
    a,b=arc(5)
    c,d=arc(239)
    assert PI_LOW<16*a-4*d<16*b-4*c<PI_HIGH


def root(x,up=False):
    assert x>=0
    return F(isqrt(Q*Q*x.numerator//x.denominator)+int(up),Q)


def F0(a,z):
    return 1-F(2,3)*(2-a)*z+(1-a)*z*z/2


def inverse_square(a,c,k):
    """Return 1/rho^2 for turn z=c*k, with c=min(1,1/sqrt(b))."""
    return k*k*F0(a,c*k)/F0(a,c)


def y_to_s(y,up):
    """Outward rounding of tan(arcsin(y)/2)."""
    assert 0<=y<=1
    return F((Q*y)//(1+root(1-y*y,not up))+int(up),Q) if y not in (0,1) else F(y)


def qpoly(top,bottom):
    """Scale numerator and denominator to integer homogeneous polynomials."""
    den=lcm(*(s.denominator for s in top+bottom))
    return ([int(s*den) for s in top],[int(s*den) for s in bottom])


def polynomial_ratio(top,bottom,s0,s1,n,up):
    """Integrate sqrt(top(y)/bottom(y)) dtheta on monotone panels.

    Numerator degree at most one and denominator degree four or five.
    Return an outward bound for the integral from theta(s0) to theta(s1).
    """
    assert 0<=s0<s1<=1
    t,b=qpoly(top,bottom)
    if len(t)==1:t.append(0)
    assert len(t)==2 and len(b) in (5,6)
    extra=len(b)==6
    if not extra:b.append(0)
    t0,t1=t
    b0,b1,b2,b3,b4,b5=b
    scale=lcm(s0.denominator,s1.denominator)
    start=int(s0*scale)*n
    delta=int((s1-s0)*scale)
    scale*=n
    total=0
    for i in range(n):
        s=start+i*delta
        f=s+delta if up else s
        j=s if up else s+delta
        y=2*f*scale
        r=f*f+scale*scale
        p=r*r
        q=p*r
        value=b0*q+b1*y*p+b2*y*y*r+b3*y**3
        value=value*r+b4*y**4
        if extra:
            value=value*r+b5*y**5
            q*=r
        assert value>0
        num=(t0*r+t1*y)*q
        a=isqrt(Q*Q*num//value)+int(up)
        total+=(a*scale**2)//(scale**2+j*j)+int(up)
    return F(2*delta*total,Q*scale)


def leg(a,z,k,yl,n,up):
    """An upper or lower bound for a single returning leg.

    H=[F0(z)-y^2 F0(z y)]/(1-y^2)=P(y)/(1+y).
    The independent k bounds sqrt(b) times the turning inverse radius.
    """
    l=F(2,3)*(2-a)*z
    r=(1-a)*z*z/2
    p=[1-l+r,1-l+r,-l+r,r]
    den=[p[0],p[1],p[2]-k*k*p[0],p[3]-k*k*p[1],-k*k*p[2],-k*k*p[3]]
    return polynomial_ratio([1,1],den,y_to_s(yl,not up),F(1),n,up)


def direct(a,c,rho,lo,hi,n,up):
    """Direct outer angular integral for b=1/c^2, y=z/c."""
    den=[F0(a,c)/(rho*rho),0,-1,F(2,3)*(2-a)*c,-(1-a)*c*c/2]
    return polynomial_ratio([1],den,y_to_s(lo,not up),y_to_s(hi,up),n,up)


def last_turn(rho,a,c):
    """Upper bound for k=z_turn/c at fixed normalized impact rho>1."""
    low,high=0,10**11
    # The polynomial in k increases up to one.
    while low+1<high:
        m=(low+high)//2
        if rho*rho*inverse_square(a,c,F(m,10**11))<1:
            low=m
        else:
            high=m
    return F(high,10**11)


def return_bound(rho,na=10,nc=128,n=192):
    worst=F(0)
    for i in range(na):
        a=F(na+i,2*na)
        a1=a+F(1,2*na)
        k=1/rho
        for j in range(nc):
            c=F(j+1,nc)
            k1=last_turn(rho,a1,c)
            worst=max(worst,leg(a,c*k1,k,F(0),n,True))
            k=k1
    print('single returning leg',float(rho),'below',float(worst))
    return worst


def inside_bound(rho,nc=160,n=160):
    """Upper bound for 2 rho c times the integral for inner sources.

    With c in [1,2] the worst z=c*y in a panel is the one closest to 1.
    """
    worst=F(0)
    for i in range(nc):
        c0=F(nc+i,nc)
        c1=c0+F(1,nc)
        total=F(0)
        for j in range(n):
            y0=F(2*n*j,n*n+j*j)
            y1=F(2*n*(j+1),n*n+(j+1)**2)
            z=min(max(c0*y0,F(1)),c1*y1)
            t=rho*z*(2-z)
            angle=F(2*n,n*n+j*(j+1))
            total+=angle/root(1-t*t)
        worst=max(worst,2*rho*c1*total)
    print('inner direct',float(rho),'below',float(worst))
    return worst


def check():
    verify_pi()
    A=20*PI_LOW/11
    # This direct bound is also a comparison for b<1.
    for x,m,t in [(930,1,5577),(994,2,12064),(992,2,11112),(997,3,14647)]:
        z=direct(F(1,2),F(1),F(x,1000),F(0),F(1),256,True)
        print('outer direct',x/1000,'below',float(z))
        assert z<F(t,1000)<m*(2*PI_LOW if x==994 else A)
    for x,m,t in [(755,1,5643),(990,2,12420),(980,2,11073),(997,3,16991)]:
        z=inside_bound(F(x,1000))
        assert z<F(t,1000)<m*(2*PI_LOW if x==990 else A)
    for x,m,t in [(12350,1,2845),(10199,2,6261),(10270,2,5677),(10080,3,8341)]:
        z=return_bound(F(x,10000))
        assert 2*z<2*F(t,1000)<m*(2*PI_LOW if x==10199 else A)
    vmax=F(1,20)
    for a,b in [(F(93,100),F(1235,1000)),(F(755,1000),F(1))]:
        assert (b/a)*2/(1+root(1-(vmax*b)**2))<F(4,3)
    # Any late outgoing ray has rho<1.235.
    assert F(199,10000)/root(1-(vmax*F(1235,1000))**2)<F(2,100)
    assert F(27,1000)/root(1-(vmax*F(1235,1000))**2)<F(28,1000)
    assert F(11,1000)/root(1-(vmax*F(1235,1000))**2)<F(12,1000)
    print("remote sky band checks passed")


if __name__=='__main__':
    check()

