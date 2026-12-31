"""Finite algebraic checks for the direction bounds and scaling limits."""
if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

from fractions import Fraction as F
from math import comb, factorial
import sympy as sy
from directions_witness import PI, rtsqrt


def exp_lower(x, m=40):
    return sum(x**j/factorial(j) for j in range(m+1))


def exp_upper(x):
    assert F(0) < x < 4
    return exp_lower(x) + 2*x**41/factorial(41)


def critical():
    def q(s):
        return 36*s**4-68*s**3+30*s**2+9*s-6
    def a(s):
        return (6*s*s-8*s+3)/(3-4*s)
    l,h = F(1,2),F(2,3)
    for _ in range(72):
        m=(l+h)/2
        if q(m)>0: h=m
        else: l=m
    assert q(l)<0<q(h)
    low,high = a(l)*(1-h*h),a(h)*(1-l*l)
    assert F(36,100)<low<high<F(37,100)
    xl=2*PI[0]*rtsqrt(low)
    xh=2*PI[1]*rtsqrt(high,True)
    ql,qh = 1/exp_upper(xh),1/exp_lower(xl)
    assert F(2283619180,10**11)<ql<qh<F(2283619181,10**11)
    print('critical factor in (0.02283619180, 0.02283619181)')


def derivative():
    # The analytical polynomial is divided by the exact double root at z=1.
    a,b,z = sy.symbols('a b z')
    f=1-2*(2-a)*z/3+(1-a)*z*z/2
    c=(1+a)/6
    L=1-(1-a)*z
    D=(1-z)*L
    G=1-b*z*z
    K=c*(1+2*z)-(1-a)*z*z/2
    J=D*G*sy.diff(f,z)-2*sy.diff(D,z)*G*f+2*b*z*f*D
    v=z*z*f/c
    lam=z*(2-z-(2*a-1)/(1+a)*(1-z)**2)
    assert sy.cancel((v-lam**2)*(1+a)**2-z**2*(2*a-1)*(1-z)**3*(3+(2*a-1)*z))==0
    raw=c*c*L**6*G**3*(1+3*v+lam*(3+v))-2*a*(1-b)*J**2*K**3
    poly=sy.Poly(sy.cancel(raw/(1-z)**2),z,a,b,domain=sy.QQ)
    assert poly.degree_list()==(17,8,3)

    # First map z=u/(1+u), then r=(1/2+2t/3)/(1+t).
    # Multiply by positive denominators (1+u)^17 and
    # [(1+t)(3+3t-4P)]^8 (1+t)^6 where P=1/2+2t/3.
    # Build homogeneous coefficients independently in the two variables.
    t=sy.symbols('t')
    p=sy.Poly(sy.Rational(1,2)+sy.Rational(2,3)*t,t)
    h=sy.Poly(1+t,t)
    ar=6*p*p-8*p*h+3*h*h
    ad=h*(3*h-4*p)
    basis={(j,k):ar**j*ad**(8-j)*p**(2*k)*h**(6-2*k)
           for j in range(9) for k in range(4)}
    rows=[sy.Poly(0,t) for _ in range(18)]
    for (i,j,k),val in poly.terms():
        rows[i]+=val*basis[j,k]
    all_coefficients=[]
    for i in range(18):
        for j in range(23):
            value=sum(comb(17-k,i-k)*rows[k].nth(j) for k in range(i+1))
            all_coefficients.append(value)
    assert len(all_coefficients)==414 and min(all_coefficients)>0
    print('derivative signs',len(all_coefficients),'positive coefficients')


def angular_comparison():
    r,w=sy.symbols('r w')
    t=(r+w)/(1+r)
    p=r/(1+r)
    a2=(t+p)/(2*t*t-t*w*(t-p))
    b2=2*p*p/(t*t*(t+p))
    num=w**4+5*r*w**3+4*r**2*w*(3*w-1)+r**3*(2*w*w+6*w-4)
    den=(2*r+w)*(r+w)**2*(2*r+2*w-w*w)
    assert sy.cancel((1-w*a2-(1-w)*b2)*den-(1-w)*num)==0
    assert 2*F(9,16)**2+6*F(9,16)-4==F(1,128)
    print('positive-rational angular comparison OK')


def useful_numbers():
    # Explicit loose inequalities used in the proofs.
    assert 1+rtsqrt(F(2),True)<F(29,12)<exp_lower(F(9,10),4)
    assert exp_lower(F(1545,1000))>rtsqrt(F(5),True)+rtsqrt(F(6),True)
    assert F(1545,1000)**2*F(5,12)<1
    assert exp_lower(F(14,10))>rtsqrt(F(25,7),True)+rtsqrt(F(32,7),True)
    assert exp_lower(F(82,100))>F(19,21)+rtsqrt(1+F(19,21)**2,True)
    assert F(10,3)*F(14,10)+F(5,3)*rtsqrt(F(4,3),True)*F(82,100)<2*PI[0]
    assert exp_lower(F(2))>7
    assert F(72,10)**2<4*PI[0]**2*F(136,100)
    assert (1+rtsqrt(1-F(995,1000)**2,True))**2/F(995,1000)**2<F(4,3)
    assert F(379,1000)*F(95,105)**4>F(1,4)
    assert F(355,1000)*F(96,104)**4>F(1,4)
    # K(w) reaches at most 3.75 for w <= 0.995.
    assert 1-F(995,1000)**2>F(99,1000)**2
    x=F(15,8)
    assert sum(x**i/factorial(i) for i in range(1,14,2))**2>F(1000,99)
    assert F(5,3)*F(15,4)<2*PI[0]
    assert (1+rtsqrt(F(11,10),True))**2/F(1995,1000)<exp_lower(F(3,4))
    assert 180*F(29,10)/F(1995,1000)<262
    assert (1+rtsqrt(F(1049),True))/2<exp_lower(F(282,100))
    assert F(5,3)*(F(3,4)+F(282,100))<6
    assert (1+180*F(5,1995))/181<F(9,100)**2
    assert F(10,3)/F(997,1000)*F(8,100)/(1-F(8,100)**2)<F(27,100)<2*PI[0]-6
    assert F(3,5)*PI[0]*F(997,1000)>F(187,100)
    x=F(187,100)
    assert sum(x**i*(F(8,100) if i%2 else F(1))/factorial(i) for i in range(7))>F(7,2)
    assert 1/(F(7,2)**2*F(91,100))<F(9,100)
    for x,y in [(F(7,10),F(2,5)),(F(618,1000),F(1,3))]:
        assert (x-x**3/6)**2>y
    assert (6*F(618,1000))**2*F(15,4)<F(72,10)**2
    assert exp_lower(4*PI[0]*rtsqrt(F(2))/F(72,10))>F(100,9)
    assert exp_lower(F(21,10))>8
    assert F(1,4)*(1+F(21,10)+F(1,32))<1
    print('fixed numerical cutoffs OK')


def expansion():
    a=sy.symbols('a',positive=True)
    c=(1+a)/6
    k=sy.sqrt(2*c/a)
    l=(2*a-1)*k**4/(1+a)
    lam=1/(128*a*c)
    assert sy.simplify(2*k*sy.sqrt(lam)-1/(4*a))==0
    assert sy.simplify((sy.sqrt(k)/(4*sy.sqrt(c)))**4-lam)==0
    coefficient=sy.simplify(sy.sqrt(lam)*(3*l/(2*k)+k/4))
    assert sy.simplify(coefficient-(5*a-2)/(32*a*a))==0
    assert sy.simplify(sy.diff(coefficient,a)-(4-5*a)/(32*a**3))==0
    print('scaled coefficient',coefficient)



def moving_numbers():
    # Upper bounds for asinh and P. All comparisons use rational arithmetic.
    def asinh_upper(x):
        # x is nonnegative and bounded by 6 here. Test e^z > x+sqrt(1+x^2).
        y=x+rtsqrt(1+x*x, True)
        l,h=0,30000
        assert exp_lower(F(h,10000))>y
        while l+1<h:
            m=(l+h)//2
            if exp_lower(F(m,10000))>y:
                h=m
            else:
                l=m
        return F(h,10000)
    def P(t):
        return F(5,6)*PI[1]/rtsqrt(2*t)*asinh_upper(rtsqrt(t/(1-t),True))
    def J(t):
        s=(24-25*t)/7
        v=rtsqrt(t*t-s*s)
        return F(5,3)*rtsqrt(2/(t+v),True)*asinh_upper(s/rtsqrt((t+v)*(1-t)))
    A=20*PI[0]/11
    p=F(99,100)
    s=rtsqrt(1-p*p,True)
    assert F(571,100)<A
    assert P(F(76,100))<A/2
    assert F(10,3)*asinh_upper(1/rtsqrt(rtsqrt(1-p*p)))<A
    assert exp_lower(A*F(3,5))>25
    assert (1+rtsqrt(1+s,True))**2/(1+p)<exp_lower(F(77,100))
    assert 75*F(275,199)<104
    assert (1+rtsqrt(F(417),True))/2 < exp_lower(F(238,100))
    assert F(5,3)*(F(77,100)+F(238,100))<F(54,10)
    B=F(135,1000)
    assert (1+F(75,199))/76<B*B
    assert (1-p)/(1+p)<F(71,1000)**2
    assert (B+F(71,1000))/(1-F(71,1000))<F(1,4)
    assert (1+s)**2/p**2<F(4,3)
    z=F(9,100)
    assert F(10,3)/rtsqrt(p)*z/(1-z*z)<F(31,100)<A-F(54,10)
    assert A*F(3,10)*rtsqrt(p)>F(17,10)
    x=F(17,10)
    assert sum(x**i*(z if i%2 else 1)/factorial(i) for i in range(8))>3
    assert 1/(9*(1-B))<F(14,100)
    assert exp_lower(2*A*rtsqrt(F(2))/F(72,10))>F(100,14)
    assert A/(PI[1]*F(5,6))>2
    for a,b,c in [(76,79,567),(79,86,534),(86,96,560)]:
        total=P(F(b,100))+J(F(a,100))
        print('moving-source two-return bound',a,b,float(total))
        assert total<F(c,100)<A
    assert exp_lower(F(20,11))>F(17,3)
    assert (1+exp_upper(F(2,5)))/(1+exp_lower(F(2,5)+F(20,11)))<F(1,4)
    assert F(14,17)*2/(1+exp_lower(F(20,11)))<F(1,4)
    assert exp_lower(F(20,11))>4
    print('moving-source constants OK')



if __name__=='__main__':
    critical()
    derivative()
    angular_comparison()
    useful_numbers()
    moving_numbers()
    expansion()

