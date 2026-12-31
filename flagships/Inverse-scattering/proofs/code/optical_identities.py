"""Exact checks of the inverse scattering paper. Run with SymPy and assertions."""
import sympy as S
if not __debug__: raise RuntimeError('Use Python with assertions enabled')
R=S.Rational
w=S.symbols('w:19')
def D(f):
    return S.expand(sum(S.diff(f,t)*z for t,z in zip(w,w[1:])))
def euler(f):
    # variational derivative annihilates total derivatives
    a=0
    for x in w[9::-1]:a=S.diff(f,x)-D(a)
    return S.expand(a)
N=[None,w[0]]
for j in range(1,9):N.append(S.expand(D(N[j])-sum(N[a]*N[j-a] for a in range(1,j))))
V,V1,V2,V3=w[:4]
I4=V2**2+10*V*V1**2+5*V**4
I5=V3**2+14*V*V2**2+70*V**2*V1**2+14*V**5
for f in (N[2],N[4],N[6],N[8],N[3]+V**2,N[7]+I4,N[9]-I5):
    assert euler(f)==0 and f.subs(dict.fromkeys(w,0))==0
print('Riccati recursion through order 9 verified modulo total derivatives.')
s,t=S.symbols('s t', positive=True)
p=s*(1-s)
B=p**2
def Dx(F):return S.diff(F,s)*B
def integral(F): return S.integrate(S.expand(S.cancel(F/B)),(s,0,1))
A4=integral(Dx(Dx(B))**2+38*B*Dx(B)**2+92*B**4)
A5=integral(B**5)
assert (A4,A5)==(R(8,935),R(1,218790))
# t=z^2/16, M=1 in the shape inequality
P=4*t**3-16*t**R(7,2)
G=S.diff(P,t)/2
J=14*t+140*t**R(3,2)
assert S.simplify(2*S.diff(G,t)+J-38*t)==0
assert S.simplify(G**2+J*P-92*t**4+1456*t**5)==0
z=S.Symbol('z',positive=True)
poly=S.expand(4*J.subs(t,z*z/16)*2*(z/4)**3*z/8)
coarea=sum(v*S.factorial(k)*S.gamma(R(3,2))/S.gamma(k+R(5,2)) for (k,),v in S.Poly(poly,z).terms())
assert coarea==R(16,8415) and A4==1456*A5+coarea
print("Unit reference and shape constant",A4,A5,coarea)
T=S.Symbol('T')
p=(1-T*T)/4
def dt(F):return 2*p*S.diff(F,T)
def av(F):return S.integrate(S.cancel(F/(2*p)),(T,-1,1))
b=p**2+4*p/3
r=2*p*(3-T)/3
assert S.expand(3*r-dt(r)-4*b)==0
assert S.expand(3*(2*p/3)+dt(2*p/3)-r)==0
c0=av(p**2*b)
s3=-av(p*(2*b**2-r**2))/3
k2=av(p**2*b**2+p*(T*b-dt(b))**2/4)
assert av(b)==R(3,2)
assert (c0,s3,k2,2*(k2+s3)/c0)==(R(13,252),-R(23,2835),R(811,27720),R(1055,1287))
print("Radial cost constants",c0,s3,k2,2*(k2+s3)/c0)
# sign of second divided differences after the optical displacement cancels
a,b,c,r=S.symbols('a b c r',positive=True)
def negdd(f):return S.factor(((f(b)-f(a))/(b-a)-(f(c)-f(b))/(c-b))/(c-a))
for eta in (1,-1):
    assert S.simplify(negdd(lambda x:eta*x/(x+eta*r))-r/((a+eta*r)*(b+eta*r)*(c+eta*r)))==0
print("Discrete and continuous kernels verified.")
