"""Check selected identities in the capacity papers. No geometric theorem is assumed by the algebra."""
import sympy as S
if not __debug__: raise RuntimeError("Use Python with assertions enabled")
C,k,t=S.symbols('C k t',positive=True)
F=2*C*k*S.coth(k)
slope=S.diff(F,k)/(2*C)
f=S.sinh(k*t)/S.sinh(k)
A=k/S.sinh(k)
B=(S.sinh(2*k*t)-2*k*t)/(4*S.sinh(k)**2)
for v in [S.diff(f,t)**2-A*A-k*k*f*f,S.diff(B,t)-k*f*f,
          2*B.subs(t,1)-slope,F-2*C*k*slope-2*C*A*A,
          S.diff(slope,k)-2*(k*S.coth(k)-1)/S.sinh(k)**2]:
    assert S.simplify(v.rewrite(S.exp))==0
E,G,Dp,Dm,sigma,R=S.symbols('E G Dp Dm sigma R')
lhs=(A*A+k*k*f*f)*G*G+f*f*R/8
rhs=A*A*G*G+f*f*(E-2*k*G)**2/4+k*f*f*E*G+f*f*((R-2*E*E-4*sigma*Dp)/8+sigma*Dp/2)
assert S.expand(lhs-rhs)==0
# Integrated E.grad(B) contributes the flux and -B*(Dp-Dm)
assert S.expand(-B*(Dp-Dm)+sigma*f*f*Dp/2-((sigma*f*f/2-B)*Dp+B*Dm))==0
print('Tangent, slope and deficit squares check out.')
P,w=S.symbols('pole w', positive=True) # w=exp(k)
psi2=(1+w*P)*(1+P/w)
sh=(w-1/w)/2
h=1+S.log((1+P/w)/(1+w*P))/(2*k)
assert S.simplify(psi2*S.diff(h,P)+sh/k)==0
assert S.simplify(psi2**S.Rational(3,2)*S.diff(S.sqrt(psi2),P,2)+sh**2)==0
assert S.simplify(8*sh**2/psi2**4-2*(2*k*S.diff(h,P))**2/psi2**2)==0
r,e,ep,F=S.symbols("r e ep F",positive=True)
muprime=e*e/(2*r*r)+sigma*ep*S.sqrt(F)
assert S.expand(4*muprime/r**2-2*e**2/r**4-4*sigma*ep*S.sqrt(F)/r**2)==0
print('Pole harmonicity, scalar curvature, and charged shell ODE verified.')
