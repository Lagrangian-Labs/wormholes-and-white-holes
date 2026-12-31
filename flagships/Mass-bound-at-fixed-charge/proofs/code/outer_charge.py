"""Exterior source bound. Exact local identities and numerical smooth recovery.
Use dimensionless units 2C=1. All numerical limits are diagnostic.
"""
from math import sinh,cosh,tanh,exp
import sympy as sp
from scipy.integrate import solve_ivp
import numpy as np
if not __debug__: raise RuntimeError('Assertions required.')
s,b,z,Y,E,d=sp.symbols('s b z Y E d')
# Treat Y=grad h and E as collinear indeterminates. Coefficient
# comparison checks both pure squares and the bilinear term.
A=s-2*b*z
divX=(b*b-s*s-2*b*(b-2*s*z))*Y**2+(b-2*s*z)*Y*E+z*d
rhs=E**2/4+z*d-(sp.Rational(1,4)-z*z)*(E-2*b*Y)**2
assert sp.expand(divX+(A*Y+z*E)**2-rhs)==0
l,a,y,sg=sp.symbols("l a y sg")
S=a/(1-l)+sg*y
G=(y*sp.tanh(l*y)+S)/(1+S*sp.tanh(l*y)/y)
assert sp.expand(sp.diff(G,l).subs(l,0)-a-y**2+(a+sg*y)**2)==0
print('Weak square identity away from jumps and first-order coefficient verified.')
def tr(k):
    return (1.,0.) if not k else ((k/sinh(k))**2,1/tanh(k)-k/sinh(k)**2)
def model(k,x,y,l):
    a,sigma=tr(k)
    assert k<=y<=x and 2*x*l<1-sigma and 0<l<1
    tau=1-l
    b=min(y,k/tau)
    s0=(b/tanh(b*tau) if b else 1/tau)+sigma*(y-b)
    t=tanh(l*y)
    goal=sigma*(x-y)+(s0+y*t)/(1+s0*(t/y if y else l))
    return sigma,b,goal
def transition(u):
    if u<=0:return 0.,0.
    if u>=1:return 1.,0.
    t=1/(1-u)-1/u
    e=exp(-abs(t));r=e/(1+e)
    return (r if t<0 else 1-r),r*(1-r)*(1/u**2+1/(1-u)**2)
def recover(k,x,y,l,width):
    sigma,b,goal=model(k,x,y,l)
    state=[0.,1.,0.]
    def integrate(length,c,incr):
        def rhs(u,S):
            f,g=transition(u)
            return [length*S[1],(length*(c+incr*f)**2+sigma*incr*g)*S[0],incr*g]
        res=solve_ivp(rhs,(0.,1.),state,rtol=1.e-12,atol=2.e-14,method="DOP853")
        assert res.success
        state[:]=res.y[:,-1]
    assert min(l,1-l)>2*width
    integrate(1-l-2*width,b,0)
    integrate(width,b,y-b)
    integrate(width,y,0)
    inner=state[2]
    integrate(l-2*width,y,0)
    integrate(width,y,x-y)
    integrate(width,x,0)
    assert abs(state[2]-inner-(x-y))<1.e-10 and abs(inner-(y-b))<1.e-10
    return state[1]/state[0]-goal
if __name__=='__main__':
    for case in [(0.,1.,.5,.1),(.6,1.2,.9,.05),(.6,1.2,.61,.05),(.6,1.2,.6,.05),(.6,1.2,1.2,.05),(0.,1.,0.,.1)]:
        vals=[recover(*case,w) for w in (1.e-3,1.e-4,1.e-5)]
        assert min(vals)>-1.e-9 and abs(vals[2])<.02*abs(vals[0])+1.e-9
        print('k, x, y, ell',case,'limit',model(*case)[2], 'errors',np.array(vals))
    for k,x,y in [(0.,1.,.5),(.6,1.2,.9)]:
        a,sigma=tr(k)
        slope=a+y*y-(a+sigma*y)**2
        obs=(model(k,x,y,1e-6)[2]-a-sigma*x)/1.e-6
        assert abs(slope-obs)<2.e-6 and slope>0
        print('slope',slope,'observed',obs)
