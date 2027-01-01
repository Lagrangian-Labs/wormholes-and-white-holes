"""Independent radial diagnostics for Proposition 16. Run with assertions.
The primary calculation tunes the tail by Gauss quadrature and a scalar root.
A separate ODE integrates the metric and two losses along the calibrated flow.
The data are fixed separately for each exponent. No interval certification.
Dependencies: NumPy and SciPy from ../requirements.txt in the bundle.
"""
from math import exp, log, expm1, sqrt, inf
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import expit, roots_legendre

if not __debug__:
    raise RuntimeError("Keep assertions enabled.")

# Gaussian rule on [0, 1] and primitive evaluated at each node by rescaling.
x, w = roots_legendre(96)
x, w = (x + 1)/2, w/2
xx = x[:, None] * x[None, :]
def ramp(v):
    return expit(1/(1-v)-1/v)

def cut(v):
    return (1+v)*ramp(1-v)

def rise(v):
    return v * (ramp(v[..., None]*x) @ w)

def rule(g):
    return float(g(x) @ w)

def integral(g, start=0., end=inf):
    return quad(g, start, end, epsabs=3e-12, epsrel=2e-12, limit=150)[0]

def test(p, beta, radius, target, share):
    """Target = total deficit. Share = prescribed fraction in P."""
    a = (3-p)/(p-1)
    m, c = (1+beta**2)/2, (1-beta**2)/2
    delta = .002
    assert 6*delta*radius**(-a) < (1-share)*target
    def logstar(t):
        q = np.exp(-t)
        return np.log1p(c*(1-q)**2/(2*q))
    def B(t):
        q = np.exp(-t)
        return c*(1-q*q)/(c*(1+q*q)+2*m*q)
    def star_energy(t):
        q = exp(-t)
        return exp(-a*(log(radius)+t+log(m*q+c*(1+q*q)/2)))
    half = integral(star_energy) if a else 0.
    # The cutoff is defined by the value of y. The rising segment is
    # defined by y' instead. Use the primitive of the smooth ramp.
    def segment(scale, ynodes, ymatrix, log_in):
        log_values = log_in + scale*x*(B(ymatrix) @ w)
        return (log_in+scale*float(B(ynodes) @ w),
                scale*float(np.exp(-a*log_values) @ w))
    log_r = log(radius)
    log_C, pre = segment(delta,delta*cut(x),delta*cut(xx),
                         log_r+logstar(delta))
    pre += integral(star_energy,0.,delta)
    assert log_C>log_r
    L = share*target*exp(a*log_C)/2
    ry, ryy = rise(x), rise(xx)
    def deficit(ell):
        endlog, post = segment(ell,ell*ry,ell*ryy,log_C)
        y_end = ell/2
        log_A = endlog-log_r-logstar(y_end)
        if a:
            return 2*(pre + L*exp(-a*log_C) + post
                      + exp(-a*log_A)*integral(star_energy,y_end) - half)
        return 2*(2*delta + L + ell - y_end - log_A)
    lo, hi = delta, 1.
    assert deficit(lo)<target
    while deficit(hi)<target:
        hi *= 2
        assert hi<1000
    ell = brentq(lambda v:deficit(v)-target,lo,hi,xtol=1e-13)

    # Recompute in dimensionless log radius z = log(f/r), from the
    # differential equations. k is the ratio of the two axial gradients.
    # The densities are h_p and the trial energy loss, respectively.
    def density(y,z):
        x0 = exp(-z)
        k = float(B(y))/sqrt(-expm1(-z)*(1-beta*beta*x0))
        weight = exp(-a*(log_r + z))
        # Use the norm power also for signed intermediate ODE predictions.
        power = abs(k)**p
        return np.array([weight*(power - p*k + p-1),weight*(k-power)])
    def path(state,duration,first):
        def rhs(v,q):
            y,z = q[:2]
            if first:
                y = delta*(1+v)*(ramp(1-v) if 0<v<1 else 1.-v)
                yp = 0.
            else:
                yp = duration*(ramp(v) if 0<v<1 else v)
            return [yp,duration*B(y),*(duration*density(y,z))]
        sol=solve_ivp(rhs,(0.,1.),state,rtol=2e-11,atol=4e-14,
                      max_step=.025,method='DOP853')
        assert sol.success and np.min(sol.y[0])>=-1e-10 and np.min(sol.y[1])>0
        return sol.y[:,-1]
    v = path([0.,logstar(delta),0.,0.],delta,True)
    actual = 2*L*exp(-a*(log_r+v[1]))
    assert abs(actual-share*target)<3e-10
    v[2] += (p-1)*actual/2
    y,z,I,J = path(v,ell,False)
    assert abs(y-ell/2)<3e-10
    def tail(t):
        return density(t,z+logstar(t)-logstar(y))
    # The difference densities decay exponentially on the model tails.
    I = 2*(I+integral(lambda t:tail(t)[0],y,y+48))
    J = 2*(J+integral(lambda t:tail(t)[1],y,y+48))
    residual = abs(I+J-(p-1)*target)
    assert residual<8e-8 and J>0 and I>=(p-1)*actual-1e-9
    assert (L>0)==(share>0)
    assert abs(deficit(ell)-target)<3e-10

    # Two exact model tails linked by an initial jump. On the bulge
    # |W|=(r/f)^2, so its value in the middle is strictly below one.
    h0 = 2*delta + (target/2-pre)*exp(a*log_C)
    assert h0>2*delta and exp(2*(log_r-log_C))<1
    def left(ratio):
        upper = ratio*delta
        return exp(-a*(log_r+logstar(delta)
               +upper*rule(lambda u:B(delta*cut(ratio*u)))))
    initial = 2*(integral(star_energy,0.,delta)+delta*rule(
        lambda nodes:np.array([left(q) for q in nodes]))
        +(h0-2*delta)*exp(-a*log_C))
    assert abs(initial-target)<1e-10
    return ell,L,actual,initial,residual

if __name__=='__main__':
    print("p    Q/r     r  share        ell          L       energy    initial    loss error")
    errors=[]
    for p in (1.4,2.,2.8,3.):
        for beta,r in ((0.,1.),(.65,1.),(.97,1.4)):
            for share in (0.,.25,.75,.975):
                args = test(p,beta,r,2.,share)
                print(f"{p:.1f}  {beta:.2f}  {r:4.1f}  {share:5.3f}  "
                      + " ".join(f"{v:10.6f}" for v in args[:4])+f"  {args[-1]:.3g}")
                errors.append(args[-1])
    print("Verified",len(errors),"interior or zero-energy targets and 12 initial-jump models.")
    print("Largest absolute two-loss residual",format(max(errors),'.4g'))
