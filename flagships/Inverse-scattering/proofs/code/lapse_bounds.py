"""Conditional energy and throat bounds from two scalar threshold ratios.

Run python3 code/lapse_bounds.py from the research directory. The inputs
are tolerances, not observations. We assume exact ERN optics, equal end
clocks, K <= 1 and 1/L <= w <= L. All radii are divided by M.

radius_upper in the tables is the numerical inverse of an integral.
radius_upper_cert uses a finite lower sum with interval arithmetic.
K_lower, radius_lower and radius_upper_cert are rounded outwards to
nine decimal places and checked independently of numerical quadrature.
"""
from __future__ import annotations

from math import (acosh, ceil, cosh, exp, floor, fsum, log, log1p, sqrt)

import mpmath as mp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

from compute import save


SCALE = 10**9
CELLS = 2000


def derivative_bound(S):
    """Upper bound on H'(1/4) from the two-mode secant."""
    if not 0 <= S < 4/27:
        raise ValueError("The secant must be in [0,4/27)")
    b2 = (27*S/32)**(2/3)
    return S*(2.25-b2)/(.25-b2)


def minimizing_time(L, P):
    """Solve B'(T)=0 on the interior-minimum branch used in both tables."""
    c = 1-1/L**2

    def stationarity(T):
        r = c*exp(-T)
        A = log(L)+.5*log1p(r)
        return T+A-P*(1+r)/(2*r*r)

    # B' has the opposite sign to stationarity. For these inputs the
    # latter starts positive with positive derivative and tends to -inf.
    # Its third derivative is negative, so it crosses zero exactly once.
    if not (0 < c < 1 and P > 0 and stationarity(0) > 0 and
            1-c/(2*(1+c))-P*(2+c)/(2*c*c) > 0):
        raise ValueError("Outside the interior-minimum regime for these tables")
    return round(brentq(stationarity, 0., 40.), 10)


def _interval_check(eps, L, T, k_floor, m_floor, m_ceiling):
    """Check integer multiples of 1/SCALE using only decimal inputs.

    Any positive T is allowed. The check does not need to trust the
    minimizer, either root finder, or the adaptive quadrature.
    """
    iv = mp.iv
    e, L, T = [iv.mpf(str(x)) for x in (eps, L, T)]
    S = (iv.log(1+e)-3*iv.log(1-e))/8
    b2 = iv.exp(2*iv.log(27*S/32)/3)
    assert b2 < iv.mpf(1)/4
    P = S*(9-4*b2)/(1-4*b2)
    Imin, Imax = 1/iv.sqrt(1+e), 1/iv.sqrt(1-e)
    term = iv.mpf(1)/6-iv.sqrt(P/70)
    assert term > 0
    assert Imin*(iv.mpf(1)/4+3*term**2) > iv.mpf(k_floor)/SCALE

    Z0 = iv.sqrt(Imax)/4
    x = SCALE/(m_floor*Z0)
    assert x > 1 and Z0*((x*x-1)/2-iv.log(x)) > iv.sqrt(P/8)

    A = iv.log(L**2+(L**2-1)*iv.exp(-T))/2
    B = A+P/4+iv.sqrt(P*(T+A)/2+P**2/16)
    R = m_ceiling*iv.sqrt(Imin)/(2*SCALE)
    step = iv.mpf(2)/CELLS
    total = iv.mpf(0)
    for j in range(1, CELLS+1):
        t = j*step
        d = iv.sqrt(P*t/2)
        u, v = iv.exp(t+d), iv.exp(B+d)
        H = (u+1/u+v+1/v)/2
        if not R > H:
            break  # Omitting any remaining nonnegative terms is safe.
        total += ((R/H)**2-1)**2
    assert step*total > P, (eps, L, step*total, P)


def bounds(eps, L=2.):
    """Return one row for reciprocal lapse limits w in [1/L, L]."""
    if not 0 < eps <= .001 or not L > 1:
        raise ValueError("Require 0 < eps <= 0.001 and L > 1")
    S = (log1p(eps)-3*log1p(-eps))/8
    P = derivative_bound(S)
    Imin, Imax = 1/sqrt(1+eps), 1/sqrt(1-eps)
    K = Imin*(.25+3*max(1/6-sqrt(P/70), 0.)**2)
    Z0 = sqrt(Imax)/4
    # The unknown u is max(Z)/Z0 - 1. log1p retains small increments.
    u = brentq(lambda u: u+.5*u*u-log1p(u)-sqrt(P/8)/Z0, 0., 1., xtol=1e-15)
    lower = 1/(Z0*(1+u))

    T = minimizing_time(L, P)
    A = .5*log(L**2+(L**2-1)*exp(-T))
    B = A+P/4+sqrt(P*(T+A)/2+P**2/16)

    def H(t):
        d = sqrt(P*t/2)
        return cosh(t+d)+cosh(B+d)

    def integral(R):
        # H increases, so the integrand vanishes beyond the cutoff.
        # Substitute t=x^2 to remove the endpoint square root.
        if R <= H(0):
            return 0.
        end = brentq(lambda x: H(x*x)-R, 0., sqrt(acosh(R)), xtol=1e-14)

        def integrand(x):
            h = H(x*x)
            return 2*x*((R-h)*(R+h)/h**2)**2

        return quad(integrand, 0., end, epsabs=1e-13*P, epsrel=1e-10)[0]

    step = 2./CELLS
    grid = [H(step*j) for j in range(1, CELLS+1)]

    def right_sum(R):
        return step*fsum(((R/h)**2-1)**2 for h in grid if h < R)

    def invert(functional):
        return brentq(lambda R: functional(R)-P, H(0), 2*H(0), xtol=1e-14)

    R, R_grid = invert(integral), invert(right_sum)
    value = integral(R)
    assert abs(value/P-1) < 1e-8
    assert abs(right_sum(R_grid)/P-1) < 1e-8
    assert right_sum(R) < P < integral(R_grid)
    upper = 2*R/sqrt(Imin)
    k_floor, m_floor = floor(K*SCALE), floor(lower*SCALE)
    m_ceiling = ceil(2*R_grid*SCALE/sqrt(Imin))
    old = mp.iv.dps
    try:
        mp.iv.dps = max(old, 50)
        _interval_check(eps, L, T, k_floor, m_floor, m_ceiling)
    finally:
        mp.iv.dps = old
    assert K < 1/3 and lower < 4 < upper < m_ceiling/SCALE
    return dict(eps=eps, w_min=1/L, w_max=L, S_max=S, P=P, I_min=Imin, I_max=Imax,
                K_lower=k_floor/SCALE, T=T, A=A, B=B, radius_lower=m_floor/SCALE,
                radius_upper=upper, radius_upper_cert=m_ceiling/SCALE,
                integral=value, right_sum=right_sum(m_ceiling*sqrt(Imin)/(2*SCALE)))


def check_profiles(row):
    """Independent smooth examples w=1+a*s*(1-s), r_min/M=4+a.

    Obtain the scalar ratios from the rescaled Jost equation in y and
    compare the Green integral with the actual spectral secant bound.
    These sample ODE checks are separate from the finite-sum certificate.
    """
    for a in (-.001, .001):
        def norm(s):
            return (1+a*s*(1-s))**-2

        I = quad(norm, 0., 1.)[0]
        K = quad(lambda s: ((1-2*s)*norm(s))**2, 0., 1.)[0]

        def ratio(nu):
            def rhs(y, f):
                p = .25/cosh(y/2)**2
                W = -2*a*p*p/(1+a*p)
                return f[1], W*f[0]-2*nu*f[1]

            sol = solve_ivp(rhs, (-28., 28.), (1., 0.), method="DOP853",
                            max_step=.5, rtol=1e-12, atol=1e-15)
            assert sol.success
            return sol.y[0, -1]**-2

        def green_density(s):
            p = s*(1-s)
            cumulative = quad(norm, 0., s)[0]/I
            g = I*cumulative*(1-cumulative)/(p*norm(s))
            return (g-1)**2/(p*g)  # Both halves by reflection symmetry.

        derivative = quad(green_density, 0., .5, epsabs=1e-16)[0]
        r0, r1 = ratio(.5), ratio(1.5)
        S = (log(r0)-3*log(r1))/8
        assert abs(r0-I**-2) < 1e-10
        assert max(abs(r0-1), abs(r1-1)) < row["eps"]
        assert 0 < derivative <= derivative_bound(S) <= row["P"]
        assert row["K_lower"] < K < 1
        assert row["radius_lower"] < 4+a < row["radius_upper"]
        print(f"a={a:+.3f}, R0={r0:.10f}, R1={r1:.10f}, H'={derivative:.5g}, "
              f"P(S)={derivative_bound(S):.5g}, K={K:.9f}")


def generate():
    sequence = [bounds(10.**-j) for j in range(3, 13)]
    windows = [bounds(.001, L) for L in (1.25, 1.5, 2., 3., 4., 8., 16., 32.)]
    assert sequence[0] == windows[2]
    for a, b in zip(sequence, sequence[1:]):
        assert a["K_lower"] < b["K_lower"]
        assert a["radius_lower"] < b["radius_lower"]
        assert a["radius_upper_cert"] > b["radius_upper_cert"]
    for a, b in zip(windows, windows[1:]):
        assert a["radius_upper_cert"] < b["radius_upper_cert"]
    check_profiles(sequence[0])
    for row in sequence:
        print(f'eps={row["eps"]:.0e}, K>{row["K_lower"]:.9f}, '
              f'{row["radius_lower"]:.9f} < r_min/M < {row["radius_upper_cert"]:.9f}')
    save("lapse_bounds", sequence)
    save("lapse_windows", windows)


if __name__ == "__main__":
    generate()
