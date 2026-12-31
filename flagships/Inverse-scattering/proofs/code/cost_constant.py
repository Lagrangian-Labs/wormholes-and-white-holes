"""Check both sharp radial-null-deficit coefficients at equal end clocks.

Run python3 code/cost_constant.py. All inputs are analytic model profiles.
The monopole has I=1 exactly. The dipole is integrated on the real tau axis
using its logarithmic derivative. Direct radius quadrature is separate.
The profile is u=t b_0 - (3/2)t a j(a tau). With a=t, cost_constant.csv
tests the leading coefficient. With a=t^2, cost_second.csv tests the next
coefficient too. In that case the compensating bump has squared L2 mass
O(t^4), too small to contribute to the cubic term of the spectral secant.
These floating-point checks do not replace the small-S proof.
"""
from __future__ import annotations

from math import exp, fsum, sqrt, tanh

from scipy.integrate import quad, solve_ivp

from compute import save


CASES = (.05, .01, .002, .0005)
SECOND_CASES = (.05, .02, .01, .005, .003, .002)
LIMIT = sqrt(13 / 126)
C0 = 13 / 252
K2_LIMIT = 811 / 27720
S3_LIMIT = -23 / 2835
SECOND_LIMIT = 1055 / 1287


def bump(x):
    """Unnormalized smooth even bump on 1 < |x| < 2."""
    z = abs(x)
    return exp(-.1 / ((z - 1) * (2 - z))) if 1 < z < 2 else 0.


NORM = 2 * quad(bump, 1., 2., epsabs=2e-14, epsrel=2e-13)[0]


def core(tau):
    """Stable p=q^(-2) and T=tanh(tau/2), even far into the tails."""
    a = exp(-abs(tau))
    return a / (1 + a)**2, tanh(.5 * tau)


def displacement_derivative(tau, t, scale):
    """u = g-1. Keep u separate so tiny tail values do not round to zero."""
    p, _ = core(tau)
    return t * p * (p + 4/3) - 1.5 * t*scale * bump(scale * tau) / NORM


def radius_integrands(tau, t, scale):
    """Positive-half-line integrands for K and K-1/4 respectively.

    At fixed tau, y=tau+chi, ds/dtau=g/q(y)^2, Z=1/(q(y)q(tau)sqrt(g)).
    The first integrand is Z_tau^2 / s_tau. For the second use f_y^2 dy.
    """
    p, T = core(tau)
    z = scale * tau
    g = 1 + displacement_derivative(tau, t, scale)
    gprime = -t * T * p * (2*p + 4/3)
    cdf = 0.
    if z >= 2:
        cdf = .5
    elif z > 1:
        b = (z - 1) * (2 - z)
        jprime = bump(z) * .1 * (3 - 2*z) / (b*b*NORM)
        gprime -= 1.5 * t * scale**2 * jprime
        cdf = quad(bump, 1., z, epsabs=2e-14, epsrel=2e-13)[0] / NORM
    # For even u of zero integral, chi(tau) is the integral from 0 to tau.
    # The primitive of p^2 + 4p/3 is T(3/4 + p/6).
    chi = t * (T * (.75 + p/6) - 1.5 * cdf)
    L = T/g + gprime/(g*g)
    return .25*p*(tanh(.5 * (tau + chi)) + L)**2, .25*p*L*L


def costs(t, scale):
    # On these profiles the factors multiplying p are uniformly bounded.
    # Truncating the two symmetric integrals at 48 loses O(exp(-48)).
    knots = sorted({0., 48., min(1/scale, 48.), min(2/scale, 48.)})

    def integrate(index):
        return 2 * fsum(quad(lambda x: radius_integrands(x, t, scale)[index],
                             lo, hi, epsabs=1e-15, epsrel=2e-13)[0]
                        for lo, hi in zip(knots, knots[1:]))

    return integrate(0), .25 + integrate(1)


def secant(t, scale):
    """Integrate rho' = 3 rho + rho^2 - 4u - 2u^2 from right to left.

    The correction lies at |tau| in [1/scale, 2/scale]. Split the
    domain explicitly so that no long, nearly free segment can hide it.
    Integrate u and rho as well as their squares to check the normalization
    and the Jost coefficient independently of the quadratic identity.
    """
    bound = 2/scale + 48
    knots = sorted({0., *(sign*a for sign in (-1., 1.)
                          for a in (48., 1/scale, 2/scale, bound))}, reverse=True)

    def rhs(tau, state):
        rho = state[0]
        u = displacement_derivative(tau, t, scale)
        return [3*rho + rho*rho - u*(4 + 2*u), -u*u, -rho*rho, -rho, -u]

    # The implicit method stays efficient on tails of length O(1/scale).
    # A backward integral of F uses -F as the corresponding derivative.
    state = [0.] * 5
    for hi, lo in zip(knots, knots[1:]):
        step = (hi - lo) / 32
        sol = solve_ivp(rhs, (hi, lo), state, method="Radau", max_step=step,
                        rtol=5e-11, atol=2e-16)
        if not sol.success:
            raise ArithmeticError(sol.message)
        state = sol.y[:, -1]
    rho_end, u2, rho2, log_a, mass = state
    assert abs(rho_end) < 1e-12
    # S = (H(9/4)-H(1/4))/2, with H(1/4)=0 and both shifts zero.
    return .5*(u2 - .5*rho2), .75*log_a, abs(mass)


def measure(t, *, broad=False):
    # The chosen t range gives g >= 1 - 3 t^2/(2 NORM) > 0 everywhere.
    if not 0 < t <= .05 or 1.5*t*t >= NORM:
        raise ValueError("Outside the tested range of positive g")
    scale = t*t if broad else t
    K, K_identity = costs(t, scale)
    S, S_log, mass_error = secant(t, scale)
    assert .25 < K < 1/3 and S > 0
    assert abs(K - K_identity) < 2e-12
    assert mass_error < 2e-12 and abs(S - S_log) < 2e-12
    return dict(t=t, K=K, K_identity=K_identity, S=S, S_log=S_log,
                scaled=(1/3 - K)/sqrt(S), limit=LIMIT,
                twice_S_over_t2=2*S/t**2, quadratic_limit=C0,
                mass_error=mass_error)


def second_order(t):
    row = measure(t, broad=True)
    K, S = row["K"], row["S"]
    # These residuals subtract the lower-order terms. Use fsum and the
    # quadratic S integral, which avoids cancellation of the two tails.
    row.update(K2=fsum((K, -1/3, C0*t))/t**2, K2_limit=K2_LIMIT,
               S3=fsum((S, -.5*C0*t*t))/t**3, S3_limit=S3_LIMIT,
               second_scaled=fsum((K, -1/3, LIMIT*sqrt(S)))/S,
               second_limit=SECOND_LIMIT)
    return row


def assert_convergence(rows, key, target, relative_tolerance):
    errors = [abs(r[key]/target - 1) for r in rows]
    assert all(a > b for a, b in zip(errors, errors[1:])), (key, errors)
    assert errors[-1] < relative_tolerance, (key, errors[-1])


def generate():
    rows = [measure(t) for t in CASES]
    for key, target in (("scaled", LIMIT), ("twice_S_over_t2", C0)):
        assert_convergence(rows, key, target, .002)

    second = [second_order(t) for t in SECOND_CASES]
    assert abs(2*(K2_LIMIT + S3_LIMIT)/C0 - SECOND_LIMIT) < 1e-14
    assert_convergence(second, "K2", K2_LIMIT, .002)
    assert_convergence(second, "S3", S3_LIMIT, .02)
    assert_convergence(second, "second_scaled", SECOND_LIMIT, .008)
    save("cost_constant", rows)
    save("cost_second", second)


if __name__ == "__main__":
    generate()
