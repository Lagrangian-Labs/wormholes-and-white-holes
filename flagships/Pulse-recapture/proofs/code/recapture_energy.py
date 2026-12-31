#!/usr/bin/env python3
"""Check the transparent-shell reversals on a T=1 matched pair.

Run with assertions enabled and the versions in requirements.txt.
The fixed-point checks certify signs and two disjoint crossing brackets
at two amplitudes. The amplitude sweep and plot are numerical only.
Use --save to write data/recapture_energy.csv and figures/recapture_energy.pdf.
"""
import argparse
import csv
from datetime import datetime, timezone
from math import factorial, isqrt
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from mpmath import mp

ROOT = Path(__file__).resolve().parents[1]
DIGITS = 84


# Outward-rounded integer intervals, common scale D. Only nonnegative
# denominators bounded away from zero are used. No float or mp operations
# enter the interval evaluations.
D = 10**80
DEGREE = 82


class Box:
    def __init__(self, a, b=None):
        if b is None:
            assert type(a) is int
            a = b = a * D
        assert type(a) is type(b) is int and a <= b
        self.lo, self.hi = a, b

    def __neg__(self):
        return Box(-self.hi, -self.lo)

    def __add__(self, other):
        b = box(other)
        return Box(self.lo+b.lo, self.hi+b.hi)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        b = box(other)
        ends = [x*y for x in (self.lo, self.hi) for y in (b.lo, b.hi)]
        return Box(min(ends)//D, -(-max(ends)//D))

    __rmul__ = __mul__

    def __truediv__(self, other):
        b = box(other)
        assert b.lo > 0
        return self * Box(D*D//b.hi, -(-D*D//b.lo))

    def __rtruediv__(self, other):
        return box(other) / self

    def sqrt(self):
        assert self.lo >= 0
        return Box(isqrt(self.lo*D), isqrt(self.hi*D)+1)

    def exp(self):
        # Horner recurrence for the Taylor polynomial on |x|<=2.
        # e^2<8 and the absolute remainder is less than one unit of 1/D.
        assert -2*D <= self.lo <= self.hi <= 2*D
        assert 8*2**(DEGREE+1)*D < factorial(DEGREE+1)
        y = Box(1)
        for j in range(DEGREE, 0, -1):
            p = self*y
            y = Box(D + p.lo//j, D - ((-p.hi)//j))
        return Box(y.lo-1, y.hi+1)


def box(value):
    return value if isinstance(value, Box) else Box(value)


def guess(value, places):
    """Only propose rational endpoints. All bracket tests use integer arithmetic."""
    n = int(mp.nint(value*10**places))
    unit = D//10**places
    assert unit*10**places == D
    return Box((n-1)*unit, (n+1)*unit)


def endpoints(interval):
    return Box(interval.lo, interval.lo), Box(interval.hi, interval.hi)


def sign(interval):
    assert interval.lo > 0 or interval.hi < 0, "inconclusive sign"
    return 1 if interval.lo > 0 else -1


def format_box(interval, places):
    unit = D//10**places

    def fmt(n):
        i, f = divmod(abs(n), 10**places)
        return ("-" if n < 0 else "") + str(i) + "." + str(f).zfill(places)

    return "[" + fmt(interval.lo//unit) + ", " + fmt(-(-interval.hi//unit)) + "]"


# T=1, w=1/3, mu=1/2. The occupied pieces have density 3.
def segments(a, reflected):
    one = 1 + 0*a
    w = one/3
    q = one/(9*(w-a))
    parts = [(a, 3), (q, 0), (w-a, 3), (one-w-q, 0)]
    return parts[::-1] if reflected else parts


def supports(pulse):
    t = 0
    for length, density in pulse:
        if density:
            yield t, t+length
        t = t+length


def exp_moment(pulse, exponent=-1, exp=mp.exp):
    return sum(3*exponent*(exp(exponent*y)-exp(exponent*x))
               for x, y in supports(pulse))


def matched_pair():
    first = segments(mp.mpf(1)/12, False)
    target = exp_moment(first)
    b = mp.findroot(lambda x: exp_moment(segments(x, True))-target, ('.08', '.12'))
    pair = first, segments(b, True)
    for pulse in pair:
        assert all(length > 0 for length, _ in pulse)
        assert abs(sum(3*(y-x) for x, y in supports(pulse))-1) < mp.mpf('1e-75')
        assert abs(sum(3*(y*y-x*x) for x, y in supports(pulse))-1) < mp.mpf('1e-75')
        assert abs(exp_moment(pulse)-target) < mp.mpf('1e-75')
    return b, pair


def checked_pair(b):
    a = Box(1)/12
    bracket = guess(b, 68)
    low, high = endpoints(bracket)
    assert low.lo > 0 and 6*high.hi < D
    first = segments(a, False)
    target = exp_moment(first, exp=lambda x: box(x).exp())
    for candidate, expected in ((low, -1), (high, 1)):
        value = exp_moment(segments(candidate, True), exp=lambda x: box(x).exp())
        assert sign(value-target) == expected
    return first, segments(bracket, True)


def modes(r, mass, rate, sqrt):
    """In du=ds/R, R_u=R-m and m_u=rate*R. R=A exp(pu)+B exp(qu)."""
    p = (1+sqrt(1-4*rate))/2
    q = 1-p
    a = (p*r-mass)/(p-q)
    b = (mass-q*r)/(p-q)
    return p, q, a, b


def solve(z, eps, pulse, regular=False):
    """Segment solution at high precision. With regular=True return K(T)D(T) and clocks."""
    r, mass = z, mp.one
    clocks = []
    for length, density in pulse:
        rate = density*eps
        p, q, a, b = modes(r, mass, rate, mp.sqrt)
        u = length/r
        for _ in range(14):
            ep = mp.expm1(p*u)
            eq = mp.expm1(q*u) if density else 0
            radius = r + a*ep + b*eq
            duration = a*ep/p + b*(eq/q if density else u)
            if abs(duration-length) < mp.mpf('1e-70'):
                break
            u -= (duration-length)/radius
        else:
            raise ArithmeticError("clock inversion failed")
        r, mass = radius, mass+rate*length
        assert u > 0 and r > (0 if regular else mass)
        clocks.append(u)
    return (r-mass)*mp.exp(-sum(clocks))/(1 if regular else z-1), clocks


def enclose(z, eps, pulse, clocks, regular=False):
    """Certify every clock bracket and then the endpoint energy."""
    assert regular or z.lo > (1+eps).hi
    r, mass, elapsed = z, Box(1), Box(0)
    for j, ((length, density), approx) in enumerate(zip(pulse, clocks, strict=True)):
        rate = density*eps
        p, q, a, b = modes(r, mass, rate, Box.sqrt)
        # Positive R throughout implies a strictly increasing clock map.
        assert min(b.lo, length.lo)>0 and (regular or a.lo>0)
        if density:
            assert q.lo > 0
        else:
            # Exact gap solution takes q=0, avoiding division by q.
            p, q, a, b = Box(1), Box(0), r-mass, mass
            assert regular or a.lo > 0
        u = guess(approx, 62-5*j)
        assert u.lo > 0
        if regular:
            # A negative first exponential is allowed. Bound its worst
            # contribution to d(duration)/du throughout [0,u.hi/D].
            assert p.lo>0 and q.lo>=0
            if a.lo<0:
                assert (Box(a.lo,0)*(p*Box(u.hi,u.hi)).exp()+b).lo>0
        for endpoint, expected in zip(endpoints(u), (-1, 1)):
            first = a*((p*endpoint).exp()-1)/p
            second = b*((q*endpoint).exp()-1)/q if density else b*endpoint
            assert sign(first+second-length) == expected
        r = a*(p*u).exp() + b*(q*u).exp()
        mass += rate*length
        elapsed += u
        assert r.lo > (0 if regular else mass.hi)
    return (r-mass)*(-elapsed).exp()/(1 if regular else z-1)


def independent(z, eps, pulse):
    """Integrate both null generators with separate affine speeds in binary64.

    A=ds_+/dlambda, B=ds_-/dlambda. Equality of ingoing fluxes in lambda
    gives dm_-/ds_+=rate*A/B. Start at E0=M, m_-(0)=0. No exponentiation,
    reduced transmission or curvature identity is used in this check.
    """
    from scipy.integrate import solve_ivp

    z, eps = float(z), float(eps)
    y = [z, z, 1., 0., 1., (z-1)/z]
    for length, density in pulse:
        rate = density*eps

        def rhs(_, state):
            r, inner_r, mass, inner_mass, a, b = state
            return (1-mass/r, (1-inner_mass/inner_r)*b/a,
                    rate, rate*a/b, -mass*a/r**2, -inner_mass*b*b/(a*inner_r**2))

        sol = solve_ivp(rhs, (0., float(length)), y, method='DOP853',
                        rtol=5e-14, atol=5e-16, max_step=0.02)
        assert sol.success
        r, inner_r, mass, inner_mass, a, b = sol.y
        assert max(abs(r-inner_r)) < 2e-13
        assert min(mass-inner_mass) > 0 and min(inner_mass) >= 0
        assert max(abs(a*(1-mass/r)-b*(1-inner_mass/inner_r))) < 2e-13
        y = sol.y[:, -1]
    return y[2]-y[3]


def comparison(z, eps, pair):
    return solve(z, eps, pair[1])[0] - solve(z, eps, pair[0])[0]


def certified_difference(z, eps, pair, boxes, direct=False):
    z_mp = mp.mpf(z.lo+z.hi)/(2*D)
    eps_mp = mp.mpf(eps.lo+eps.hi)/(2*D)
    result = []
    for pulse, pulse_box in zip(pair, boxes):
        energy, clocks = solve(z_mp, eps_mp, pulse)
        if direct:
            assert abs(independent(z_mp, eps_mp, pulse)-float(energy)) < 2e-13
        result.append(enclose(z, eps, pulse_box, clocks))
    return result[1]-result[0]


def coefficients(pair):
    """Compute B from the double-moment formula and I by canceling matched moments."""
    def b(pulse):
        def integrand(s):
            inner = mp.zero
            for x, y in supports(pulse):
                t = min(s, y)
                if t > x:
                    inner += (t-x)*(1+(2*s-x-t)/4)
            return 18*mp.exp(-s)*inner

        return sum(mp.quad(integrand, [x, y]) for x, y in supports(pulse))-exp_moment(pulse)**2

    delta_b = b(pair[1])-b(pair[0])
    integral = (exp_moment(pair[1], 1)-exp_moment(pair[0], 1))/2
    assert 0 < delta_b < integral
    return delta_b, integral


def vacuum_root(pair):
    """First-order loss integral 3*int ds/d0, independently of the J kernel."""
    def loss(pulse, a):
        def primitive(t):
            d = mp.lambertw(a*mp.exp(a+t))
            return mp.log(d)-1/d
        return 3*sum(primitive(y)-primitive(x) for x, y in supports(pulse))

    return mp.findroot(lambda a: loss(pair[1], a)-loss(pair[0], a), ('.3', '.4'))


def crossing_pair(g, pair, slope, outer_limit):
    eps = g*g
    def diff(a):
        return comparison(1+a, eps, pair)
    inner = mp.findroot(diff, (g*slope, g*slope*mp.mpf('1.4')))
    outer = mp.findroot(diff, (outer_limit-mp.mpf('.04'), outer_limit))
    assert eps < inner < outer < mp.mpf('.5')
    assert max(abs(diff(inner)), abs(diff(outer))) < mp.mpf('1e-60')
    return eps, 1+inner, 1+outer, inner/g


def certify(eps, root_row, points, pair, boxes):
    print("epsilon", mp.nstr(root_row[0], 5))
    for z, expected in zip(points, (-1, 1, -1), strict=True):
        diff = certified_difference(z, eps, pair, boxes, direct=True)
        assert sign(diff) == expected
        print("  z", format_box(z, 4), "T_plus - T_minus", format_box(diff, 20))
    for r, s in zip(root_row[1:3], (1, -1)):
        bracket = guess(r, 22)
        left, right = endpoints(bracket)
        assert sign(certified_difference(left, eps, pair, boxes)) == -s
        assert sign(certified_difference(right, eps, pair, boxes)) == s
        print("  crossing bracket", format_box(bracket, 22))


def save(rows, launches, slope, outer_limit):
    dest = ROOT / "data" / "recapture_energy.csv"
    dest.parent.mkdir(exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["epsilon", "z_inner", "z_outer", "inner_excess_over_sqrt_epsilon",
                         "inner_limit", "outer_z_limit", "launch_z", "T_minus", "T_plus",
                         "T_plus_minus_T_minus"])
        for row in rows:
            samples = launches if row == rows[-1] else [("",)*4]
            for sample in samples:
                values = (*row, slope, 1+outer_limit, *sample)
                writer.writerow([mp.nstr(x, 33) if not isinstance(x, str) else x for x in values])
    print("Wrote data/recapture_energy.csv")


def plot(rows, launches, slope):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    ink, muted, grid = "#102D41", "#425D6A", "#DEEBEC"
    positive, negative = "#006B64", "#9C3918"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": ink,
        "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42, "path.simplify": False, "pdf.compression": 9,
    })
    fig = plt.figure(figsize=(7.10, 2.55))
    left = fig.add_axes([.098, .226, .420, .610])
    right = fig.add_axes([.645, .226, .335, .610])
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid, lw=.65)
        ax.tick_params(length=0, pad=4)
        for edge in ax.spines.values():
            edge.set_visible(False)

    fig.text(.098, .908, r"Energy ordering at $\epsilon=0.01$", size=10, weight="bold")
    fig.text(.645, .908, "Rescaled inner crossing", size=10, weight="bold")
    inner, outer = map(float, rows[-1][1:3])
    points = sorted([(float(z), float(diff*10**6)) for z, _, _, diff in launches]
                    + [(inner, 0.), (outer, 0.)])
    x, y = np.array(points).T
    left.axhline(0, lw=.75, color=muted)
    for color, mask in ((positive, y >= 0), (negative, y <= 0)):
        left.fill_between(x, 0, y, where=mask, color=color, alpha=.12, lw=0)
        left.plot(x, np.where(mask, y, np.nan), color=color, lw=1.8)
    left.scatter([inner, outer], [0, 0], s=17, c=ink, zorder=3)
    left.text(inner+.012, -.46, f"{inner:.4f}", size=8.2)
    left.text(outer+.012, .31, f"{outer:.4f}", size=8.2)
    left.set(xlim=(1.04, 1.55), ylim=(-2.85, 2.03), xticks=np.arange(1.1, 1.51, .1),
             yticks=[-2,-1,0,1,2], xlabel=r"Launch radius  $z$",
             ylabel=r"$10^6\,(\mathcal{T}_+-\mathcal{T}_-)$")

    # The open dot is the independent prediction. Avoid drawing several
    # tiny-amplitude points on top of it. All values are in the CSV.
    g = [float(mp.sqrt(row[0])) for row in rows[3:]]
    ratios = [float(row[3]) for row in rows[3:]]
    right.axhline(float(slope), color=muted, linestyle=(0, (3, 3)), lw=.85)
    right.plot(g, ratios, color=positive, marker="o", ms=3.8, lw=1.45,
               markeredgecolor="white", markeredgewidth=.45)
    right.scatter([0], [float(slope)], s=20, color="white", edgecolor=ink, lw=1.1, zorder=4)
    right.text(.100, float(slope)+.014, f"Limit  {float(slope):.4f}", color=muted,
               size=8.3, ha="right")
    right.set(xlim=(-.002, .102), ylim=(.397, .68), xticks=np.arange(0,.101,.02),
              yticks=[.4,.5,.6], xlabel=r"$\sqrt{\epsilon}$",
              ylabel=r"$(z_{\rm in}-1)/\sqrt{\epsilon}$")
    dest = ROOT / "figures" / "recapture_energy.pdf"
    dest.parent.mkdir(exist_ok=True)
    stamp = datetime(2026, 12, 28, tzinfo=timezone.utc)
    fig.savefig(dest, metadata={"CreationDate": stamp, "ModDate": stamp,
                "Creator": "recapture_energy.py", "Title": "Two reversals in shell energy"})
    plt.close(fig)
    print("Wrote figures/recapture_energy.pdf")


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O to run all checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save', action='store_true', help='Save the table and vector figure.')
    args = parser.parse_args()
    mp.dps = DIGITS
    b, pair = matched_pair()
    boxes = checked_pair(b)
    delta_b, integral = coefficients(pair)
    slope = mp.sqrt(delta_b/integral)
    outer_limit = vacuum_root(pair)
    print("T=1, w=1/3, mu=1/2, a_minus=1/12")
    for label, x in zip(("a_plus", "L", "B", "I", "sqrt(B/I)", "a_0"),
                        (b, exp_moment(pair[0]), delta_b, integral, slope, outer_limit)):
        print(label, mp.nstr(x, 29))
    rows = [crossing_pair(g, pair, slope, outer_limit) for g in
            [mp.mpf('1e-6'), mp.mpf('1e-5'), mp.mpf('1e-4'), mp.mpf('1e-3')] +
            [mp.mpf(n)/100 for n in range(1, 11)]]
    for eps, zin, zout, c in rows:
        print(*(mp.nstr(x, 13) for x in (eps, zin, zout, c)))
        assert abs(c-slope) < 4*mp.sqrt(eps)
        assert abs(zout-1-outer_limit) < 5*eps
    certify(Box(1)/2500, rows[5], [Box(n)/1000 for n in (1006, 1080, 1500)], pair, boxes)
    certify(Box(1)/100, rows[-1], [Box(n)/100 for n in (105, 115, 150)], pair, boxes)
    if args.save:
        launches = []
        for n in range(208, 311):
            z = mp.mpf(n)/200
            x, y = (solve(z, rows[-1][0], pulse)[0] for pulse in pair)
            launches.append((z, x, y, y-x))
        save(rows, launches, slope, outer_limit)
        with TemporaryDirectory(prefix='shell-energy-') as cache:
            os.environ.setdefault('MPLCONFIGDIR', cache)
            os.environ.setdefault('XDG_CACHE_HOME', cache)
            plot(rows, launches, slope)


if __name__ == '__main__':
    main()
