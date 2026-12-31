#!/usr/bin/env python3
"""Integer certificate for the matched smooth-pulse pair in the recapture paper.

Run with Python 3.9+ and assertions enabled. --save writes data/recapture.csv.
Only the standard library is required.
The Euler solver is used only on the two piecewise-linear *mass* profiles.
Smoothing, exact moment matching and coupling errors are bounded analytically.
"""
import argparse
import csv
from fractions import Fraction as Q
from math import lcm
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

T = 6
EPS = Q(1, 10)
ETA = MIX = Q(1, 10_000)
N = 100_000                     # steps per dimensionless time unit
D = 10**14                      # fixed-point denominator


def blocks(a, reflect=False):
    """Two intervals, length two in total, density 1/2, mean three."""
    gap = 4 / (2 - a)
    left = [(Q(0), a), (a + gap, 2 + gap)]
    seq = [(T - y, T - x) for x, y in left[::-1]] if reflect else left
    assert all(0 <= x < y <= T for x, y in seq)
    assert seq[0][1] < seq[1][0]
    assert sum(y - x for x, y in seq) == 2
    assert sum(y**2 - x**2 for x, y in seq) == 12
    return seq


def expminus(x):
    """Taylor with sign of Lagrange remainder at x>=0, orders 49 and 48."""
    x = Q(x)
    assert 0 <= x <= T
    total = term = Q(1)
    for j in range(1, 49):
        term *= -x / j
        total += term
    return total - term * x/49, total


def laplace(seq):
    lo = hi = Q(0)
    for a, b in seq:
        al, ah = expminus(a)
        bl, bh = expminus(b)
        lo += al - bh
        hi += ah - bl
    return lo / 2, hi / 2


def horizon(seq):
    """Return bounds on h(0), where h'=1-(1+F/10)/h and h(6)=1.1.

    Explicit Euler in reverse time. Exact h lies in [1,1.1], h' in
    [0,.1] and |h''|<=.1 a.e. (see note). The single-step map before
    rounding is nonexpanding on [1,infinity). Rounding costs at most 1/D.
    """
    assert D % N == 0 and D % 10 == 0 and EPS == Q(1, 10)
    K = lcm(N, *(x.denominator for ab in seq for x in ab))
    (a, b), (c, d) = [(int(K*x), int(K*y)) for x, y in seq]
    value = 11 * D // 10
    for j in range(T*N, 0, -1):
        t = j * (K // N)
        length = max(0, min(t, b)-a) + max(0, min(t, d)-c)
        # At s=j/N the ratio m/M is (20K + length)/(20K).
        value = max(D, value - D//N
                    + (D*D * (20*K + length)) // (20*K * N * value))
    err = Q(T, 20*N) + Q(T*N, D)
    return Q(value, D) - err, Q(value, D) + err


def enlarge(bounds, pad):
    return bounds[0] - pad, bounds[1] + pad


def outward_pair(bounds):
    scale = 10**9
    def fmt(num):
        assert num >= 0
        return f"{num//scale}.{num%scale:09d}"
    return fmt((bounds[0]*scale)//1), fmt(-((-bounds[1]*scale)//1))


def outward(bounds):
    return "[" + ", ".join(outward_pair(bounds)) + "]"


def certificate():
    if not __debug__:
        raise RuntimeError("Run without -O to execute the certificate.")
    left = blocks(Q(1, 2))
    alo, ahi = Q(86600994, 10**8), Q(86600995, 10**8)
    right = blocks(alo, reflect=True)
    target = laplace(left)
    assert laplace(right)[1] < target[0] <= target[1] < laplace(blocks(ahi, True))[0]

    hleft = horizon(left)
    # For a in [0,1], |gap'| <= 4 and gap<=4. Coupling by the same
    # uniform point in [0,2] gives mean displacement <= 6*|delta a|.
    hright = enlarge(horizon(right), 6*EPS*(ahi-alo))
    # Mix in the same uniform law with probability MIX, then translate
    # by an independent smooth delay in [0,2 ETA]. h(0) is EPS-Lipschitz
    # for mean absolute time displacement (exact comparison identity).
    pad = EPS*(T*MIX + 2*ETA)
    sl, sr = enlarge(hleft, pad), enlarge(hright, pad)
    ray = Q(102188, 100000)
    assert sl[1] < ray < sr[0]
    # The smoothing delay is symmetric on [0, 2 ETA]. Bound its exponential
    # moment below by Jensen, above by the chord, then use independence.
    lo, hi = expminus(T)
    lmix = ((1 - MIX)*target[0] + MIX*(1-hi)/T,
            (1 - MIX)*target[1] + MIX*(1-lo)/T)
    smooth_laplace = (lmix[0]*expminus(ETA)[0],
                      lmix[1]*(1 + expminus(2*ETA)[1])/2)
    peak = (1 - MIX)/2 + MIX/T
    assert 0 < 2*ETA < Q(1, 2) < alo < ahi < 1 and 0 < MIX < 1
    return {
        "a": ((Q(1, 2), Q(1, 2)), (alo, ahi)),
        "laplace": target, "smooth_laplace": smooth_laplace,
        "h": (hleft, hright), "smooth_h": (sl, sr),
        "peak": peak, "z": ray,
    }


def save_csv(results):
    dest = ROOT / "data" / "recapture.csv"
    dest.parent.mkdir(exist_ok=True)
    with dest.open("w", newline="", encoding="utf8") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["pulse", "a_lo", "a_hi", "epsilon", "T_base", "w_base",
                        "mu_base", "L_base_lo", "L_base_hi", "h_base_lo",
                        "h_base_hi", "uniform_fraction", "eta", "T_smooth",
                        "mu_smooth", "peak_density_smooth", "L_smooth_lo",
                        "L_smooth_hi", "h_smooth_lo", "h_smooth_hi",
                        "launch_z", "outcome"])
        for i, name in enumerate(["A", "B"]):
            left, right = results["smooth_h"][i]
            assert right < results["z"] or results["z"] < left
            table.writerow([name, *outward_pair(results["a"][i]), EPS, T, 2, 3,
                            *outward_pair(results["laplace"]),
                            *outward_pair(results["h"][i]), MIX, ETA, T+2*ETA,
                            3+ETA, results["peak"],
                            *outward_pair(results["smooth_laplace"]),
                            *outward_pair(results["smooth_h"][i]), results["z"],
                            "escape" if right < results["z"] else "recapture"])
    print("Wrote data/recapture.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="Also save interval data.")
    args = parser.parse_args()
    result = certificate()
    print("Reflected profile parameter  ", outward(result["a"][1]))
    print("Common original E exp(-S)    ", outward(result["laplace"]))
    print("Common smooth E exp(-S)      ", outward(result["smooth_laplace"]))
    print("Original thresholds A, B     ", *(outward(v) for v in result["h"]))
    print("Smooth thresholds A, B       ", *(outward(v) for v in result["smooth_h"]))
    print("Smooth common peak density   ", result["peak"])
    print("Launch radius / (2M)         ", result["z"], "escapes A, recaptured by B")
    if args.save:
        save_csv(result)


if __name__ == "__main__":
    main()
