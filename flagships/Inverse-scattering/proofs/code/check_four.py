"""Check the 12 fitted leading power ratios in the four-mode example.

Run python3 code/check_four.py [path/to/four_parameters.csv] with mpmath installed.
The default file is a copy of research/data/four_parameters.csv one level above
this script. Only eta and the four fitted coefficients are read. This is
a numerical check of stored parameters. No root finding is performed.

For W = t f + c g, write the right Jost function as exp(-nu y) m(y).
Taylor propagation integrates m'' = 2 nu m' + W m from right to left.
Evenness gives a(i nu) = m(0)[m(0) - m'(0)/nu] by the Wronskian.
The power ratio to ERN is exp(2 eta nu)/a(i nu)^2 for either field.
The Maxwell Darboux factor cancels between numerator and denominator.
"""
import csv
from pathlib import Path
import sys
import mpmath
from mpmath import mp


def basis_steps(order):
    """Taylor coefficients of f, g on fractional steps inside the bump."""
    def bump(y):
        return mp.exp(1 - 1/(1 - (y/3)**2)) if y < 3 else mp.zero

    area = 2 * mp.quad(bump, [0, 1, 2, 3])
    variance = 2 * mp.quad(lambda y: bump(y)*y*y, [0, 1, 2, 3]) / area
    # On the omitted interval [2.98, 3], the unnormalized bump is below
    # 5.8e-33. Starting inside avoids the essential singularity at y = 3.
    y = mp.mpf('2.98')
    while y > 0:
        step = -min(y, (3-y)/6, mp.mpf('.16'))
        p = [1 - y*y/9, -2*y/9, -mp.mpf(1)/9]
        reciprocal = [1/p[0]]
        g = [mp.exp(1 - reciprocal[0])/area]
        for n in range(1, order+1):
            rec = p[1]*reciprocal[n-1]
            if n >= 2:
                rec += p[2]*reciprocal[n-2]
            reciprocal.append(-rec/p[0])
            g.append(-sum(j*reciprocal[j]*g[n-j] for j in range(1,n+1))/n)
        f = [(variance-y*y)*g[j] - (2*y*g[j-1] if j else 0)
             - (g[j-2] if j > 1 else 0) for j in range(order+1)]
        yield step, f, g
        y += step


def power_residual(steps, t, c, nu, eta):
    u, v = mp.mpf(1), mp.mpf(0)
    for step, f, g in steps:
        W = [t*fi+c*gi for fi, gi in zip(f, g)]
        q = [u, v]
        for n in range(len(W)):
            forcing = sum(q[j]*W[n-j] for j in range(n+1))
            q.append((2*nu*(n+1)*q[n+1]+forcing)/((n+2)*(n+1)))
        u = mp.polyval(q[::-1], step)
        v = mp.polyval([j*q[j] for j in range(len(q)-1,0,-1)], step)
    return mp.exp(2*eta*nu)/(u*(u-v/nu))**2 - 1


def main(path):
    mp.dps = 38
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    print(f"Input {path.name}, mpmath {mpmath.__version__}, {mp.dps} decimal digits")
    print("Residual = limiting transmitted-power ratio minus one")
    print("eta     field     ell   W degree 29          W degree 40")
    grids = [list(basis_steps(n)) for n in (29, 40)]
    errors, changes = [], []
    for row in rows:
        eta = mp.mpf(row['eta'])
        for prefix, label, orders in [('sc','scalar',(0,1)), ('em','Maxwell',(1,2))]:
            t, c = [mp.mpf(row[prefix+suffix]) for suffix in ('_t','_c')]
            for ell in orders:
                a, b = [power_residual(grid, t, c, ell + .5, eta) for grid in grids]
                print(f"{row['eta']:7} {label:9} {ell}     {mp.nstr(a,13):21} {mp.nstr(b,13)}")
                errors.append(abs(b))
                changes.append(abs(b-a))
    print(f"{len(errors)} matches checked")
    print("Maximum absolute residual at degree 40", mp.nstr(max(errors),14))
    print("Maximum change between Taylor degrees", mp.nstr(max(changes),10))
    print("Numerical convergence check only. No interval enclosure or finite-frequency accuracy is implied.")
    if len(errors) != 12 or max(errors) >= mp.mpf('5e-14') or max(changes) >= mp.mpf('1e-22'):
        raise SystemExit("Table check failed")


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]/'data'/'four_parameters.csv')
