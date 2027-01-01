# A monotone family of capacities between area and conformal modulus

Dhruvik Patel · Lagrangian Labs · 1 January 2027 (UTC)

[Read the paper](../../../papers/Capacity-and-exponent.pdf) · [Open the LaTeX source](../source/manuscript.tex) · [Build instructions](../../README.md)

## How much energy can a jump contain?

[Proposition 16](../source/manuscript.tex#L3116) concerns the open plateaus $P$ of a weak inverse mean curvature flow. The quantity measured on them is the normalized $p$-energy of a potential,

$$
\mathcal E_p(P)=\frac{1}{4\pi}\int_P |\nabla V_p|^p\,dV.
$$

Here $V_p$ is the unit-flux potential in §11.2. Under the hypotheses there, with first Betti number zero, fix **one exponent** $1<p\leq 3$, the least separating area $4\pi r^2$, charge $0\leq Q<r$ and positive deficit $\Gamma_p$. The deficit is $D_p-D_*$ below three and $2\log(\xi_*/\xi)$ at three. Every value between zero and the deficit is attainable. A jump at positive flow time forces strict inequality. An initial jump can attain the upper endpoint.

![Two radial bridges with critical deficit 3.20. The initial jump contains 3.20 units of energy and the two later jumps together contain 1.10.](figures/jump-profiles.svg)

Both examples have $p=3$, $r=1$, $Q=0.65$ and $\Gamma_3=3.20$. The curve shows the area radius. A dot marks the chosen minimal sphere and shading marks where the **flow time** is constant. In the left panel the radius varies inside the initial jump. In the right panel the two cylinders have the same positive flow label, approximately 0.09517. The horizontal coordinate $t$ is centered at the reflection plane in both panels. At this exponent the energy equals the total width of the shaded intervals in $t$.

The [501 samples](data/jump-profiles.csv) give $t$, the two radii and two indicators of membership in the open jump regions. The plot uses the analytic interval boundaries. The energies are computed from those boundaries, independently of the sample spacing.

## Replay

Keep the sibling source directory for its bundled fonts. Use Python 3.12 with assertions enabled and a fresh output path. From this directory run

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B replay.py run-01
~~~

The [replay script](replay.py) runs all seven programs, writes new logs, a CSV and a vector figure under the chosen path and reports byte differences from the reference files. Failed assertions and missing outputs cause a nonzero exit. For just the sample table, use `python -B code/figure_geometry.py --csv`. The reference environment used Python 3.12.14 on Linux with the [pinned dependencies](requirements.txt). Floating-point rounding and graphics output can vary across platforms. Run `sha256sum -c SHA256SUMS` here to check the supplied files.

## What the programs check

| Program | Scope | Reference output |
|:---|:---|:---|
| [range_checks.py](code/range_checks.py) | Proposition 16. Tune the tail by quadrature and root finding, then integrate the radius and both loss terms with a separate ODE. Also check initial jumps that saturate the bound. | [Log](logs/range_checks.log) |
| [figure_geometry.py](code/figure_geometry.py) | Construct both illustrated critical profiles by smooth transitions to model ends. | [Log](logs/figure_geometry.log) |
| [charged_checks.py](code/charged_checks.py) | Check curvature, the integrating factor and the reference identities symbolically. Compare 60 reference resistances, 12 logarithmic balances and 12 examples at fixed data. | [Log](logs/charged_checks.log) |
| [profile_checks.py](code/profile_checks.py) | Corollary 6. Check the concavity transformation and tangent constants, then compare radial slopes with difference quotients. | [Log](logs/profile_checks.log) |
| [endpoint_checks.py](code/endpoint_checks.py) | Check algebra in Lemma 4, the angular expansion at the critical exponent and radial examples. | [Log](logs/endpoint_checks.log) |
| [geometric_identities.py](code/geometric_identities.py) | Differentiate the normalized capacity length symbolically and verify the entropy coefficients. | [Log](logs/geometric_identities.log) |
| [independent_checks.py](code/independent_checks.py) | Test radial Reissner–Nordström capacities, the neutral limit, the harmonic value and the critical slope. | [Log](logs/independent_checks.log) |

For the range test, $\Gamma_p=2$ and $p$ runs over $1.4,2,2.8,3$. At each exponent the pairs $(Q/r,r)$ are $(0,1)$, $(0.65,1)$ and $(0.97,1.4)$. Each pair uses target energies $0,0.5,1.5,1.95$ and a separate initial-jump model of energy $2$. The initial model repeats across the four targets in the log, giving 48 tests below the bound and 12 distinct tests at the bound. The largest absolute residual in the numerical two-term balance was $1.251\times10^{-12}$.

Symbolic checks verify the indicated identities. Numerical examples use floating-point arithmetic without interval enclosures. The proof of the full range and strictness for general weak flows is in [§11.2, pages 34–37](../../../papers/Capacity-and-exponent.pdf#page=34).
