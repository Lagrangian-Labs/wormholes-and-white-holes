# Numerical supplement for the transparent shell

## Independent replay, certified amplitudes and data

From the proofs directory, run python3 code/recapture_energy.py --save with the versions in requirements.txt, or use replay.py in a fresh output directory. The script writes a diagnostic figure and the table data/recapture_energy.csv. The manuscript uses the corresponding typeset figure. The table contains both roots at fourteen amplitudes and the launch sweep at ε = 0.01.

Use \(T=1,w=1/3,\mu=1/2,a_-=1/12\). The density \(P_-\) is three on \([0,1/12]\cup[19/36,7/9]\). The reflected \(P_+\) has \(a_+=0.09742369675344574381\ldots\), fixed by exact exponential moment equality with \(L=0.63133258943876941736\ldots\). These are the discontinuous extremizers of the threshold problem, different from the paper's six-unit pair. They have interior moments. Both shells escape at every listed launch since \(z>1+\epsilon\). The table entries for \(\mathcal T_+-\mathcal T_-\) below are rounded representatives of integer interval bounds.

| \(\epsilon\) | \(z\) | \(\mathcal T_+-\mathcal T_-\) |
|---:|---:|---:|
| 0.0004 | 1.006 | \(-2.91003662499\cdot10^{-8}\) |
| 0.0004 | 1.080 | \(+1.35243476110\cdot10^{-7}\) |
| 0.0004 | 1.500 | \(-4.95665614506\cdot10^{-8}\) |
| 0.01 | 1.050 | \(-1.34029813055\cdot10^{-6}\) |
| 0.01 | 1.150 | \(+1.62967031412\cdot10^{-6}\) |
| 0.01 | 1.500 | \(-1.41440035233\cdot10^{-6}\) |

At \(\epsilon=0.0004\) the middle and final launches meet the paper's respective sufficient regimes. At 1% accretion the middle launch goes well beyond the sufficient negative-curvature regime. The signs establish reversal for this specific pair there. The same six signs persist under sufficiently close smooth approximations with moment constraints and a common peak by continuity. They do not certify the bracket decimals for smoothed versions.

| \(\epsilon\) | First certified sign-changing interval | Second certified sign-changing interval |
|---:|---:|---:|
| 0.0004 | [1.0090493368043553204554, 1.0090493368043553204556] | [1.3523498712809681510657, 1.3523498712809681510659] |
| 0.01 | [1.0656978230848858927441, 1.0656978230848858927443] | [1.3169570904742715670406, 1.3169570904742715670408] |

These are existence brackets from opposite signs. They certify at least two reversals at each specified amplitude. The companion program `code/recapture_count.py` certifies that the two reported crossings exhaust the interval for each listed amplitude. The narrow-bracket checks here alone do not exclude extra crossings.

### Why the interval tests work

On a segment of constant \(c=m'=\epsilon\rho\), change the independent variable by \(du=ds/R\), resetting \(u=0\) at the segment's start. Then \(R_u=R-m\), \(m_u=cR\). Let
\[
 p=(1+\sqrt{1-4c})/2,\quad q=1-p,\quad
 A=(pR_0-m_0)/(p-q),\quad C=(m_0-qR_0)/(p-q).
\]
All rates here have \(4c<1\). The exit clock value \(u\) solves
\[
 R(u)=A e^{pu}+C e^{qu},\qquad
 L_{\rm seg}= A\frac{e^{pu}-1}{p}+C\frac{e^{qu}-1}{q}.
\]
Use the continuous limit in a gap \(q=0\). The duration is strictly increasing as the code certifies \(A,C>0\) on the tested boxes. The endpoint transmission is \(D(T)e^{-\sum u}/(z-1)\). This method needs no quadrature of a small difference of losses.

The 84-digit solver proposes brackets. The independent integer arithmetic checks the exponential moment at both ends of the bracket for \(a_+\), checks the clock equation at both ends of every segment bracket for every propagated starting box, then evaluates the final transmission difference. It uses denominator \(10^{80}\), integer floor and ceiling operations, integer square root and degree-82 Taylor enclosures for \(e^x\). For \(|x|\le2\) the error is at most \(8\cdot2^{83}/83!<10^{-80}\). The bracket centres need no accuracy hypothesis. The sign tests reject any inconclusive interval.

A separate DOP853 integration at all six fixed launches evolves both radial null trajectories and affine speeds \(A_\pm=ds_\pm/d\lambda\) on common exterior time \(s=s_+\). It evolves the inner mass by \(m_-'=c A_+/A_-\), starting at zero, and measures \(m_+(T)-m_-(T)\) directly in units of \(M\). It uses neither the final exponential nor the shape derivative. The radii and radial velocities agree across the shell and the final energies agree with the transfer evaluation to within \(2\cdot10^{-13}\).

### Independent asymptotic constants

By Fubini and the two matched moments, \(I=\Delta\mathbb E[e^S]/2\). The script computes \(B\) from the double-moment formula for \(b_P\), bypassing \(J\). The resulting values are
\[
 B=0.00196848717272661018\ldots,\quad
 I=0.01128798794841603460\ldots,\quad
 \sqrt{B/I}=0.417597630760558628\ldots .
\]
At fixed \(a>0\) the first-order loss in vacuum is \(\int \rho/d_0\). On each constant-density segment a primitive for \(1/d_0\) is \(\log d_0-1/d_0\). Equating these losses independently yields \(a_0=0.35365308597334959645\ldots\). At \(\epsilon=10^{-12}\) the numerical inner ratio is 0.417599279894. The sweep is consistent with both predicted correction orders. The 1% ratio is still 0.656978230849, so the leading small-amplitude asymptote by itself would be inaccurate there.
