"""Check selected identities in the capacity papers. No geometric theorem is assumed by the algebra."""
import sympy as S
if not __debug__: raise RuntimeError("Use Python with assertions enabled")
p,n=S.symbols("p n",positive=True)
a=(3-p)/(p-1)
L=S.Function("logI")
K=S.Function("logK")
logd=((p-1)*L(a)+K(p))/(3-p)
left=-(3-p)**2*S.diff(logd-S.log(n)/(3-p),p)
# Integrate log L_* with the normalized beta weight and use that
# entropy = log L - log K + (p-3) E_mu(log z) on each level.
right=S.log(n)+2*a*S.diff(L(a),p)/S.diff(a,p)-2*L(a)-K(p)+(p-3)*S.diff(K(p),p)
assert S.simplify(left-right)==0
print('Exponent derivative and beta normalization agree with the entropy identity.')
