"""Exploratory inverse fit of eight prescribed projective directions.

The search uses a truncated scaled expansion. The final check uses a separate
integration of the unexpanded physical metric from directions_scale.py.
High windings and extreme proximity to the critical impact are intentional.
No floating-point output from this script enters any analytic proof.
"""
import mpmath as mp
from directions_scale import physical

mp.mp.dps = 105
f = mp.mpf
eps = f('1e-28')
rays = [f(a)/100 for a in (12,23,38,56,71,86,96,100)]
grid = 2*mp.pi*eps
zero = f(0)
one = f(1)
quarter = f('0.25')


def moment(p,x,O,S):
    return sum(x**(f('.5')-p)*mp.betainc(f('.5'),p-f('.5'),0,1-x/a)
               for a in (O,S))


def leading():
    row=[]
    O,S=one,f(2)
    for r in rays[:-1]:
        x=O-r*r
        p=3*quarter
        o=O**(-p)/mp.sqrt(O-x)
        s=S**(-p)/mp.sqrt(S-x)
        fx=(-moment(p,x,O,S)/4-O*o-S*s)/x
        row.append([-2*r**j*fx for j in (1,2,3)]+[fx+o,s,-moment(5*quarter,x,O,S)/2])
    matrix=mp.matrix([[a-b for a,b in zip(v,row[0])] for v in row[1:]])
    return matrix**-1


def xc(target,params):
    a,b,c,O,S,beta=params
    r=(target+a+b*target)/(1-c*target)
    return O-r*r


def trial(target,params,alpha,n):
    x=xc(target,params)
    assert x>0
    O,S,beta=params[3],params[4],params[5]
    v=sum(mp.binomial(-f('.5'),j)*beta**j*moment(3*quarter+f('.5')*j,x,O,S)
          for j in range(n+1))
    return v+eps**2*(5*alpha-2)/(32*alpha**2)*moment(quarter,x,O,S)


def differences(params,alpha):
    vals=[trial(target,params,alpha,3) for target in rays[:-1]]
    return mp.matrix([w-vals[0] for w in vals[1:]])


def solve():
    inv=leading()
    base=mp.matrix([zero,zero,zero,one+5*eps,f(2),eps*10000])
    alpha=f('.65')
    delta=differences(base,alpha)
    levels=mp.matrix([mp.nint(v/grid) for v in delta])
    # Use the last integer displacement to place x_8 close to eps.
    corr=inv*(grid*levels-delta)
    rate=mp.mpf((mp.matrix([[-2,-2,-2,1,0,0]])*inv)[0,5])
    levels[5]+=mp.nint((eps-xc(rays[-1],base+corr))/(rate*grid))

    def firstseven(a):
        params=base.copy()
        for _ in range(5):
            params+=inv*(grid*levels-differences(params,a))
        assert params[5]>0 and xc(rays[-1],params)>0
        return params
    def eighth(a):
        params=firstseven(a)
        return (trial(rays[-1],params,a,6)-trial(rays[0],params,a,3))/grid
    initial=eighth(alpha)
    last=mp.nint(initial)
    print('initial alpha',mp.nstr(alpha,8),'last offset in turns',mp.nstr(initial-last,12))
    f0,f1=f('.625'),f('.675')
    print('last offset at bracket',mp.nstr(eighth(f0)-last,12),mp.nstr(eighth(f1)-last,12))
    root=mp.findroot(lambda a:eighth(a)-last,(f0,f1),solver='secant',tol=f('1e-28'),verify=False)
    assert f0<root<f1
    params=firstseven(root)
    print('charge alpha',mp.nstr(root,28),'scaled beta',mp.nstr(params[5],15))
    print('critical eighth x / epsilon',mp.nstr(xc(rays[-1],params)/eps,15))
    print('parameters before exact check')
    for name,v in zip(('translation','slope change','denominator change','O','S','beta','alpha'),[*params,root],strict=True):
        print(name,mp.nstr(v,90))
    integers=[int(n) for n in levels]+[int(last)]
    print('orders relative to first',integers)
    for n in (160,240,320):
        nodes,weights=mp.gauss_quadrature(n,"legendre")
        quad=[((s+1)/2,w/2) for s,w in zip(nodes,weights)]
        vals=physical(eps,[*params,root],quad,rays)
        diffs=[w/eps-2*mp.pi*k for k,w in zip(integers,vals,strict=True)]
        print('exact-integrand nodes',n,'residuals in radians')
        print([mp.nstr(d,7) for d in diffs],flush=True)


if __name__=='__main__':
    solve()

