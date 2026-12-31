"""Generate reference positions for the offline calculator. Approximate."""
import mpmath as mp
mp.mp.dps=45
f = mp.mpf
vectors=[
    ('0.001','0.999','0.25',[0,1,2,3,4]),
    ('0.01','0.999','0.9',[1,6,7,8,12]),
    ('0.95','0.999','0.9',[0,8,9,10,14]),
    ('33/34','0.999','0.9',[0,8,9,10,14]),
    ('0.1','0','0.25',[0,1,2,3,4])]
guesses=[
    ['.000999','.000978','.000932','.000869','.000798'],
    ['.007542','.002474','.002061','.001736','.000949'],
    ['.30899','.004044','.003238','.002641','.001328'],
    ['.31','.004','.0032','.00265','.0013'],
    ['.06','.004','.00019','.000008','.00000035']]
for (ee,bb,dd,inds),qq in zip(vectors,guesses):
    e,b,d=map(f,[ee,bb,dd])
    p=(1-e)*mp.sqrt(1+2*e)
    orbit=ee=="33/34"
    print(ee,bb,dd,flush=True)
    for n,q in zip(inds,qq):
        def fun(x):
            q=mp.exp(x)
            z=1-q
            L2=(e-q)/z
            upper=mp.asinh(mp.sqrt(L2/q))
            def val(u):
                y=1-q*mp.sinh(u)**2
                v=mp.sqrt(q)*mp.cosh(u)
                weight=1+z*mp.sqrt(1+2*q)/34**f("1.5")/(z*z*y*y*(3-2*z*y)) if orbit else 1
                return weight*2*mp.sqrt(3)*v/mp.sqrt((1-b*z*z*y*y)*(3*(1+y)-2*z*(1+y+y*y)))
            return mp.quad(val,[0,upper])-mp.pi*(n+d)
        x=mp.log(f(q))
        x=mp.findroot(fun,(x,x-f('.0001')),tol=f('1e-34'))
        q=mp.exp(x)
        t=(1-q)*mp.sqrt(1+2*q)
        print(n,mp.nstr(q,18),mp.nstr(mp.asin(p/t)*180/mp.pi,22),flush=True)

