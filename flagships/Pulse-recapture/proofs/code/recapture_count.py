"""Certify the *complete* crossing count for the two example amplitudes.

Python's unbounded integers and Fraction provide all accept/reject decisions.
mpmath only proposes candidate time brackets. B_+ - B_- is regular at z=1.
See the paper for the holomorphic continuation and interpolation bounds.
Use --save for a replayable table of sign and derivative certificates.
"""
import argparse
import csv
from fractions import Fraction as Fr
from math import comb
import sympy as sp
from mpmath import mp
from recapture_energy import (ROOT, Box, D, DIGITS, matched_pair, checked_pair,
                              solve, enclose, sign)

N = 24
NB = 20
W = Fr(1, 2*NB)
RADIUS = Fr(1, 10)
ERR = 12*(W/RADIUS)**(N+1)
DERR = ERR*((N+1)/W+1/RADIUS)


def inverse():
    """Exact interpolation on [0,1] in the degree-N Bernstein basis."""
    H = sp.Matrix([[comb(N,j)*i**j*(N-i)**(N-j) for j in range(N+1)]
                   for i in range(N+1)])
    A = H.inv() * N**N
    assert A*H == N**N*sp.eye(N+1)
    return [[Fr(int(t.p),int(t.q)) for t in row] for row in A.tolist()]


def nodes(e, pair, boxes):
    assert 0 < e <= Fr(1,100)
    eps = Box(e.numerator)/e.denominator
    amp = mp.mpf(e.numerator)/e.denominator
    vals = []
    for i in range(NB*N+1):
        z = 1+Box(i)/(2*NB*N)
        zv = 1+mp.mpf(i)/(2*NB*N)
        rr = []
        for pulse, bounds in zip(pair, boxes, strict=True):
            _, clocks = solve(zv, amp, pulse, regular=True)
            rr.append(enclose(z, eps, bounds, clocks, regular=True))
        vals.append(rr[1]-rr[0])
    return vals


def bernstein(A, vals):
    """Every bound is a rational closed interval in physical B units."""
    co = []
    for row in A:
        lo = sum(c*(v.lo if c>=0 else v.hi) for v,c in zip(vals,row,strict=True))
        hi = sum(c*(v.hi if c>=0 else v.lo) for v,c in zip(vals,row,strict=True))
        assert hi>=lo
        co.append((lo/D,hi/D))
    return co


def split(co):
    """Exact de Casteljau subdivision including interval uncertainty."""
    left,right=[co[0]],[co[-1]]
    while len(co)>1:
        co=[((a+c)/2,(b+d)/2) for (a,b),(c,d) in zip(co,co[1:])]
        left.append(co[0])
        right.append(co[-1])
    return left,right[::-1]


def certify_block(coeff,x,w,rows,level=0):
    assert level<=20
    n=len(coeff)-1
    diff=[((c-b)*n/w,(d-a)*n/w) for (a,b),(c,d) in zip(coeff,coeff[1:])]
    for label,data,err in [('value',coeff,ERR),('derivative',diff,DERR)]:
        lo=min(a for a,_ in data)-err
        hi=max(b for _,b in data)+err
        if lo>0 or hi<0:
            s=1 if lo>0 else -1
            margin = lo if s==1 else -hi
            rows.append([x,x+w,label,s,margin])
            return
    l,r=split(coeff)
    certify_block(l,x,w/2,rows,level+1)
    certify_block(r,x+w/2,w/2,rows,level+1)


def main(save):
    mp.dps=DIGITS
    b,pair=matched_pair()
    boxes=checked_pair(b)
    A=inverse()
    table=[]
    for e in [Fr(1,2500),Fr(1,100)]:
        vals=nodes(e,pair,boxes)
        rows=[]
        for i in range(NB):
            co=bernstein(A,vals[i*N:(i+1)*N+1])
            certify_block(co,1+i*W,W,rows)
        assert rows[0][0]==1 and rows[-1][1]==Fr(3,2)
        assert all(a[1]==b[0] for a,b in zip(rows,rows[1:]))
        # A zero is possible only on a derivative-certified piece.
        # Coalesce adjacent derivative pieces with the same derivative sign.
        windows=[]
        for x,y,method,s,m in rows:
            assert m>0
            table.append([str(e),str(x),str(y),method,s,str(m)])
            if method=='derivative':
                if windows and windows[-1][1]==x and windows[-1][2]==s:
                    windows[-1][1]=y
                else:
                    windows.append([x,y,s])
        print("eps",e,"pieces",len(rows),"certified monotonicity windows",windows,flush=True)
        test=[(i,sign(v)) for i,v in enumerate(vals)]
        changes=[(i,a,c) for (i,a),(_,c) in zip(test,test[1:]) if a*c<0]
        assert len(changes)==2
        print("Changes on grid",changes,"minimum certificate margin",float(min(row[-1] for row in rows)))
        assert len(windows)==2 and windows[0][2]==1 and windows[1][2]==-1
        # Brackets in the escaping region can also be established without
        # the 22-decimal brackets from recapture_energy.py.
        assert 1+Fr(changes[0][0],2*NB*N) > 1+e
    print("Two distinct simple crossings at each amplitude on common escape.")
    if save:
        data=ROOT/"data"
        data.mkdir(exist_ok=True)
        with open(data/"recapture_count.csv","w",newline="",encoding="ascii") as f:
            wr=csv.writer(f,lineterminator="\n")
            wr.writerow(["epsilon","z_left","z_right","quantity","sign","lower_abs_bound"])
            wr.writerows(table)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save",action="store_true")
    main(p.parse_args().save)

