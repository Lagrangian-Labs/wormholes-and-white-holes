"""Exact comparisons for the four concyclic examples."""
from fractions import Fraction as R
if not __debug__:raise RuntimeError("Assertions are required.")
if __name__=="__main__":
    for h,e in [(R(379,1000),R(7,100)),(R(355,1000),R(6,100)),(R(354,1000),R(6,100)),(R(335,1000),R(5,100))]:
        p=((1-e)/(1+e))**4*h
        assert p/(p+1-h)>{379:R(258,1000),355:R(253,1000),354:R(253,1000),335:R(252,1000)}[int(1000*h)]
        print('concyclic estimate', h,e,p/(p+1-h))
    print('All rational comparisons passed.')
