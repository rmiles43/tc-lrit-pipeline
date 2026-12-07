"""Healthy AND causal band of the dilute open plate (mu = 2/e): P_D > 0, 0 < c_s^2 <= 1. Exact transfer matrix, strips W wide."""
import numpy as np, sys
exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'../paper3/a0/tm.py')).read().split('if __name__')[0])
from scipy.optimize import brentq
mu=2/np.e
for W in (4,5,6):
    L=lambda D:2*f_open(W,D/3)
    def cs2(D,h=1e-4):
        f=L(D); f1=(L(D+h)-L(D-h))/(2*h); f2=(L(D+h)-2*f+L(D-h))/h**2
        return (mu-f1)/(D*(-f2))
    lo=brentq(lambda D:mu-(L(D+1e-4)-L(D-1e-4))/2e-4,0.05,1.0)
    hi=brentq(lambda D:cs2(D)-1,lo+0.01,3.0)
    print(f"W={W}: P_D>0 above D={lo:.3f}; c_s^2 = 1 at D={hi:.3f}")
