"""Paper I, Section 7: one-sided limits quoted with two quantiles (rebuilt 2026-12-06).

A limit quoted at 68% and 95% fixes a one-sided likelihood -2 ln L = 2 (s/s0)^beta, whose normalized CDF is
gammainc(1/beta, (s/s0)^beta). gen_params(q68, q95) solves for (s0, beta). Used for Jee, Park & Lee 2026
(< 0.22 at 68%, < 0.63 at 95%) in the baseline and for Harvey et al. 2019 (< 0.12, < 0.39) as a variant.
"""
import numpy as np
from scipy.special import gammainc
from scipy.optimize import brentq

def gen_params(q68,q95):
    def cdf(s,s0,b): return gammainc(1/b,(s/s0)**b)
    def s0_for(b): return brentq(lambda s0: cdf(q68,s0,b)-0.68,1e-6,10*q68)
    b=brentq(lambda b: cdf(q95,s0_for(b),b)-0.95,0.2,5.0)
    return s0_for(b),b

S0,BETA=gen_params(0.22,0.63)          # Jee, Park & Lee 2026

if __name__=='__main__':
    for lab,(a,b) in (("Jee, Park & Lee 2026",(0.22,0.63)),("Harvey et al. 2019",(0.12,0.39))):
        s0,be=gen_params(a,b)
        print(f"{lab}: s0 = {s0:.4f}, beta = {be:.3f}; CDF({a}) = {gammainc(1/be,(a/s0)**be):.3f}, CDF({b}) = {gammainc(1/be,(b/s0)**be):.3f}")
