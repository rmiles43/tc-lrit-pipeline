"""Paper I, Sections 6 and 8: sigma/m against the transfer scale Lambda_T, and the scales the text quotes
(rebuilt 2026-12-06).

Gamma_T = T^7/Lambda_T^6 (O_L, n = 3) equals H at T_D. The transfer is in equilibrium at formation only if
Gamma_T(T_f) > H(T_f): Lambda_T < Lambda_T(T_D = T_f). Below T_D = 15 GeV the self-consistent ratio fails (washout).
Prints sigma/m on a Lambda_T grid, the equilibrium bound, the washout scale, the plateau's Lambda_T range and the
Lambda_T below which sigma/m < 0.05 (the falsification statement of Section 8).
Check: Lambda_T(T_D) inverted by root-finding reproduces T_D.
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.optimize import brentq
import crossover as C, params as P
TD_of_L=lambda L: brentq(lambda T: C.LamT(T)-L*1e3,1,1e4)
if __name__=='__main__':
    print(f"equilibrium bound: Lambda_T < {C.LamT(P.TF)/1e3:.1f} TeV (T_D = T_f = {P.TF:.0f} GeV); washout at T_D = 15 GeV: {C.LamT(15)/1e3:.1f} TeV")
    print(f"plateau (T_D >= 160 GeV): Lambda_T = {C.LamT(160)/1e3:.0f}-{C.LamT(P.TF)/1e3:.0f} TeV; sphaleron freeze-out: {C.LamT(C.TSTAR)/1e3:.1f} TeV")
    for L in (10,20,30,40,50,55,60,65,80,100,132):
        T=TD_of_L(L); print(f"  Lambda_T = {L:4d} TeV: T_D = {T:6.1f} GeV, sigma/m = {C.sm(C.selfcons(T)[1]):.4f}   (check Lambda(T_D) = {C.LamT(T)/1e3:.2f})")
    T05=brentq(lambda T: C.sm(C.selfcons(T)[1])-0.05,100,160,xtol=0.05)
    print(f"sigma/m < 0.05 for T_D < {T05:.0f} GeV, i.e. Lambda_T < {C.LamT(T05)/1e3:.0f} TeV")
