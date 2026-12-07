"""Paper I, Figure 1: from postulates to observables (rebuilt 2026-12-06). Writes I_flow.png next to this script."""
import os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'I_flow.png')
B=[("Lattice count (P1, P2, P4)\nln Z = 6 ln(D/3)",0.17,0.80,'#e2eefb'),
   ("C1: ln Z is the pressure\nP = −M⁴[ln Z − μD]",0.50,0.80,'#e2eefb'),
   ("C4: attractor at the empty\nplate's pressure: μ = 2/e,\ndust at D₀ = 3e",0.83,0.80,'#e2eefb'),
   ("Complex scalar, dilute limit:\nm = D₀M, a·m = 59",0.83,0.47,'#dff5ee'),
   ("C2: transfer O_L, equilibrium\nthrough the crossover:\nn_c/n_b = 0.795 → m_c = 6.33 GeV",0.50,0.47,'#fde8dc'),
   ("Linear cosmology:\nas ΛCDM (Sections 4, F)",0.17,0.47,'#ececec'),
   ("σ/m ≤ 0.074 cm²/g;\nplateau 0.073 (Section 7)",0.50,0.13,'#fff3c4')]
f,ax=plt.subplots(figsize=(7.2,4.2)); ax.set_axis_off(); ax.set_xlim(0,1); ax.set_ylim(0.0,0.93)
for t,x,y,c in B:
    ax.add_patch(FancyBboxPatch((x-0.14,y-0.10),0.28,0.20,boxstyle='round,pad=0.01',fc=c,ec='#9a9a9a',lw=0.8))
    ax.text(x,y,t,ha='center',va='center',fontsize=7.6,color='#222')
def arr(x0,y0,x1,y1): ax.annotate('',(x1,y1),(x0,y0),arrowprops=dict(arrowstyle='-|>',color='#555',lw=1))
arr(0.31,0.80,0.36,0.80); arr(0.64,0.80,0.69,0.80); arr(0.83,0.69,0.83,0.58); arr(0.69,0.47,0.64,0.47)
arr(0.45,0.69,0.22,0.58); arr(0.80,0.36,0.62,0.24); arr(0.50,0.36,0.50,0.24)
f.tight_layout(); f.savefig(OUT,dpi=150); print('saved',OUT)
