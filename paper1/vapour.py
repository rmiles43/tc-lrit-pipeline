"""Paper I appendix: what the charge is before it condenses. Open-plate (dilute) branch from the exact transfer matrix
(a0/tm.py, strips W wide); per element lnZ_o = 2 f_open (closed branch per element = 6 ln(D/3) = 2 x 3 ln(D/3))."""
import numpy as np, sys
sys.argv=['tm']; exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'../paper3/a0/tm.py')).read().split('if __name__')[0])
W=int(__import__('os').environ.get('W','5'))
def lnZo(D): return 2*f_open(W,D/3)
e=np.e
for mu in (2/e,0.60):
    print(f"\nmu={mu:.3f}  (droplet energy per charge, bulk: D_s M; {'8.155' if mu>0.7 else '17.81'})")
    print("  D     lnZo    n_o=mu-lnZo'   rho_o      eps_o=rho/n   c_s2")
    for D in (0.3,0.5,1.0,1.5,2.0,2.5,3.0,3.5,3.7):
        h=1e-4; f=lnZo(D); f1=(lnZo(D+h)-lnZo(D-h))/(2*h); f2=(lnZo(D+h)-2*f+lnZo(D-h))/h**2
        n=mu-f1; rho=f-D*f1; PD=n; PDD=-f2; cs=PD/(D*PDD) if PDD!=0 else np.nan
        print(f"  {D:4.2f}  {f:6.3f}   {n:+8.4f}     {rho:+8.4f}   {rho/n if n>0 else float('nan'):9.3f}   {cs:+8.3f}")
