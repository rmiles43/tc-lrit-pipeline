"""TC-LRIT II, Section 8: error budget of the switch epoch (Milky Way mass, Planck 2018 unless stated).
Each item is the shift in z_T, in Omega_Lambda(z_T) and in D_sw from the adopted calculation (Becker-Doring sum over
minimal-wall shapes, W = 9 coefficients across D, ln N = 244, P11 single-triangle D_H, Planck 2018).
Inputs: lnN.py (barrier), scan_W{9..13}_D2.2.pkl (strip widths), extra_walls_*.pkl (shapes above the minimum:
hc_extra.py, checked against brute-force enumeration with growth pruned at four walls above the minimum, n <= 15),
cosmo_sens.py (Omega_m)."""
import math, os, pickle, numpy as np
from scipy.optimize import brentq
H=os.path.dirname(os.path.abspath(__file__))
G={'__file__':os.path.join(H,'lnN.py')}; exec(open(os.path.join(H,'lnN.py')).read().split('print("1.')[0],G)
ns,wm,lg,coef,DH,Q1=G['ns'],G['wm'],G['lg'],G['coef'],G['DH'],G['Q1']
yinv=lambda y: brentq(lambda O: math.pi*(1-O)/math.sqrt(O)-y,0.05,0.9999)
def load(f):
    p=os.path.join(H,f); return pickle.load(open(p,'rb')) if os.path.exists(p) else {}
EX1={**load('extra_walls_121-139.pkl'),**load('extra_walls_146-150.pkl'),**load('extra_walls_ex1_more.pkl')}
EX2=load('extra_walls_ex2.pkl')
def B(D,da=0.0,db=0.0,dc=0.0,ex1=None,ex2=None,mode='bd',dF=None):
    a,b,c=coef(D); a+=da; b+=db; c+=dc
    F=a*wm-b*ns+c-lg
    for n,cnt in (ex1 or {}).items():
        k=n-1; g0=math.exp(lg[k]); g2=(ex2 or {}).get(n,0)
        F[k]-=math.log(1+cnt/g0*math.exp(-a)+g2/g0*math.exp(-2*a))
    if dF is not None: F=F+dF
    if mode=='max': return F.max()
    m=F.max(); return m+math.log(np.sum(np.exp(F-m)/wm))
def zT(target=244.0,**kw):
    D=brentq(lambda D: B(D,**kw)-target,1.5,2.6); return brentq(lambda z: DH(z)-D,-0.5,0.5),D
z0,D0=zT(); O0=yinv(Q1(D0)*D0)
rows=[]
def item(lab,z,D,note=''):
    rows.append((lab,z-z0,yinv(Q1(D)*D)-O0,D-D0,note))
print(f"Adopted: z_T = {z0:.4f}, D_sw = {D0:.4f}, Omega_L(z_T) = {O0:.4f}")
# 1. method: largest single term with continuum prefactors
z,D=zT(244.0-3.61+3.39,mode='max'); item('Rate sum: largest term + continuum prefactors',z,D)
# 2. P10 bookkeeping: exact target 244.27
z,D=zT(244.27); item('P10 target 244.27 (age, Becker-Doring holds Zeldovich and rim)',z,D)
# 3. strip width: coefficients at D = 2.2 for W = 9..13
def fit(f):
    o=np.array(pickle.load(open(f,'rb'))); n,w,Gv=o.T; m=n>=6
    A=np.vstack([w,-n,np.ones_like(n)]).T; p=np.linalg.lstsq(A[m],Gv[m],rcond=None)[0]; r=Gv[m]-A[m]@p
    return p,r,o
P9,_,_=fit(os.path.join(H,'scan_W9_D2.2.pkl'))
print("Strip width at D = 2.2 (a, b, c; rms residual; largest n):")
widest=None
for W in (9,10,11,12,13):
    f=os.path.join(H,f'scan_W{W}_D2.2.pkl')
    if not os.path.exists(f): continue
    p,r,o=fit(f); print(f"   W={W}: a={p[0]:.4f} b={p[1]:.5f} c={p[2]:+.3f} rms {r.std():.3f} max {abs(r).max():.3f} n<={int(o[:,0].max())}")
    widest=(W,p,o)
W,p,o=widest
z,D=zT(da=p[0]-P9[0],db=p[1]-P9[1],dc=p[2]-P9[2]); item(f'Strip width: W = {W} in place of W = 9 (difference at D = 2.2)',z,D)
f19=os.path.join(H,'scan_W12_D1.9.pkl')
if os.path.exists(f19):
    q9,_,_=fit(os.path.join(H,'scan_W9_D1.9.pkl')); q12,r12,_=fit(f19)
    print(f"   D=1.9: W=9 a={q9[0]:.4f} b={q9[1]:.5f} c={q9[2]:+.3f}; W=12 a={q12[0]:.4f} b={q12[1]:.5f} c={q12[2]:+.3f}")
    z,D=zT(da=q12[0]-q9[0],db=q12[1]-q9[1],dc=q12[2]-q9[2]); item('Strip width: W = 12 in place of W = 9 (difference at D = 1.9, next to the switch)',z,D)
# 4. fit residuals at the dominant (trough) sizes, widest strip
res={}
for n,w,Gv in o:
    if n in (121,130,139,150) and w==wm[int(n)-1]:
        res[int(n)]=Gv-(p[0]*w-p[1]*n+p[2])
dF=np.zeros(len(ns))
for n,r_ in res.items(): dF[n-1]=r_
print("   residuals at the trough sizes (raw G minus fit):",{k:round(v,3) for k,v in sorted(res.items())})
z,D=zT(dF=dF,da=p[0]-P9[0],db=p[1]-P9[1],dc=p[2]-P9[2]); item(f'Fit residuals at trough sizes (W = {W})',z,D,'relative to the W row')
rows[-1]=(rows[-1][0],z-zT(da=p[0]-P9[0],db=p[1]-P9[1],dc=p[2]-P9[2])[0],rows[-1][2],rows[-1][3],rows[-1][4])
# 5. shapes above the minimum
z,D=zT(ex1=EX1); item(f'Shapes one wall above the minimum (exact at n = {",".join(map(str,sorted(EX1)))})',z,D)
if EX2:
    z,D=zT(ex1=EX1,ex2=EX2); item(f'... plus two walls above (exact at n = {",".join(map(str,sorted(EX2)))})',z,D)
# 6. attempt count
for f,lab in ((10,'x10'),(0.1,'/10')):
    z,D=zT(244.0+math.log(f)); item(f'Attempt count N {lab}',z,D)
# 7. wall cost: shift the wall coefficient by the change in eps2
for de in (-0.1,0.1):
    z,D=zT(da=de); item(f'Wall cost eps2 {de:+.1f} nat',z,D)
# 8. Omega_m (Planck 1 sigma) at fixed Omega_L(z_T)
for dOm in (-0.0073,0.0073):
    Om=0.315+dOm; zz=((1-Om)/Om*(1-O0)/O0)**(1/3)-1
    rows.append((f'Omega_m {dOm:+.4f} (Planck 1 sigma)',zz-z0,0.0,0.0,'cosmology'))
print(f"\n{'Item':72s} {'dz_T':>8s} {'dOmega_L':>9s} {'dD_sw':>8s}")
for lab,dz,dO,dD,note in rows: print(f"{lab:72s} {dz:+8.4f} {dO:+9.4f} {dD:+8.4f} {note}")
th=[r for r in rows if r[4]!='cosmology' and not r[0].startswith('Attempt') and not r[0].startswith('Wall cost')]
print("\nNote: items are shifts from the adopted calculation, not independent errors; see Section 9 for the combination.")
