"""TC-LRIT II, Section 10 and Appendix C: field dwarfs and satellites at the adopted halo model (alpha = 2.4, scatter 0.6 dex in M* at
fixed M_peak, A fitted: 1e8), every dwarf's open domain ending at its Jacobi radius about the nearest giant.
Per galaxy: expected pred/obs (average over the halo-mass distribution), probability that the Jacobi radius lies inside
r_fill (survivors), expected survivor fraction (bounding.py method B; method A, the satellites' predict(), gives the dispersions; the two were checked against each other in bounding.py)."""
import os, sys, numpy as np
os.environ.setdefault('TCLRIT_WORK','/home/claude/work/pipeline/.work')
sys.argv=['x','2.4','9']
exec(open('/home/claude/work/pipeline/paper4/satellites/smhm_scatter.py').read().split("Lf=np.array")[0])
Bs=open(R+'/paper4/satellites/bounding.py').read()
exec(Bs[Bs.index('def rjac'):Bs.index('print(f"\\n{')])
A=1e8; SIG=0.6
tot_s,ms=stat(A,SIG,SAT); tot_f,mf=stat(A,SIG,FLD)
Ls=np.array([x[3] for x in SAT])
print(f"Adopted: alpha 2.4, sigma* 0.6 dex, A = {A:.0e}: satellites {tot_s:.0f} (72), field {tot_f:.1f} (12)")
print(f"   satellites median {np.median(ms):.2f}; L<1e5 {np.median(ms[Ls<1e5]):.2f}; 1e5-1e6 {np.median(ms[(Ls>=1e5)&(Ls<1e6)]):.2f}; >1e6 {np.median(ms[Ls>=1e6]):.2f}")
print(f"{'Galaxy':12s} {'L_V':>8s} {'E[pred/obs]':>11s} {'P(surv)':>8s} {'E[f_surv]':>9s}")
for (n,h,d,L,Re,s,em,ep),m_ in zip(FLD,mf):
    m0=10+np.log10(2*L/A)/ALPHA; sm=SIG/ALPHA; mu=m0-0.9*np.log(10)*sm**2; ps=0; fs=0; fb=0
    for x,w in zip(xh,wh):
        Mp=10**(mu+sm*x); c=cDM(Mp); rt=rjac(Mp,c,d,h)
        f,sB,rfill=methodB(L,Re,rt,Mp,c); ps+=w*(f>0); fb+=w*f
    print(f"{n:12s} {L:8.1e} {m_:11.2f} {ps:8.2f} {fb:9.2f}")
Lf=np.array([x[3] for x in FLD]); print(f"   faint median {np.median(mf[Lf<1e6]):.2f}, bright median {np.median(mf[Lf>=1e6]):.2f}")
