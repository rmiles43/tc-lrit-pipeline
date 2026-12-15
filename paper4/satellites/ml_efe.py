"""TC-LRIT II, Section 10 and Appendix C: two checks on the galaxies TC over-predicts.
(1) Population-dependent stellar mass-to-light ratios for the field dwarfs (both models; also enters abundance matching):
    star-forming dIrr (NGC 6822, IC 1613, Pegasus dIrr, Leo A, Aquarius) M*/L_V = 1.0 (variant 0.6);
    transition types (VV 124, Phoenix, Leo T) 1.5; dSph (Cetus, Tucana, Eridanus II, And XXVIII) 2.0.
    The 72 satellites are old dSph/dE and keep 2.0.
(2) An external-field variant of TC: the region's field strength set by the total field, in the algebraic 1D form
    g_int = TC(g_N,int + g_N,ext) - TC(g_N,ext), with g_N,ext the Newtonian field whose TC value is the host's field
    at the present distance (host_M). Reduces to TC when g_ext = 0; lowers the capacity, so survivors rise.
Usage: python3 ml_efe.py EFE(0/1) SIGMA   (slope 2.4; normalization refitted on a short grid)"""
import os, sys, numpy as np
os.environ.setdefault('TCLRIT_WORK','/home/claude/work/pipeline/.work')
EFE=int(sys.argv[1]); SG=float(sys.argv[2]); sys.argv=['x','2.4','7']
R='/home/claude/work/pipeline'; W=R+'/.work'; os.chdir(W+'/emerge'); ALPHA=2.4; NODES=7
core=open(W+'/rev6/sat_surv.py').read().split('print("N =",len(rows))')[0].replace('Mp=1e10*(Mst/A)**(1/1.8); c=cDM(Mp)','Mp=A; c=cDM(Mp)')
core=core.replace("def predict(n,h,d,L,Re,A,mode,U=2.0):","def predict(n,h,d,L,Re,A,mode,U=None):\n    U=UL.get(n,2.0) if U is None else U")
if EFE:
    assert "gT=J.g_own(gN);" in core
    core=core.replace("gT=J.g_own(gN);","gext=G*host_M(d,h)*Ms/(d*kpc)**2; GNE=np.interp(gext,GT_GRID,GN_GRID); gT=J.g_own(gN+GNE)-J.g_own(GNE);")
assert "U=UL.get" in core
UL={}
exec(core)
GN_GRID=np.logspace(-16,-7,4000); GT_GRID=J.g_own(GN_GRID)
Bs=open(R+'/paper4/satellites/bounding.py').read(); exec(Bs[Bs.index('Lv=lambda'):Bs.index('A=min(')])
SAT=[(n,h,d,L,Re,s,em,ep) for n,h,d,L,Re,s,em,ep in rows]
CORR=os.environ.get('CORR','')   # main-body photometry for NGC 147/185 (McConnachie 2012) and no double counting
if CORR:
    MB={'NGC 147':(-14.6,0.623*np.sqrt(1-0.41)),'NGC 185':(-14.8,0.458*np.sqrt(1-0.15))}
    if CORR=='harris': MB['NGC 147']=(-15.46,0.623*np.sqrt(1-0.41))
    SAT=[(n,h,d,(10**(-0.4*(MB[n][0]-4.83)) if n in MB else L),(MB[n][1] if n in MB else Re),s,em,ep) for n,h,d,L,Re,s,em,ep in SAT if n not in ('Eridanus II','Andromeda XXVIII')]
    print('corrected sample:',len(SAT),'satellites; NGC 147/185 main body',CORR)
N147=os.environ.get('N147','')   # main-body inputs for NGC 147: 'mc' (McConnachie 2012) or 'harris' (Harris et al. 2013 M_V)
if N147:
    MV={'mc':-14.6,'harris':-15.46}[N147]; Re147=0.623*np.sqrt(1-0.46)
    SAT=[(n,h,d,(10**(-0.4*(MV-4.83)) if n=='NGC 147' else L),(Re147 if n=='NGC 147' else Re),s,em,ep) for n,h,d,L,Re,s,em,ep in SAT]
FLD=[(n,h,d,L,Re,s,em,ep) for n,L,Re,s,em,ep,h,d in FIELD]
xh,wh=np.polynomial.hermite_e.hermegauss(NODES); wh=wh/wh.sum()
MODE='surv'
def stat(A,sig,gal):
    tot=0.0; med=[]
    for n,h,d,L,Re,s,em,ep in gal:
        U=UL.get(n,2.0); m0=10+np.log10(U*L/A)/ALPHA; sm=sig/ALPHA; mu=m0-0.9*np.log(10)*sm**2
        ms=mu+sm*xh if sig>0 else np.array([m0]); ww=wh if sig>0 else np.array([1.0])
        pr=np.array([predict(n,h,d,L,Re,10**m,MODE) for m in ms])
        like=np.sum(ww*np.exp(-0.5*np.array([J.pull(p,s,em,ep) for p in pr])**2))
        tot+=-2*np.log(max(like,1e-300)); med.append(np.sum(ww*pr)/s)
    return tot,np.array(med)
UDIRR={'NGC 6822':1.0,'IC 1613':1.0,'Pegasus dIrr':1.0,'Leo A':1.0,'Aquarius':1.0,'VV 124':1.5,'Phoenix':1.5,'Leo T':1.5}
def run(ul,grids):
    UL.clear(); UL.update(ul); res={}
    for mode,Ag in grids.items():
        best=None
        for A in Ag:
            ss,ms=stat(A,SG,SAT); sf,mf=stat(A,SG,FLD)
            if best is None or ss+sf<best[0]: best=(ss+sf,A,ss,sf,mf)
        res[mode]=best
    return res
grids={'LCDM':np.logspace(7.0,9.0,5),'surv':np.logspace(7.0,9.0,5)} if SG>=0.9 else {'LCDM':np.logspace(7.5,9.0,4),'surv':np.logspace(7.5,9.0,4)} if SG>0 else {'LCDM':np.logspace(8.5,9.5,3),'surv':np.logspace(8.25,9.25,3)}
print(f"EFE {'on' if EFE else 'off'} (TC only), scatter {SG} dex")
VARS=(('M*/L_V = 2 for all',{}),('population M*/L (dIrr 1.0, transition 1.5)',UDIRR),('dIrr 0.6, transition 1.0',{k:(0.6 if v==1.0 else 1.0) for k,v in UDIRR.items()}))
if os.environ.get('ONLYPOP'): VARS=VARS[1:2]
print('NGC 147 inputs:',N147 or 'pipeline')
for lab,ul in VARS:
    out={}
    for MODE in ('LCDM','surv'):
        r=run(ul,{MODE:grids[MODE]})[MODE]; out[MODE]=r
    names=[g[0] for g in FLD]
    tcm=out['surv'][4]; lcm=out['LCDM'][4]
    print(f"   {lab:44s}: TC sat {out['surv'][2]:.0f} field {out['surv'][3]:.1f} total {out['surv'][0]:.0f} | ΛCDM sat {out['LCDM'][2]:.0f} field {out['LCDM'][3]:.1f} total {out['LCDM'][0]:.0f} | ΛCDM ahead by {out['surv'][0]-out['LCDM'][0]:.0f}")
    faint5=[g for g in FLD if g[3]<1e6]; fa={}
    for MODE in ('surv','LCDM'): fa[MODE]=stat(out[MODE][1],SG,faint5)
    print(f"      A: TC {out['surv'][1]:.1e}, ΛCDM {out['LCDM'][1]:.1e}; faint field (5): TC {fa['surv'][0]:.1f} (median {np.median(fa['surv'][1]):.2f}), ΛCDM {fa['LCDM'][0]:.1f} (median {np.median(fa['LCDM'][1]):.2f})")
    print(f"      IC 1613 TC {tcm[names.index('IC 1613')]:.2f} ΛCDM {lcm[names.index('IC 1613')]:.2f}; Leo A TC {tcm[names.index('Leo A')]:.2f} ΛCDM {lcm[names.index('Leo A')]:.2f}")
    if EFE or lab.startswith('M*/L_V = 2'):
        MODE='surv'; i=[g[0] for g in SAT].index('NGC 147'); g=SAT[i]
        print(f"      NGC 147 (TC, median halo) pred/obs {predict(*g[:5],10**(10+np.log10(2*g[3]/out['surv'][1])/2.4),'surv')/g[5]:.2f}")
