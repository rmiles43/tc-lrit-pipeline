"""Adopted GD law (Eq. 12'): crossover single->lattice, w=1-exp(-D), deficit capped at CAP a0.
setlaw(a0, kind) installs it (or the single-triangle law) into traffic2.T.law."""
import sys, os, numpy as np
sys.path.insert(0,'/home/claude/work/sparc_data'); sys.path.insert(0,'/home/claude/work/xr')
import traffic2 as T
_cwd=os.getcwd(); os.chdir('/home/claude/work/sparc_data'); import xlaw; os.chdir(_cwd)
KMS=1e6/3.0857e19      # (km/s)^2/kpc in m/s^2
def curve(kind='adopted',cap=0.8):
    if kind=='adopted':
        yy,gg=xlaw.lawH('D',L=cap)
        lo=np.logspace(-14,np.log10(yy[0]),400,endpoint=False); hi=np.logspace(np.log10(yy[-1]),10,200)[1:]
        return np.r_[lo,yy,hi],np.r_[np.sqrt(lo)*gg[0]/np.sqrt(yy[0]),gg,hi+cap]   # deep: Q=D (g=sqrt(y a0)); high: g=y+cap
    Z=lambda D:1+D+D**6/729; Dg=np.logspace(-6,4,100001); return Dg-Dg/Z(Dg),Dg
def setlaw(a0=0.862,kind='adopted',cap=0.8):
    yy,gg=curve(kind,cap); aD=a0*1e-10/KMS
    T.law=lambda gN: aD*np.interp(gN/aD,yy,gg)
    T.aD=aD; return T.law
if __name__=='__main__':
    for k in ('single','adopted'):
        yy,gg=curve(k); print(k,[round(float(np.interp(y,yy,gg)/y),3) for y in (0.01,0.1,1,2,3,5,10)])
