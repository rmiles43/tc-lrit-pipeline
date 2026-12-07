import numpy as np
aD=0.90e-10; G=4.30091e-6; kpc2ms=1/3.0857e16*1e6  # (km/s)^2/kpc -> m/s^2 : 1e6/3.0857e19
conv=1e6/3.0857e19
p1={l.split()[0]:l.split()[1:] for l in open('p1.txt')}
p20={l.split()[0]:l.split()[1:] for l in open('p20.txt')}
Z=lambda D:1+D+D**6/729; Dst=(729/5)**(1/6)
def run(rK=3.0, imf=-0.215, rhalf=1.33, verbose=False):
    rows=[]
    for n in p20:
        ls8,fdm,mls,mlsal,hb=p20[n]; D,MK,T,lre=map(float,p1[n])
        if fdm=='nan': continue
        fdm=float(fdm); mls=float(mls); mlsal=float(mlsal)
        Lr=10**(-0.4*(MK+rK-4.64))
        Re=10**lre/206265*D*1e3          # kpc
        mlb=10**(mlsal+imf)              # baryonic r-band M/L, Chabrier-like
        Mb=mlb*Lr
        a=rhalf*Re*(np.sqrt(2)-1); f=(Re/(Re+a))**2   # Hernquist fraction inside r=Re
        gN=G*Mb*f/Re**2*conv/aD          # in a_D
        nu=10**mls/(1-fdm)/mlb           # M_tot(<Re)/M_bar(<Re)
        s=(nu-1)*gN
        rows.append((n,float(ls8),T,gN,nu,s,int(hb),np.log10(Mb)))
    return rows
if __name__=='__main__':
    R=run(); s=np.array([r[5] for r in R]); gN=np.array([r[3] for r in R]); sig=np.array([r[1] for r in R]); nu=np.array([r[4] for r in R]); T=np.array([r[2] for r in R]); hb=np.array([r[6] for r in R])
    print("N=%d  D_N range %.1f-%.1f median %.1f"%(len(R),*np.percentile(gN,[5,95]),np.median(gN)))
    print("median nu_obs=%.2f ; median s_obs=%.2f a_D (IQR %.2f-%.2f)"%(np.median(nu),np.median(s),*np.percentile(s,[25,75])))
    # binned in sigma
    for lo,hi in [(1.7,2.0),(2.0,2.15),(2.15,2.25),(2.25,2.35),(2.35,2.6)]:
        m=(sig>=lo)&(sig<hi); print(" logsig8 %.2f-%.2f N=%3d  D_N=%5.1f  nu=%.2f  s=%.2f"%(lo,hi,m.sum(),np.median(gN[m]),np.median(nu[m]),np.median(s[m])))
    for lab,m in [('E (T<-3.5)',T<-3.5),('S0 (T>=-3.5)',T>=-3.5),('old pops (Hb<2.3)',hb==1)]:
        print(" %-18s N=%3d s=%.2f nu=%.2f"%(lab,m.sum(),np.median(s[m]),np.median(nu[m])))
    print(" corr(log s?, logsig):", np.corrcoef(sig,nu)[0,1])
