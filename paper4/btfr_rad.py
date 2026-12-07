# BTFR step (TC after switch - abundance-matched NFW before) at fixed multiples of R_d, for comparison with
# intermediate-z Tully-Fisher work that measures velocities near 2.2 R_d (and R_opt = 3.2 R_d).
import numpy as np, os
exec(open('latfit.py').read().split("if __name__")[0])
exec(open('hyb.py').read().rsplit("if __name__",1)[0].split("\n",2)[2])
import marg as M
G=M.G; tab=M.tab; rho_c=M.rho_c; h=0.674
yy,gg=lawH('D',L=0.8); A0=0.862e-10*3.086e19/1e6
g_tc=lambda gb: A0*np.interp(gb/A0,yy,gg)
_lmh=np.linspace(9,14.5,2201); _M=10**_lmh; _lms=np.log10(2*0.0351*_M/((_M/10**11.59)**-1.376+(_M/10**11.59)**0.608))
cM=lambda lM: 0.905-0.101*(lM-np.log10(1e12/h))
def Mnfw(r,lM,lc):
    M200=10**lM; c=10**lc; r200=(3*M200/(4*np.pi*200*rho_c))**(1/3); rs=r200/c
    m=lambda x:np.log(1+x)-x/(1+x); return M200*m(np.minimum(r,r200)/rs)/m(c)
Rd={}
for L in open([f for f in os.listdir('.') if f.endswith('SPARC_Lelli2016c.mrt')][0]):
    p=L.split()
    if len(p)>=18 and p[0] in tab:
        try: Rd[p[0]]=float(p[11])
        except: pass
names=[n for n in tab if tab[n]['Q']<3 and tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n) and n in Rd]
for mult in (2.2,3.2,'out'):
    rows=[]
    for n in names:
        d=M.load(n); t=tab[n]
        r=d[-1,0] if mult=='out' else mult*Rd[n]
        if mult!='out' and r>d[-1,0]: continue          # radius must be inside the measured curve
        vg=np.interp(r,d[:,0],d[:,3]); vd=np.interp(r,d[:,0],d[:,4]); vbu=np.interp(r,d[:,0],d[:,5])
        vb2=np.sign(vg)*vg**2+0.5*vd**2+0.7*vbu**2
        gb=max(vb2,1e-6)/r; vtc=np.sqrt(g_tc(gb)*r)
        Ms=0.5*t['L']; Mb=Ms+1.33*t['MHI']; lMh=np.interp(np.log10(Ms),_lms,_lmh)
        vl=np.sqrt(max(vb2,0)+G*Mnfw(r,lMh,cM(lMh))/r)
        rows.append((np.log10(Mb),np.log10(vtc)-np.log10(vl),np.log10(Ms)))
    a=np.array(rows); lMb,dv,lMs=a.T
    print(f"radius {mult} R_d: N={len(a)}, mean dlogV {dv.mean():+.3f}")
    for lo,hi in ((7,9),(9,10),(10,10.7),(10.7,12)):
        m=(lMb>=lo)&(lMb<hi)
        if m.sum(): print(f"   log Mb {lo}-{hi}: n={m.sum():3d} dlogV {dv[m].mean():+.3f} (rms {dv[m].std():.3f}) -> shift in log Mb at fixed V {-4*dv[m].mean():+.2f}")
    m=(lMs>=10)&(lMs<11)
    print(f"   IMAGES-like, log M* 10-11: n={m.sum()} dlogV {dv[m].mean():+.3f} -> log Mb shift {-4*dv[m].mean():+.2f}; stellar TF (slope ~3.7?) not used")
