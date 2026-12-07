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
rng=np.random.default_rng(3)
names=[n for n in tab if tab[n]['Q']<3 and tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
rows=[]
for n in names:
    d=M.load(n); t=tab[n]; r=d[-1,0]
    vb2=np.sign(d[-1,3])*d[-1,3]**2+0.5*d[-1,4]**2+0.7*d[-1,5]**2
    gb=max(vb2,1e-6)/r; vtc=np.sqrt(g_tc(gb)*r)
    Ms=0.5*t['L']; Mb=Ms+1.33*t['MHI']; lMs=np.log10(Ms)
    # median abundance-matched halo and a scatter sample (0.15 dex in M* at fixed Mh -> invert numerically; 0.11 dex in c)
    lMh=np.interp(lMs,_lms,_lmh)
    vl=np.sqrt(vb2+G*Mnfw(r,lMh,cM(lMh))/r)
    samp=[]
    for _ in range(200):
        lMh_s=np.interp(lMs+rng.normal(0,0.15),_lms,_lmh); lc=cM(lMh_s)+rng.normal(0,0.11)
        samp.append(np.log10(np.sqrt(vb2+G*Mnfw(r,lMh_s,lc)/r)))
    rows.append((n,np.log10(Mb),np.log10(vtc),np.log10(vl),np.std(samp),t['Vf']))
a=np.array([r[1:] for r in rows],float)
lMb,lvtc,lvl,sl,Vf=a.T
d=lvtc-lvl
print(f"N={len(a)}; Delta log V_out (TC after - LCDM before): mean {d.mean():+.3f}, median {np.median(d):+.3f}, rms {d.std():.3f} dex")
for lo,hi in ((7,9),(9,10),(10,10.7),(10.7,12)):
    m=(lMb>=lo)&(lMb<hi); print(f"  log Mb {lo}-{hi}: n={m.sum():3d} mean {d[m].mean():+.3f} -> BTFR zero-point shift in log Mb at fixed V = {-4*d[m].mean():+.2f}")
# BTFR fits and scatter in each regime (slope free, orthogonal-ish: fit log Mb vs log V)
for lab,lv in (("after switch (TC)",lvtc),("before switch (LCDM median halo)",lvl)):
    p=np.polyfit(lv,lMb,1); res=lMb-np.polyval(p,lv)
    print(f"  {lab:34s}: slope {p[0]:.2f}, scatter in log Mb {res.std():.3f} dex")
print(f"  LCDM halo-scatter contribution to V_out: median {np.median(sl):.3f} dex")
# MIGHTEE sensitivity: 23 vs 44 galaxies, orthogonal scatter 0.07 dex
s=0.07*np.sqrt(1/23+1/44); print(f"MIGHTEE z<=0.04 vs z>0.04 offset sensitivity (1 sigma) ~ {s:.3f} dex orthogonal")
