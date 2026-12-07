import numpy as np
from scipy.special import i0,i1,k0,k1
G=4.30091e-6; conv=3.2408e-14
Z=lambda D:1+D+D**6/729; Dst,s1=(729/5)**(1/6),0.65665
Dg=np.logspace(-6,5,60001); s=np.where(Dg>Dst,s1,Dg/Z(Dg)); X=Dg-s   # adopted law: TC + plateau 0.657
def law(gb,a0): return a0*np.interp(gb/a0,X,Dg)
def vdisk2(R,M,Rd): y=R/(2*Rd); return 2*G*M/Rd*y**2*(i0(y)*k0(y)-i1(y)*k1(y))
def Mexp(r,M,Rd): x=r/Rd; return M*(1-(1+x)*np.exp(-x))
Mbul,abul=1.5e10,0.6
def gbar_plane(R,Ms,Rd,Mg,Mh50):
    return (G*Mbul*R/(R+abul)**2+vdisk2(R,Ms-Mbul,Rd)+vdisk2(R,Mg,7.0))/R + G*Mh50*np.minimum(R/50,5)**1.5/R**2
def Mbar_sph(r,Ms,Rd,Mg,Mh50):
    return Mbul*(r/(r+abul))**2+Mexp(r,Ms-Mbul,Rd)+Mexp(r,Mg,7.0)+Mh50*np.minimum(r/50,5)**1.5
Re=np.array([5,9,13,17,21,25.]); ve=229.0-1.7*(Re-8.122); se=0.03*ve        # Eilers+19, 3% per point
desi=[(20,1.94,0.12),(30,2.65,0.14),(50,4.51,0.27),(70,5.88,0.45),(80,6.36,0.51)]
def chi(a0SI,Ms,Rd,Mg,Mh50,use=('E','D'),rmax=80):
    a0=a0SI/conv; c=0
    if 'E' in use:
        vp=np.sqrt(law(gbar_plane(Re,Ms,Rd,Mg,Mh50),a0)*Re); c+=np.sum(((vp-ve)/se)**2)
    if 'D' in use:
        for r,m,e in desi:
            if r>rmax: continue
            Mb=Mbar_sph(r,Ms,Rd,Mg,Mh50); M=law(G*Mb/r**2,a0)*r**2/G
            c+=((M/1e11-m)/e)**2
    pr=((Ms-5.0e10)/1.0e10)**2+((Rd-2.6)/0.5)**2+((Mg-1.0e10)/0.3e10)**2+((Mh50-3.8e9)/1.0e9)**2
    return c+pr
A=np.linspace(0.70,1.50,33)*1e-10
grid=[(Ms,Rd,Mg,Mh) for Ms in np.linspace(3.5e10,7.0e10,15) for Rd in np.linspace(1.8,3.4,9) for Mg in [0.7e10,1.0e10,1.3e10] for Mh in [2.8e9,3.8e9,4.8e9]]
def profile(use,rmax=80):
    out=[]
    for a in A:
        b=min((chi(a,*p,use=use,rmax=rmax),p) for p in grid); out.append((a,)+b)
    return out
def summary(lab,out,nd):
    c=np.array([o[1] for o in out]); i=c.argmin(); a=A[i]
    ok=A[c<=c.min()+1]
    p=out[i][2]
    print('%-34s best a0=%.2f (1sigma %.2f-%.2f) chi2=%.1f/%d pts | M*=%.1fe10 Rd=%.1f Mgas=%.1fe10 Mhot=%.1fe9 | chi2 at a0=0.90: %.1f, 1.00: %.1f'%(lab,a*1e10,ok.min()*1e10,ok.max()*1e10,c.min(),nd,p[0]/1e10,p[1],p[2]/1e10,p[3]/1e9,c[np.argmin(abs(A-0.9e-10))],c[np.argmin(abs(A-1.0e-10))]))
    return out
if __name__=='__main__':
    summary('Eilers 5-25 only',profile(('E',)),6)
    summary('DESI DR2 20-80 only',profile(('D',)),5)
    summary('Eilers + DESI 20-70 (inside wall)',profile(('E','D'),rmax=70),10)
    summary('Eilers + DESI 20-80',profile(('E','D'),rmax=80),11)
