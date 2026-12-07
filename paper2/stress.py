import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
# Support stress of a round phantom in the flattened Milky Way potential.
# Required: d_j sigma_ij = s_i = -rho_ph d_i Phi. Split s = grad(-P) + s_perp (Helmholtz, FFT on a grid).
# Closure: isotropic P carries the curl-free part; traceless pi_ij = d_i a_j + d_j a_i, lap a = s_perp, carries the rest.
# Since d.a = 0, pi is traceless and k_i k_j pi_ij = 0: it drops out of both metric potentials.
import numpy as np, sys; sys.path.insert(0,WORK+'/xr/ad')
import endstate as E
G=E.G; rr=E.r; m=E.model(0.862,'adopted'); Rw=63.0
Mph=np.minimum(m['Mph'],np.interp(Rw,rr,m['Mph'])); rho1=np.gradient(Mph,rr)/(4*np.pi*rr**2)
N=192; L=200.0; x=(np.arange(N)-N/2)*L/N; dx=L/N
X,Y,Z=np.meshgrid(x,x,x,indexing='ij'); R=np.sqrt(X**2+Y**2); rs=np.sqrt(R**2+Z**2)+1e-9
def mn(Mass,a,b):            # Miyamoto-Nagai potential
    return -G*Mass/np.sqrt(R**2+(a+np.sqrt(Z**2+b**2))**2)
Phi_b=mn(4e10,2.6*1.2,0.3)+mn(1e10,7.0*1.2,0.1)-G*1.87e10/(rs+0.6)
# phantom's own potential is spherical; spherical parts give no curl, but include for P
Mr=np.interp(rs,rr,Mph); Phi_ph=-G*np.interp(rs,rr,np.cumsum((Mph/rr**2)[::-1]*np.gradient(rr)[::-1])[::-1])-G*0  # approx
rho=np.where(rs<=Rw,np.interp(rs,rr,rho1),0.0)
def grad(F): return [np.gradient(F,dx,axis=i) for i in range(3)]
for lab,Phi in (("flattened baryons only",Phi_b),):
    g=grad(Phi); s=[-rho*gi for gi in g]
    k=2*np.pi*np.fft.fftfreq(N,dx); KX,KY,KZ=np.meshgrid(k,k,k,indexing='ij'); K2=KX**2+KY**2+KZ**2; K2[0,0,0]=1
    S=[np.fft.fftn(si) for si in s]; Kv=(KX,KY,KZ)
    div=sum(1j*Kv[i]*S[i] for i in range(3))
    Spar=[Kv[i]*div/(1j*K2) for i in range(3)]          # longitudinal part (k k.S/k^2)
    Sper=[S[i]-Spar[i] for i in range(3)]
    P=np.real(np.fft.ifftn(div/K2))                       # -lap P = div s -> P = div s / k^2 ... sign: s_par = -grad P
    A=[-Sper[i]/K2 for i in range(3)]                     # lap a = s_perp
    pi=np.zeros((3,3)+X.shape)
    for i in range(3):
        for j in range(3):
            pi[i,j]=np.real(np.fft.ifftn(1j*Kv[i]*A[j]+1j*Kv[j]*A[i]))
    spar=np.sqrt(sum(np.abs(np.fft.ifftn(c))**2 for c in Spar)); sper=np.sqrt(sum(np.abs(np.fft.ifftn(c))**2 for c in Sper))
    inside=(rs<Rw)&(rs>2)
    fr=np.sqrt((sper[inside]**2).sum()/((spar[inside]**2+sper[inside]**2).sum()))
    pin=np.sqrt((pi**2).sum(axis=(0,1)))
    Pin=np.abs(P-P[inside].min())
    print(f"{lab}: solenoidal share of the force (rms, 2 kpc<r<{Rw:.0f} kpc) = {fr:.3f}")
    c2=(3e5)**2
    for sh,(r1,r2) in (("r<10",(2,10)),("10-30",(10,30)),("30-63",(30,63))):
        msk=(rs>r1)&(rs<r2)
        print(f"   {sh:6s} kpc: max |pi|/(rho c^2) = {np.max(pin[msk]/np.maximum(rho[msk],1e-30))/c2:.1e}, "
              f"median |pi|/P = {np.median(pin[msk]/np.maximum(Pin[msk],1e-30)):.3f}")
