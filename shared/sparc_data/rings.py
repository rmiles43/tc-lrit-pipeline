import numpy as np
from scipy.special import ellipk, ellipe
G=4.30091e-6
def ring_force(R,z,a):
    """Inward radial (toward axis) and vertical (toward plane, for z>0) accel of unit-mass ring radius a at z=0, G=1."""
    R=np.asarray(R,float); z=np.asarray(z,float); a=np.asarray(a,float)
    s=(R+a)**2+z**2; d=(R-a)**2+z**2; m=np.clip(4*R*a/s,0,1-1e-15)
    K=ellipk(m); E=ellipe(m); rs=np.sqrt(s)
    FR=np.where(R>0,(1/(np.pi*np.maximum(R,1e-30)*rs))*(K+(R**2-a**2-z**2)/d*E),0.0)
    Fz=2*z*E/(np.pi*rs*d)
    return FR,Fz
def ring_edges(rmax,n=120,rmin=None):
    rmin=rmin or rmax/400
    e=np.concatenate([[0],np.geomspace(rmin,rmax,n)]); return e
if __name__=='__main__':
    # far-field check: unit ring a=1 at distance 30
    for R,z in [(30,0.),(0.,30.),(21.2,21.2)]:
        FR,Fz=ring_force(R,z+1e-12,1.0); print(R,z,np.hypot(FR,Fz)*900)
