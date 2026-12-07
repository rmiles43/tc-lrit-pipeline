import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, sys; sys.path.insert(0,WORK+'/xr/ad')
import adlaw as AL
from scipy.special import i0,i1,k0,k1
G=4.30091e-6; h=0.674; rho_c=277.5*h**2; fb=0.157
r=np.logspace(-1,np.log10(600),6000)
def baryons(Mbul=1.87e10,ab=0.6,Md=4e10,Rd=2.6,Mg=1e10,Rg=7.0,hot=0.0):
    enc=Mbul*r**2/(r+ab)**2+Md*(1-(1+r/Rd)*np.exp(-r/Rd))+Mg*(1-(1+r/Rg)*np.exp(-r/Rg))
    if hot: enc=enc+hot*np.minimum(r/50.,5.0)**1.5
    return enc
def nfw(M200,c):
    r200=(3*M200/(4*np.pi*200*rho_c))**(1/3); rs=r200/c; m=lambda x: np.log(1+x)-x/(1+x)
    return (1-fb)*M200*np.minimum(m(r/rs),m(c))/m(c), r200      # droplets = non-baryonic share, truncated at r200
def model(a0,kind,M200=1e12,c=10,**kb):
    law=AL.setlaw(a0,kind); Mb=baryons(**kb); gN=G*Mb/r**2
    Mtc=law(gN)*r**2/G; Mph=Mtc-Mb; Md,r200=nfw(M200,c); Mconv=Md[-1]
    rb=np.interp(Mconv,Mph,r)                       # Eq. (22): M_ph(<r_b) = M_conv
    Mafter=np.where(r<rb,Mtc,Mb+Mconv)
    return dict(Mb=Mb,Mtc=Mtc,Mph=Mph,Md=Md,rb=rb,Mafter=Mafter,Mbefore=Mb+Md,Mconv=Mconv,r200=r200,Qmin=Mb[-1]/(Mb[-1]+Mconv))
v=lambda M,x: np.sqrt(G*np.interp(x,r,M)/x)
if __name__=='__main__':
    for a0 in (0.862,0.90):
        for kind in ('single','adopted'):
            m=model(a0,kind); S=lambda R:(np.interp(R,r,m['Md'])-np.interp(R,r,m['Mph']))/np.interp(R,r,m['Mph'])
            print(f"a0={a0} {kind:8s} Mb={m['Mb'][-1]:.2e} Mconv={m['Mconv']:.2e} Qmin={m['Qmin']:.3f} r_b={m['rb']:.0f} r200={m['r200']:.0f} | reservoir 20/40/100: {S(20):+.2f} {S(40):+.2f} {S(100):+.2f}")
            for x in (8,20,50,100,145,200):
                print(f"   {x:4d} kpc  before {v(m['Mbefore'],x):5.0f}  after {v(m['Mafter'],x):5.0f}  TC {v(m['Mtc'],x):5.0f}")
