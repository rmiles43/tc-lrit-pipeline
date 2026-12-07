import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, sys
sys.path.insert(0,WORK+'/xr'); import traffic2 as T
from scipy.optimize import brentq
G=T.G; law=T.law
rows=[l.split() for l in open('6c048959-SPARC_Lelli2016c.mrt') if len(l.split())==19 and l.split()[1].isdigit()]
info={r[0]:dict(D=float(r[2]),L=float(r[7])*1e9,MHI=float(r[13])*1e9,Q=int(r[17])) for r in rows}
def galaxy(name,Yd=0.5,Yb=0.7,ac=True,N=12000):
    d=np.loadtxt('rot/%s_rotmod.dat'%name); d=d[(d[:,0]>0)&(d[:,2]>0)]
    R,V,eV,Vg,Vd,Vb=d[:,0],d[:,1],d[:,2],d[:,3],d[:,4],d[:,5]
    vb2=Vg*np.abs(Vg)+Yd*Vd*np.abs(Vd)+Yb*Vb*np.abs(Vb); gN=np.maximum(vb2,1e-3)/R
    vtc=np.sqrt(law(gN)*R)
    Ms=info[name]['L']*0.5; Mbtot=max(Ms+1.33*info[name]['MHI'],np.max(vb2*R/G))
    Mh=T.Mh_of(Ms); c=10**(0.905-0.101*np.log10(Mh*T.h/1e12))
    R200=(3*Mh/(4*np.pi*200*T.rho_c))**(1/3); rs=R200/c; m=lambda x: np.log(1+x)-x/(1+x)
    r=np.logspace(-1.5,np.log10(3*R200),1500)
    Mbr=np.interp(r,R,np.maximum(vb2,0)*R/G,left=0,right=np.max(vb2*R/G)); Mbr=np.where(r>R[-1],Mbtot-(Mbtot-np.max(vb2*R/G))*np.exp(-(r-R[-1])/R[-1]),Mbr)
    Mbr=np.maximum.accumulate(Mbr)
    Mdm=T.fc*Mh*m(r/rs)/m(c)
    if ac:
        Mtot_i=Mdm/T.fc
        rf=np.array([brentq(lambda x: x*(np.interp(x,r,Mbr)+np.interp(ri,r,Mdm))-ri*np.interp(ri,r,Mtot_i),1e-5,ri*5+1) for ri in r])
        Mdm=np.interp(r,rf,Mdm)
    gNr=G*np.maximum(Mbr,1)/r**2; Mtc=law(gNr)*r**2/G; Mph=Mtc-Mbr
    S=dict(r=r,Mdm=Mdm,Mb=Mbr,Mtc=Mtc,Mph=Mph,R200=R200)
    dd=Mdm-Mph; k=np.where((r>0.5)&(dd<0))[0]; rb=r[k[0]] if len(k) else r[-1]
    g,Msurv,Mconv=T.survivors(S,rb,N=N)
    Mph_b=np.interp(rb,r,Mph)
    vnew=np.where(R<rb, np.sqrt(vtc**2+G*np.interp(R,g,Msurv)/R),
                  np.sqrt(G*(np.interp(R,r,Mbr)+Mph_b+np.interp(R,g,Msurv))/R))
    c_tc=np.sum(((V-vtc)/eV)**2); c_new=np.sum(((V-vnew)/eV)**2)
    return dict(rb=rb,Rlast=R[-1],c_tc=c_tc,c_new=c_new,n=len(R),Mh=Mh,dlv=np.log10(vnew[-1]/vtc[-1]),Vlast=V[-1],gNlast=gN[-1])
if __name__=='__main__':
    import glob,os
    names=sorted(info); out=[]
    for n in names:
        if not os.path.exists('rot/%s_rotmod.dat'%n): continue
        try: out.append((n,galaxy(n)))
        except Exception as e: print('skip',n,e)
    np.save('localrule.npy',np.array(out,dtype=object),allow_pickle=True)
    ctc=sum(o['c_tc'] for n,o in out); cnew=sum(o['c_new'] for n,o in out)
    inside=sum(o['rb']<o['Rlast'] for n,o in out)
    dl=np.array([o['dlv'] for n,o in out])
    print('galaxies %d; r_b inside data range for %d'%(len(out),inside))
    print('total chi2: TC %.0f   local rule %.0f   (delta %+.0f); galaxies worse/better: %d/%d'%(ctc,cnew,cnew-ctc,sum(o['c_new']>o['c_tc'] for n,o in out),sum(o['c_new']<o['c_tc'] for n,o in out)))
    print('outermost point dlog v (rule - TC): median %+.3f, 16-84 %+.3f..%+.3f, rms %.3f'%(np.median(dl),*np.percentile(dl,[16,84]),np.std(dl)))
