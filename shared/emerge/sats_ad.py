import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import sys, csv, numpy as np
sys.path.insert(0,WORK+'/xr')
import traffic2 as T, mwshape as W, glens as GL, mwdr4 as P, v1sim as V
exec(open('sats_ad_hdr.py').read())
AL.setlaw(0.862,KIND); J.a0=0.862e-10; t=GL.tL(0.039)
def host(Md,Rd,Mh,c):
    real=T.setup; T.setup=lambda Mb,kind,size,Mh=None,c=None: real(Mb,kind,Rd,Mh=Mh,c=c)
    S=W.build(Md,Mh,c); T.setup=real; M,rw=W.v1mass(S,t=t); return S['r'],S['Mb'],M,rw
H={}
for lab,Md,Rd,Mh in [('MW',8.5e10,2.6,1.1e12),('M31',1.1e11,5.3,1.5e12),('M31lo',1.1e11,5.3,1.2e12)]:
    H[lab]=host(Md,Rd,Mh,W.cD(Mh)); print('%s wall %.0f kpc, M(<100)=%.2e, M(<300)=%.2e'%(lab,H[lab][3],np.interp(100,H[lab][0],H[lab][2]),np.interp(300,H[lab][0],H[lab][2])))
rows=[x for x in J.rows if x[1]=='MW']
for r in csv.DictReader(open('data/dwarf_m31.csv')):
    if r['host']!='m_031' or r['confirmed_galaxy']!='1' or not r['vlos_sigma'] or r['key'] in ('m_032','ic_0010','lgs_3'): continue
    rows.append((r['name'],'M31',float(r['distance_host']),10**(-0.4*(float(r['M_V'])-4.83)),float(r['rhalf_sph_physical'])/1e3,float(r['vlos_sigma']),float(r['vlos_sigma_em']),float(r['vlos_sigma_ep'])))
print('N satellites',len(rows))
def ge_of(h,d,rb_old=None):
    r,Mb,M,rw=H[h]; rb=rw if rb_old is None else rb_old
    if d<=rb: return J.g_own(J.G*np.interp(d,r,Mb)*J.Ms/(d*J.kpc)**2)
    return J.G*np.interp(d,r,M)*J.Ms/(d*J.kpc)**2
def evaluate(U,rbs,hmap):
    preds=[]
    for n,h,d,L,Re,s,em,ep in rows:
        hh=hmap[h]; rb=rbs[h]; M=U*L*J.Ms; a=Re*J.kpc
        sT=J.sigma_jeans(M,a,J.g_own); ge=ge_of(hh,d,rb); sE=J.sigma_jeans(M,a,lambda x:J.g_efe(x,ge)); sN=J.sigma_jeans(M,a,lambda x:x)
        Mbh=8.5e10 if h=='MW' else 1.1e11
        gap=4.73*np.log(Mbh/(U*L)); tarr=d*0.850
        eng = d<=rb and tarr<=gap
        preds.append((n,h,d,s,em,ep,sT,sE,sN,eng))
    return preds
def summ(p,lab):
    sT=[x[8] if x[9] else x[6] for x in p]   # engulfed -> Newtonian
    z=np.array([J.pull(q,x[3],x[4],x[5]) for q,x in zip(sT,p)]); zo=np.array([J.pull(x[6],x[3],x[4],x[5]) for x in p]); ze=np.array([J.pull(x[7],x[3],x[4],x[5]) for x in p])
    print('%-44s engulfed %2d | own-frame TC: chi2 %6.0f med pred/obs %.2f | +engulfment: chi2 %6.0f med %.2f | EFE: chi2 %6.0f med %.2f'%(lab,sum(x[9] for x in p),(zo**2).sum(),np.median([x[6]/x[3] for x in p]),(z**2).sum(),np.median([q/x[3] for q,x in zip(sT,p)]),(ze**2).sum(),np.median([x[7]/x[3] for x in p])))
    return [x for x in p if x[9]]
for U in [2]:
    e0=summ(evaluate(U,{'MW':144,'M31':200},{'MW':'MW','M31':'M31'}),'old r_b (MW 144, M31 200), a0 0.862')
    e1=summ(evaluate(U,{'MW':H['MW'][3],'M31':H['M31'][3]},{'MW':'MW','M31':'M31'}),'V1 walls (MW %.0f, M31 %.0f)'%(H['MW'][3],H['M31'][3]))
    e2=summ(evaluate(U,{'MW':H['MW'][3],'M31':H['M31lo'][3]},{'MW':'MW','M31':'M31lo'}),'V1 walls, M31 M200=1.2e12 (wall %.0f)'%H['M31lo'][3])
    print('engulfed old:',[(x[0],x[2]) for x in e0]); print('engulfed V1 :',[(x[0],x[2]) for x in e1])
# best Upsilon for own-frame TC with V1 engulfment
for U in [1,2,3,4]:
    p=evaluate(U,{'MW':H['MW'][3],'M31':H['M31'][3]},{'MW':'MW','M31':'M31'}); summ(p,'U=%d V1 walls'%U)
p=evaluate(2,{'MW':H['MW'][3],'M31':H['M31'][3]},{'MW':'MW','M31':'M31'})
np.save('sats_%s.npy'%KIND,np.array(p,dtype=object),allow_pickle=True)
# classical / ultra-faint split (L>1e5)
Lmap={x[0]:x[3] for x in rows}
for lab,f in [('classical L>1e5',lambda x:Lmap[x[0]]>1e5),('ultra-faint',lambda x:Lmap[x[0]]<=1e5)]:
    q=[x for x in p if f(x)]; print('%s N=%d own-frame med %.2f chi2 %.0f'%(lab,len(q),np.median([x[6]/x[3] for x in q]),sum(J.pull(x[6],x[3],x[4],x[5])**2 for x in q)))
