import numpy as np, traffic2 as T, newrule2 as N
from scipy.optimize import brentq
G=T.G
_setup=T.setup
def setup_ac(Mb,kind,size,Mh=None,c=None,ac=True):
    S=_setup(Mb,kind,size,Mh=Mh,c=c)
    if not ac: return S
    r=S['r']; Mtot_i=(S['Mdm']/T.fc)          # initial: baryons follow DM (cosmic fraction)
    Mdm_i=S['Mdm']; Mb_f=S['Mb']
    # Blumenthal: r_f [Mb_f(r_f)+Mdm_i(r_i)] = r_i Mtot_i(r_i)
    rf=np.array([brentq(lambda x: x*(np.interp(x,r,Mb_f)+np.interp(ri,r,Mdm_i))-ri*np.interp(ri,r,Mtot_i),1e-5,ri*5+1) for ri in r])
    Mdm_f=np.interp(r,rf,Mdm_i); S['Mdm']=Mdm_f; return S
def run_ac(Mb,kind,size,Mh,c,rconv=None,radii=(),outer=(),ac=True):
    T.setup=lambda *a,**k: setup_ac(*a,**k,ac=ac)
    try: return N.run(Mb,kind,size,Mh,c,rconv=rconv,radii=radii,outer=outer)
    finally: T.setup=_setup
cD=lambda Mh: 10**(0.905-0.101*np.log10(Mh*0.674/1e12))
if __name__=='__main__':
    print('MILKY WAY with adiabatic contraction (Blumenthal)')
    for Mh in [0.8e12,1.0e12,1.2e12,1.5e12]:
        o=run_ac(7e10,'disc',2.6,Mh,cD(Mh),radii=(8,25,50,100),outer=(150,200,300))
        print('  M200=%.1e: r_b=%4.0f kpc (R200 %3.0f) | traffic/TC 8,25,50,100 kpc: %s | v(150/200/300) new %s TC %s LCDM %s'%(Mh,o['rb'],o['R200'],' '.join('%.3f'%f if x<o['rc'] else ' -  ' for x,f in o['in']),'/'.join('%.0f'%a[1] for a in o['out']),'/'.join('%.0f'%a[2] for a in o['out']),'/'.join('%.0f'%a[3] for a in o['out'])))
