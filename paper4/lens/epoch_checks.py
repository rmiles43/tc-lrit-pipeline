"""Group-lensing quantities at the group epoch z_T = 0.037 (TC-LRIT IV Section 7): transit-shell fractions
(checked against 14/35/55% at z_T = 0.062), log-slope of gas-poor Delta Sigma at 50-200 kpc (two estimators),
and the 120 kpc ratio across Planck's +/-1 sigma group epochs (0.026, 0.049). Run from .work."""
import numpy as np, sys
sys.argv=['x']
exec(open('lens/wall_ratios.py').read().split('if __name__=="__main__":')[0])
def shellfrac(zT,fbp,zl):
    o=run(zT,fbp,zl); return (o['Mdw']-o['Mcw'])/o['Mdw'] if o['Mdw']>0 else float('nan')
print("check, z_T=0.062 typical: shell fraction z=0.01/0.03/0.05:",[round(shellfrac(0.062,0.035,z),2) for z in (0.01,0.03,0.05)])
print("z_T=0.037 typical:",[round(shellfrac(0.037,0.035,z),2) for z in (0.01,0.02,0.03)],"baryon-poor:",[round(shellfrac(0.037,0.005,z),2) for z in (0.01,0.02,0.03)])
Rs=np.geomspace(50,200,8)
for zT,lab in ((0.062,'old 0.062'),(0.037,'0.037')):
    for zl in (0.01,0.02,0.03):
        s=setup(zl,fbp=0.035); rw=max(vf_kpc_Gyr*(age(zl)-age(zT)),0.0)
        Mt=tc_wall(s['Mp'],s['Mdm'],rw)[0] if rw>0 else s['Mp']+s['Mdm']; Ml=s['Mp']+s['Mdm']
        fT=dsig(Mt,Rs); fL=dsig(Ml,Rs)
        with np.errstate(all='ignore'):
            sT=np.polyfit(np.log(Rs),np.log(fT),1)[0]; eT=np.log(fT[-1]/fT[0])/np.log(4)
        sL=np.polyfit(np.log(Rs),np.log(fL),1)[0]; eL=np.log(fL[-1]/fL[0])/np.log(4)
        print(f"  {lab} z={zl}: r_w={rw:.0f}; slope 50-200 TC {sT:.2f} (endpoints {eT:.2f}), LCDM {sL:.2f} ({eL:.2f}); min TC dsig {fT.min():.1f}")
for zT in (0.026,0.049):
    for fbp in (0.035,0.005):
        print(f"z_T={zT} f_b={fbp}: ", "; ".join(f"z={zl}: r_w={run(zT,fbp,zl)['rw']:.0f} ratio120 {run(zT,fbp,zl)['TC120']:.2f}" for zl in (0.01,0.02,0.03)))
