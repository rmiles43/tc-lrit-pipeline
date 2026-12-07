exec(open('lens/model.py').read())
import sys
z=0.035; M200=2e13; c=5
Mnfw,r200=nfw_M(M200,c,z)
Mst=4e11; Mgr=2.0e12; Mgp=3.0e11
Mstar=nfw_M(Mst,c,z)[0]
Mrich_gas=beta_M(Mgr,0.1*r200,r200); Mpoor_gas=beta_M(Mgp,0.1*r200,r200)
Mbar_r=Mstar+Mrich_gas; Mbar_p=Mstar+Mpoor_gas
Mdm=Mnfw*(1-(Mst+Mgr)/M200)
cap=Oc/Om*M200
def tc_converted(Mb,fconv=1.0):
    y=G*Mb/r**2/a0; y=np.maximum(y,1e-12); nu=nu_tc(y)
    ph=np.minimum((nu-1)*Mb, fconv*cap)
    return Mb+ph+(1-fconv)*Mdm
def mond(Mb):
    y=np.maximum(G*Mb/r**2/a0,1e-12); return Mb*nu_simple(y)
D=lambda M: dsig(M,Rc)
rich_L=D(Mdm+Mbar_r); poor_L=D(Mdm+Mbar_p)
print("r200=%.0f kpc"%r200)
print("LCDM ratio %.2f"%ratio(poor_L,rich_L))
mr=D(mond(Mbar_r)); mp=D(mond(Mbar_p))
print("MOND ratio %.2f ; MOND rich amplitude / LCDM rich at 0.3 Mpc: %.2f"%(ratio(mp,mr), np.interp(300,Rc,mr)/np.interp(300,Rc,rich_L)))
for f in (1.0,0.75,0.5,0.25,0.0):
    tp=D(tc_converted(Mbar_p,f)); print("TC fconv=%.2f ratio %.2f  slope %.2f"%(f,ratio(tp,rich_L),np.polyfit(np.log(Rc),np.log(tp),1)[0]))
print("LCDM poor slope %.2f, MOND poor slope %.2f"%(np.polyfit(np.log(Rc),np.log(poor_L),1)[0],np.polyfit(np.log(Rc),np.log(mp),1)[0]))
