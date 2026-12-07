import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
G=6.674e-11; Ms=1.989e30; kpc=3.086e19; a0=0.90e-10
Z=lambda D:1+D+D**6/729; Q=lambda D:1-1/Z(D)
def Dof(x): return brentq(lambda D:Q(D)*D-x,1e-14,1e7,xtol=1e-18,rtol=1e-13)
def sig_own(M,r):  # TC isolated, Wolf
    gN=G*(M/2)/r**2; return np.sqrt(a0*Dof(gN/a0)*r/3)/1e3
def sig_efe(M,r,ge):
    gN=G*(M/2)/r**2
    gi=brentq(lambda g:g*Q(np.sqrt(g*g+ge*ge)/a0)-gN,1e-20,1e-5,xtol=1e-24,rtol=1e-13)
    return np.sqrt(gi*r/3)/1e3
def sig_N(M,r): return np.sqrt(G*(M/2)/r)/np.sqrt(3)/1e3*1  # Newtonian stars only
# ---------- 1. Crater II P8 cap ----------
print("== Crater II P8 cap ==")
rho_c=2.775e11*0.674**2/1e9  # Msun/kpc^3
def nfw(M200,c):
    r200=(3*M200/(4*np.pi*200*rho_c))**(1/3); rs=r200/c
    m=lambda x:np.log(1+x)-x/(1+x); norm=M200/m(c)
    return (lambda r: norm*m(r/rs)), r200
def jacobi(M200,c,rp,vc=200e3,fac=2.0):
    Mr,r200=nfw(M200,c)
    rhoMW=3*vc**2/(4*np.pi*G*(rp*kpc)**2)/Ms*kpc**3   # Msun/kpc^3 mean within rp
    f=lambda r: Mr(r)/(4/3*np.pi*r**3)-fac*rhoMW
    rt=brentq(f,1e-3,r200); return rt,Mr(rt)
L=1.6e5; Re=1.066; r=4/3*Re*kpc
for U in [1,2]:
  M=U*L*Ms
  s_un=sig_own(M,r); Mph_need=3*(s_un*1e3)**2*r/G/Ms - U*L/2
  print(" U=%d uncapped own-frame %.2f km/s, phantom inside r12 = %.2e Msun"%(U,s_un,Mph_need))
for M200 in [3e8,1e9,3e9]:
  for rp in [27,39]:
    rt,Mt=jacobi(M200,15,rp)
    for U in [1,2]:
      M=U*L
      Mph_un=3*(sig_own(M*Ms,r)*1e3)**2*r/G/Ms - M/2
      Mph=min(Mph_un,Mt)
      s=np.sqrt(G*(M/2+Mph)*Ms/(3*r))/1e3
      print(" M200=%.0e rp=%d: r_t=%.2f kpc, droplets kept M_conv=%.2e | U=%d capped sigma=%.2f"%(M200,rp,rt,Mt,U,s))
# required M_conv for obs 2.7 +-0.3
for so in [2.4,2.7,3.0]:
  print(" M_conv needed for sigma=%.1f: %.2e Msun (U=1)"%(so,3*(so*1e3)**2*r/G/Ms-L/2))
# ---------- 2&3 population ----------
# name, host, L_V, Re(pc), D_host(kpc), sigma, err
data=[
("Carina","MW",3.8e5,250,105,6.6,1.2),("Draco","MW",2.9e5,221,76,9.1,1.2),
("Fornax","MW",2.0e7,710,147,11.7,0.9),("Leo I","MW",5.5e6,251,254,9.2,0.4),
("Leo II","MW",7.4e5,176,233,6.6,0.7),("Sculptor","MW",2.3e6,283,86,9.2,1.4),
("Sextans","MW",4.4e5,695,86,7.9,1.3),("Ursa Minor","MW",2.9e5,181,76,9.5,1.2),
("CVn I","MW",2.3e5,564,218,7.6,0.4),("Crater II","MW",1.6e5,1066,117,2.7,0.3),
("Antlia II","MW",7.5e5,2540,124,6.0,0.4),
("And I","M31",4.1e6,672,68,10.2,1.9),("And II","M31",7.8e6,1176,184,7.8,1.1),
("And III","M31",8.6e5,479,75,9.3,1.4),("And VII","M31",9.4e6,776,218,13.0,1.0),
("And X","M31",9.3e4,253,130,3.9,1.2),("And XIV","M31",1.9e5,413,162,5.3,1.0),
("And XV","M31",4.9e5,222,174,4.0,1.4),("And XIX","M31",4.1e5,1683,116,4.7,1.5),
("And XXI","M31",7.8e5,875,135,4.5,1.1),("And XXV","M31",6.5e5,642,90,3.0,1.2),
("And XXIX","M31",1.9e5,360,188,5.7,1.2)]
vc={"MW":180e3,"M31":230e3}
print("\n== population, Upsilon=2 ==")
print("%-11s %5s %6s %6s %6s %5s | %6s %6s"%("name","host","TC","EFE","obs","err","zTC","zEFE"))
res={"TC":[],"EFE":[]}
rows=[]
for n,h,L,Re,d,so,se in data:
  r=4/3*Re/1e3*kpc; ge=vc[h]**2/(d*kpc)
  out=[]
  for U in [1,2,3]:
    out.append((sig_own(U*L*Ms,r),sig_efe(U*L*Ms,r,ge)))
  t,e=out[1]
  rows.append((n,h,L,Re,d,so,se,out,ge/a0, G*L*Ms/(r**2)/a0))
  res["TC"].append((t-so)/se); res["EFE"].append((e-so)/se)
  print("%-11s %5s %6.2f %6.2f %6.1f %5.1f | %+6.1f %+6.1f   gext/a0=%.3f gint/a0=%.4f"%(n,h,t,e,so,se,(t-so)/se,(e-so)/se,ge/a0,G*2*L*Ms/2/r**2/a0))
for k in res:
  z=np.array(res[k]); print(k,"chi2=%.1f N=%d  mean z=%+.2f  median log ratio"%((z**2).sum(),len(z),z.mean()))
# best common Upsilon per model
def chi2(U,model):
  s=0
  for n,h,L,Re,d,so,se in data:
    r=4/3*Re/1e3*kpc; ge=vc[h]**2/(d*kpc)
    p=sig_own(U*L*Ms,r) if model=="TC" else sig_efe(U*L*Ms,r,ge)
    s+=((p-so)/se)**2
  return s
for model in ["TC","EFE"]:
  Us=np.linspace(0.5,5,46); c=[chi2(U,model) for U in Us]; i=int(np.argmin(c))
  print(model,"best Upsilon=%.1f chi2=%.1f"%(Us[i],c[i]))
# subsets: EFE-dominated (gext>gint)
print("\nEFE-dominated subset (g_ext > g_int,N):")
for model in ["TC","EFE"]:
  s=0;k=0
  for (n,h,L,Re,d,so,se,out,ge,gi) in rows:
    if ge>gi:
      p=out[1][0] if model=="TC" else out[1][1]; s+=((p-so)/se)**2; k+=1
  print(model,"chi2=%.1f N=%d"%(s,k))
