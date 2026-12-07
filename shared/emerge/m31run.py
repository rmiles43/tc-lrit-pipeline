import csv,numpy as np
import jeans as J
from jeans import sigma_jeans,g_own,g_efe,host_ge,pull,G,Ms,kpc,a0
rows=[]
for r in csv.DictReader(open('data/dwarf_m31.csv')):
    if r['host']!='m_031' or r['confirmed_galaxy']!='1' or not r['vlos_sigma']: continue
    if r['key'] in ('m_032','ic_0010','lgs_3'): continue
    d=float(r['distance_host']); L=10**(-0.4*(float(r['M_V'])-4.83)); Re=float(r['rhalf_sph_physical'])/1e3
    rows.append((r['name'],'M31',d,L,Re,float(r['vlos_sigma']),float(r['vlos_sigma_em']),float(r['vlos_sigma_ep'])))
mw=[x for x in J.rows if x[1]=='MW']
hosts={'MW':(6e10,1.0e12,144),'M31':(1.0e11,1.5e12,200)}
def run(U,R):
    out=[]
    for n,h,d,L,Re,s,em,ep in R:
        Mb,Mt,rb=hosts[h]; ge=host_ge(d,Mb,Mt,rb); M=U*L*Ms; a=Re*kpc
        out.append((n,h,d,L,Re,s,em,ep,sigma_jeans(M,a,g_own),sigma_jeans(M,a,lambda x:g_efe(x,ge)),sigma_jeans(M,a,lambda x:x)))
    return out
o2=run(2,rows)
print("%-16s %5s %8s %6s | %6s %6s %6s | %10s | %6s %6s"%("name","d","L","Re","TC","EFE","Newt","obs","zTC","zEFE"))
for o in o2:
    n,h,d,L,Re,s,em,ep,t,e,N=o
    print("%-16s %5.0f %8.1e %6.3f | %6.2f %6.2f %6.2f | %4.1f -%.1f+%.1f | %+6.1f %+6.1f"%(n,d,L,Re,t,e,N,s,em,ep,pull(t,s,em,ep),pull(e,s,em,ep)))
def summ(out,f):
    zt=np.array([pull(o[8],o[5],o[6],o[7]) for o in out if f(o)]); ze=np.array([pull(o[9],o[5],o[6],o[7]) for o in out if f(o)])
    return len(zt),(zt**2).sum(),(ze**2).sum(),np.median([o[8]/o[5] for o in out if f(o)]),np.median([o[9]/o[5] for o in out if f(o)])
groups={"M31 classical (L>1e5)":lambda o:o[1]=='M31' and o[3]>1e5,"M31 faint (L<1e5)":lambda o:o[1]=='M31' and o[3]<=1e5,
 "M31 all":lambda o:o[1]=='M31',"MW all":lambda o:o[1]=='MW',"MW+M31 all":lambda o:True,
 "MW+M31 excl Draco,UMi,CVnI":lambda o:o[0] not in("Draco","Ursa Minor","Canes Venatici I")}
for U in [2]:
    out=run(U,mw+rows)
    for g,f in groups.items():
        n,ct,ce,rt,re=summ(out,f); print("U=%d %-28s N=%2d chi2 TC=%7.1f EFE=%7.1f  med pred/obs TC=%.2f EFE=%.2f"%(U,g,n,ct,ce,rt,re))
Us=np.arange(0.5,8.01,0.25); cache={U:run(U,mw+rows) for U in Us}
for g,f in groups.items():
    for k,lab in [(8,"TC"),(9,"EFE")]:
        c=[sum(pull(o[k],o[5],o[6],o[7])**2 for o in cache[U] if f(o)) for U in Us]; i=int(np.argmin(c))
        print("best Ups %-28s %-3s=%.2f chi2=%.1f"%(g,lab,Us[i],c[i]))
print("\nM31 timing (v_f=1150 km/s, gap=4.73 ln(1e11/Mb) Myr, r_b=200):")
k=0
for o in o2:
    n,h,d,L,Re,s,em,ep,t,e,N=o; gap=4.73*np.log(1e11/(2*L)); arr=0.85*d
    if d<=200 and arr<gap:
        k+=1; print("  engulfed %-16s d=%5.0f gap=%5.1f arr=%5.1f Newt=%.2f obs=%.1f pull=%+.1f"%(n,d,gap,arr,N,s,pull(N,s,em,ep)))
print("  N engulfed=",k)
