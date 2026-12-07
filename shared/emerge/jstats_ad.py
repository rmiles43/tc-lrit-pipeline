import sys, csv, numpy as np
KIND=sys.argv[1]; A0=float(sys.argv[2])
exec(open('sats_ad_hdr.py').read())
J.a0=A0*1e-10
rows=[x for x in J.rows if x[1]=='MW']
for r in csv.DictReader(open('data/dwarf_m31.csv')):
    if r['host']!='m_031' or r['confirmed_galaxy']!='1' or not r['vlos_sigma'] or r['key'] in ('m_032','ic_0010','lgs_3'): continue
    rows.append((r['name'],'M31',float(r['distance_host']),10**(-0.4*(float(r['M_V'])-4.83)),float(r['rhalf_sph_physical'])/1e3,float(r['vlos_sigma']),float(r['vlos_sigma_em']),float(r['vlos_sigma_ep'])))
J.rows[:]=rows
pull=J.pull
groups={"MW classical":lambda o:o[1]=='MW' and o[3]>1e5,"MW ultra-faint":lambda o:o[1]=='MW' and o[3]<=1e5,"M31":lambda o:o[1]=='M31',
        "All":lambda o:True,"All excl":lambda o:o[0] not in("Draco","Ursa Minor","Canes Venatici I")}
out=J.run(2)
print(f"== {KIND} a0={A0}, Ups=2, N={len(out)}")
for g,f in groups.items():
    s=[o for o in out if f(o)]
    zt=np.array([pull(o[8],o[5],o[6],o[7]) for o in s]); ze=np.array([pull(o[9],o[5],o[6],o[7]) for o in s])
    print("  %-16s N=%2d chi2 noEFE %6.0f EFE %6.0f | med noEFE %.2f EFE %.2f"%(g,len(s),(zt**2).sum(),(ze**2).sum(),np.median([o[8]/o[5] for o in s]),np.median([o[9]/o[5] for o in s])))
for n in ("Draco","Ursa Minor","Canes Venatici I","Andromeda V","Andromeda VI","Antlia II","NGC 147","Fornax","Crater II"):
    for o in out:
        if o[0]==n: print("  %-16s pred %.2f (EFE %.2f) obs %.2f  pull %+.1f (EFE %+.1f)"%(n,o[8],o[9],o[5],pull(o[8],o[5],o[6],o[7]),pull(o[9],o[5],o[6],o[7])))
Us=np.arange(0.5,8.01,0.25); cache={U:J.run(U) for U in Us}
for g in ("All","All excl","MW ultra-faint"):
    f=groups[g]
    for k,lab in [(8,"noEFE"),(9,"EFE")]:
        c=[sum(pull(o[k],o[5],o[6],o[7])**2 for o in cache[U] if f(o)) for U in Us]; i=int(np.argmin(c))
        print("  best Ups %-15s %-5s = %.2f chi2=%.0f"%(g,lab,Us[i],c[i]))
