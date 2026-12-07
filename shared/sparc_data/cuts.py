import numpy as np
cat={}
for line in open('6c048959-SPARC_Lelli2016c.mrt').read().splitlines()[98:]:
    p=line.split()
    if len(p)<18: continue
    try: cat[p[0]]=dict(T=int(p[1]),D=float(p[2]),eD=float(p[3]),fD=int(p[4]),i=float(p[5]),ei=float(p[6]),Vf=float(p[15]),Q=int(p[17]))
    except ValueError: pass
def L(f): o=np.load(f,allow_pickle=True); return {r[0]:(float(r[1]),float(r[2])) for r in o}
T,F,S=L('ic2_tc_f0.03.npy'),L('ic2_nfw_f0.03.npy'),L('ic2_shmr_f0.03.npy')
names=sorted(T)
gap={n:T[n][0]-S[n][0] for n in names}
worst=sorted(names,key=lambda n:-gap[n])[:15]
print("15 worst vs tied LCDM (chi2 TC - chi2 tied):")
print("%-10s %6s %3s %6s %5s %3s %5s %4s %3s %5s %4s"%("galaxy","gap","T","D","eD/D","fD","i","e_i","Q","Vflat","N"))
for n in worst:
    c=cat[n]; print("%-10s %6.0f %3d %6.1f %5.2f %3d %5.1f %4.1f %3d %5.1f %4d"%(n,gap[n],c['T'],c['D'],c['eD']/c['D'],c['fD'],c['i'],c['ei'],c['Q'],c['Vf'],T[n][1]))
print("sample medians: e_i %.1f, eD/D %.2f, frac Q=1 %.2f, frac i>80 %.2f, frac fD=1 %.2f"%(np.median([cat[n]['ei'] for n in names]),np.median([cat[n]['eD']/cat[n]['D'] for n in names]),np.mean([cat[n]['Q']==1 for n in names]),np.mean([cat[n]['i']>80 for n in names]),np.mean([cat[n]['fD']==1 for n in names])))
cuts={
 "none":lambda c:True,
 "Q = 1 (high quality only)":lambda c:c['Q']==1,
 "i <= 80 (no edge-on)":lambda c:c['i']<=80,
 "e_i <= 5 deg":lambda c:c['ei']<=5,
 "e_D/D <= 0.2":lambda c:c['eD']/c['D']<=0.2,
 "not Hubble-flow distance":lambda c:c['fD']!=1,
 "Q = 1 and i <= 80":lambda c:c['Q']==1 and c['i']<=80,
 "i <= 80 and e_i <= 5":lambda c:c['i']<=80 and c['ei']<=5,
}
print("\n%-28s %4s %5s %6s %6s %6s %8s %8s %9s"%("cut","ngal","Npts","chiTC","chiTie","chiFree","dBIC_tie","dBIC_free","n_worst_in"))
out={}
for lab,f in cuts.items():
    sel=[n for n in names if f(cat[n])]
    t=sum(T[n][0] for n in sel); s=sum(S[n][0] for n in sel); fr=sum(F[n][0] for n in sel)
    lnN=sum(np.log(T[n][1]) for n in sel); Nt=sum(T[n][1] for n in sel); g=len(sel)
    bT=t+3*lnN+np.log(Nt); bS=s+3*lnN+6*np.log(Nt); bF=fr+5*lnN
    out[lab]=(g,Nt,t,s,fr,bT-bS,bT-bF)
    print("%-28s %4d %5d %6.0f %6.0f %7.0f %8.0f %9.0f %6d/15"%(lab,g,Nt,t,s,fr,bT-bS,bT-bF,sum(n in sel for n in worst)))
np.save('cuts_out.npy',out,allow_pickle=True)
