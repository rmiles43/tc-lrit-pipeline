exec(open('exact_lat.py').read())
ks=np.geomspace(0.3,60,60)
def profile(s0):
    P=np.array([T(k,s0)**2 for k in ks]); d=1-P
    run=np.maximum.accumulate(d)             # largest deficit at or below each k
    k1=ks[np.argmax(run>0.01)] if (run>0.01).any() else np.nan
    k25=ks[np.argmax(run>0.25)] if (run>0.25).any() else np.nan
    return run,k1,k25
rows=[]
for s0 in (1e-24,1e-23,3e-23,1e-22,3e-22,1e-21,3e-21,1e-20,1e-19,1e-18,1e-17):
    run,k1,k25=profile(s0); af=make_cs2(s0)[1]
    kform=H0*np.sqrt(Or)/(c*af)/h
    r=(s0,1/af-1,kform,np.interp(5,ks,run),np.interp(10,ks,run),np.interp(20,ks,run),k1,k25)
    rows.append(r); print("s0=%.0e z_f=%.3g k_form=%.3g | max deficit k<=5:%.3g k<=10:%.3g k<=20:%.3g | k(1%%)=%.3g k(25%%)=%.3g"%r)
np.save('rows_lat.npy',np.array(rows))
