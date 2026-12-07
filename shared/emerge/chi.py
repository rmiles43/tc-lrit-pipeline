import numpy as np
Z=lambda D:1+D+D**6/729; Q=lambda D:1-1/Z(D)
D=np.linspace(1e-4,60,600001)
s=D/Z(D); lam=Z(D)-1; QD=Q(D)*D
ds=np.gradient(s,D); dQD=np.gradient(QD,D)
long=dQD/ds
for d in [1,2,2.29,2.4,2.6,3,4,6,8,16]:
    i=np.argmin(abs(D-d)); print("D=%5.2f s=%.3f lam=%.3f long=d(lam s)/ds=%9.3f  ratio long/lam=%8.3f"%(D[i],s[i],lam[i],long[i],long[i]/lam[i]))
i=np.argmax(s); print("branch point D=%.3f  g_N/a0=QD=%.3f"%(D[i],QD[i]))
print("max d(QD)/dD=%.4f at D=%.3f -> beta<=%.4f"%(dQD.max(),D[np.argmax(dQD)],1/dQD.max()))
print("min d(QD)/dD (D>0.01)=%.4f, min Q=%.4f"%(dQD[D>0.01].min(),Q(D[D>0.01]).min()))
a0=8.626e-11
print("g at branch point = %.3g m/s^2"%(D[i]*a0))
# MW: where is g = 2.29 a0 ? use g = sqrt-ish: MW v~230 flat -> r = v^2/g
v=2.3e5; print("MW radius with g=2.29a0 (v=230): %.1f kpc"%(v**2/(2.294*a0)/3.086e19))
