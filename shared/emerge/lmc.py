import numpy as np
from orbits import *
exec(open('ufdrun.py').read().split('vf=1150')[0].split('from orbits import *')[1])
ML,aL=1.5e11,20.0
def accL(dx):  # Hernquist, dx = x - x_LMC
    r=np.linalg.norm(dx); return -G*ML/(r+aL)**2*dx/r
def accMW(dx): r=np.linalg.norm(dx); return -gmag(r)*dx/r
xL,vL=gc(80.894,-69.756,49.59,262.2,1.910,0.229)
tT=lookback(0.039); dt=0.25; n=int((tT+5)/dt); h=-dt*kms_kpcMyr
def run_all(sats):
    xM=np.zeros(3); vM=np.zeros(3); xl=xL.copy(); vl=vL.copy()
    S=[(x.copy(),v.copy()) for x,v in sats]
    hist=[[] for _ in S]; histL=[]
    def accs(xM,xl,S):
        aM=accL(xM-xl); al=accMW(xl-xM)
        aS=[accMW(x-xM)+accL(x-xl) for x,_ in S]
        return aM,al,aS
    aM,al,aS=accs(xM,xl,S)
    for i in range(n):
        vM=vM+0.5*h*aM; vl=vl+0.5*h*al; S=[(x,v+0.5*h*a) for (x,v),a in zip(S,aS)]
        xM=xM+h*vM; xl=xl+h*vl; S=[(x+h*v,v) for x,v in S]
        aM,al,aS=accs(xM,xl,S)
        vM=vM+0.5*h*aM; vl=vl+0.5*h*al; S=[(x,v+0.5*h*a) for (x,v),a in zip(S,aS)]
        histL.append(np.linalg.norm(xl-xM))
        for k,(x,v) in enumerate(S): hist[k].append((np.linalg.norm(x-xM),np.linalg.norm(x-xl), 0.5*np.sum((v-vl)**2)-G*ML/(np.linalg.norm(x-xl)+aL)))
    return np.array(histL),[np.array(hh) for hh in hist]
names=[];sats=[]
for line in sat.splitlines():
    nm,ra,de,d,vl_,pa,pd,L=line.split('|'); x,v=gc(*map(float,(ra,de,d,vl_,pa,pd))); names.append(nm); sats.append((x,v))
hL,H=run_all(sats)
print("LMC distance from MW: now %.0f, at z_T %.0f kpc, min %.0f"%(np.linalg.norm(xL),hL[-1],hL.min()))
print("%-15s %7s %7s %7s %6s %10s"%("name","rMW_zT","rLMC_zT","rLMCnow","peri#","LMC-bound@zT"))
for nm,hh in zip(names,H):
    r=hh[:,0]; mins=sum(1 for i in range(1,len(r)-1) if r[i]<r[i-1] and r[i]<r[i+1])
    print("%-15s %7.0f %7.0f %7.0f %6d %10s"%(nm,r[-1],hh[-1,1],hh[0,1],mins,"yes" if hh[-1,2]<0 else "no"))
