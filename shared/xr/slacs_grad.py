# LCDM (AM halo) + IMF gradient: Upsilon(r) = Upsilon_Re * (r/Re)^-eta, capped at x=0.01 Re; d = normalisation of total M* (dex vs Chabrier)
import numpy as np, slacs, slacs_pre as S
from multiprocessing import Pool
rows=[l.split() for l in open('slacs.txt') if l.split()[8]=='0']
x=slacs.x; rho0=slacs.rho; ds=np.arange(-0.3,0.61,0.03)
def m3_eta(eta):
    rho=rho0*np.maximum(x,0.01)**-eta
    m=np.concatenate([[0],np.cumsum(0.5*(rho[1:]*x[1:]**3+rho[:-1]*x[:-1]**3)*np.diff(np.log(x)))])*4*np.pi
    return m/m[-1]
def one(args):
    r,eta,contract=args
    name,Re,sig,lc,ls,fcx,fs,gam,outl=r; Re=float(Re); sig=float(sig); lc=float(lc); M2obs=10**lc*0.320/(1-float(fcx))
    S.m3=m3_eta(eta); C=[]
    for d in ds:
        M2,s,_=S.predict(10**(lc+d),10**lc,Re,contract)   # light-weighted Jeans still uses Sersic light (slacs.rho)
        C.append((np.log10(M2/M2obs)/0.025)**2+(np.log10(s/sig)/0.025)**2)
    return min(C), ds[int(np.argmin(C))]
if __name__=='__main__':
    with Pool() as p:
        for contract in [False,True]:
            for eta in [0.0,0.2,0.4,0.6,0.8]:
                o=p.map(one,[(r,eta,contract) for r in rows])
                print('contract=%-5s eta=%.1f  chi2 %.1f  median d %+.2f'%(contract,eta,sum(a for a,b in o),np.median([b for a,b in o])))
