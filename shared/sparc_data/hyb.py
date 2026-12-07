import numpy as np
exec(open('latL.py').read().rsplit("if __name__",1)[0])
Dl,Ql=np.load('latlaw.npy')
def lawH(wkind,L=1.0):
    D=np.logspace(-4,2.5,6000)
    Qs=1-1/(1+D+D**6/729)
    ql=np.interp(D,Dl,Ql); defl=D*(1-ql)
    hi=D>Dl[-1]; defl[hi]=Dl[-1]*(1-Ql[-1])          # hold lattice deficit beyond coexistence
    pp=1-np.exp(-2*D/3); pc=2*np.sin(np.pi/18)
    perc=np.where(pp>pc,np.clip((pp-pc)/(1-pc),0,1)**(5/36),0.0)
    w={'D/3':1-np.exp(-D/3),'D':1-np.exp(-D),'perc':perc}[wkind]
    dmix=(1-w)*D/(1+D+D**6/729)+w*defl
    dmix=np.minimum(dmix,L)
    y=D-dmix; o=np.argsort(y); y=y[o]; g=D[o]
    yy=np.logspace(-4,4,4000); return yy,np.interp(yy,y,g,right=None) if False else (yy,np.where(yy<=y[-1],np.interp(yy,y,g),yy+L))[1]
if __name__=='__main__':
    import sys
    for wk in sys.argv[1:]:
        yy,g=lawH(wk); 
        print(wk,"nu at y=0.1,1,3:",[round(float(np.interp(v,yy,g)/v),3) for v in (0.1,1,3)],flush=True)
        tot,Ym,rb=fitall(yy,g)
        print(f"hybrid w=1-exp(-{wk}) + cap 1.0: SPARC chi2+prior={tot:8.0f} (single 12358, lattice+cap 12105) median Y={Ym:.2f} resid "+" ".join("%+.3f"%x for x in rb),flush=True)
