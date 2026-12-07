import numpy as np
Zf=lambda D:1+D+D**6/729
Dg=np.logspace(-7,5,200001); Yg=(1-1/Zf(Dg))*Dg
ystar=float(np.interp(2.29,Dg,Yg))
dsim=lambda y:(np.sqrt(y*y+4*y)-y)/2
def deficit(y,s):
    y=np.maximum(np.asarray(y,float),1e-12); D=np.exp(np.interp(np.log(y),np.log(Yg),np.log(Dg)))
    asc=np.where(y<ystar,D-y,0.657)
    ext=np.where(y<ystar,asc,0.657+dsim(y)-dsim(ystar))
    return np.minimum(ext,s)
def nu_s(y,s): y=np.maximum(np.asarray(y,float),1e-12); return 1+deficit(y,s)/y
if __name__=='__main__':
    for s in (0.5,0.657,0.8,0.96):
        print(s,[round(float(deficit(y,s)),3) for y in (0.1,0.5,1,1.64,3,10,100)])
