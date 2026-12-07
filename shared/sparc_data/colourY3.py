import numpy as np, marg as M
Y,fg,Cf,Cp,Np,Ag=np.load('colourY.npy',allow_pickle=True)
ys=10**np.arange(-1.3,0.41,0.01)
res={}
for n in Y:
    d=M.load(n); r=d[:,0]; v=d[:,1]; ev=d[:,2]
    vg2=np.sign(d[:,3])*d[:,3]**2; vst=d[:,4]**2+d[:,5]**2
    # max disc: largest Y with Newtonian baryons <= v_obs + 1 sigma at every radius
    ok=[np.all(np.sqrt(np.maximum(vg2+y*vst,0))<=v+ev) for y in ys]; ymax=ys[np.where(ok)[0].max()] if any(ok) else ys[0]
    out=[]
    for a in (0.862,1.25):
        M.a0=a*1e-10*3.086e19/1e6
        c=[np.sum(((np.sqrt(M.g_pl(np.maximum(vg2+y*vst,1e-6)/r)*r)-v)/ev)**2) for y in ys]; out.append(ys[int(np.argmin(c))])
    res[n]=(Y[n],ymax,out[0],out[1],fg[n])
a=np.array(list(res.values()))
def s(m,lab):
    lc=np.log10(a[m,0]); lt=np.log10(a[m,2]); lm=np.log10(a[m,1])
    print('%-22s N=%2d  colour Y med %.2f | TC needs (a0=0.862) med %.2f, (a0=1.25) med %.2f | max-disc Y med %.2f | log(colour/TC0.862) med %+.2f scatter %.2f | colour>maxdisc: %d | TC0.862 at max-disc edge: %d'%(
      lab,m.sum(),np.median(a[m,0]),np.median(a[m,2]),np.median(a[m,3]),np.median(a[m,1]),np.median(lc-lt),np.std(lc-lt),(a[m,0]>a[m,1]).sum(),(a[m,2]>=0.98*a[m,1]).sum()))
s(a[:,4]<0.5,'star-dominated f<0.5'); s(a[:,4]>=0.5,'gas-dominated'); s(a[:,4]>-1,'all')
# does the colour/TC ratio track colour?  (Spearman-like via ranks)
import scipy.stats as st
m=a[:,4]<0.5
print('star-dom: corr(log colourY, log TC-needed Y) rho=%.2f; corr(log colourY - log TCY, log colourY) rho=%.2f'%(st.spearmanr(a[m,0],a[m,2])[0],st.spearmanr(np.log10(a[m,0]/a[m,2]),a[m,0])[0]))
np.save('colourY3.npy',np.array([res],dtype=object),allow_pickle=True)
