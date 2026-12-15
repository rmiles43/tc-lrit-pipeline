import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, sys, os, pickle
import matplotlib, matplotlib.ticker; matplotlib.use('Agg'); import matplotlib.pyplot as plt
W0=WORK; OUT=W0+'/figs'
K1,K2,K3,K4,GR='#257de0','#f47230','#00b894','#f2a600','#8a8a8a'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6,
                     'lines.linewidth':2,'legend.frameon':False,'figure.dpi':150,'axes.edgecolor':'#9a9a9a','axes.labelcolor':'#333','xtick.color':'#555','ytick.color':'#555'})
which=sys.argv[1:] or ['I0','I1','I2','I4','I5','I6','I7','II1','II2','II3','II4','III1','IV1','IV2','IV3']
def save(f,n): f.tight_layout(); f.savefig(f'{OUT}/{n}.png'); plt.close(f); print('saved',n,flush=True)
e=np.e
if 'I1' in which:
    D=np.linspace(0.05,20,800); Dl,go=np.load(W0+'/a0/lat_fopen.npy')
    f,ax=plt.subplots(figsize=(6,3.8))
    ax.axvspan(3.724,3*e,color='#f3f3f3',zorder=0); ax.text((3.724+3*e)/2,0.6,'forbidden\nband',ha='center',fontsize=8,color='#666')
    Dc=D[D>3]; ax.plot(Dc,6*np.log(Dc/3),color=K1,label='closed lattice, 6 ln(D/3)')
    ax.plot(Dl,go,color=K3,ls='--',label='open lattice')
    ax.plot(D,(2/e)*D,color=K2,lw=1.5,label='μD, μ = 2/e')
    ax.plot([3*e],[6],'o',color=K1,ms=7,mec='white',mew=1.5); ax.annotate('dust point D₀ = 3e',(3*e,6),(10.5,3.2),fontsize=9,arrowprops=dict(arrowstyle='-',color='#777'))
    ax.axvline(6*e,color=GR,lw=1,ls=':'); ax.text(6*e+0.2,1,'causal limit 6e',fontsize=8,color='#555')
    ax.set_xlim(0,20); ax.set_ylim(0,14); ax.set_xlabel('registration rate D'); ax.set_ylabel('ln Z per element'); ax.legend(loc='upper left',fontsize=8)
    ax.set_title('The dust point is where μD touches the closed-lattice free energy',fontsize=9,loc='left'); save(f,'I1_dust_point')
if 'I2' in which:
    sys.path.insert(0,W0+'/pipeline/paper1'); import params as P
    a=np.logspace(-16,0,800)
    def w_of(a,af):
        u=0.5*af**3/a**3; w=np.where(u<0.5,np.where(u<1e-3,u/2+5*u*u/12,(1/(1-np.minimum(u,0.49))-1+np.log1p(-np.minimum(u,0.49)))/(-np.log1p(-np.minimum(u,0.49)))),1/3)
        return np.where(a<af,1/3,w)
    f,ax=plt.subplots(figsize=(6,3.8))
    for af,lab,col,ls in ((1/(1+P.ZF),f'formation model (z_f = {P.ZF/1e15:.1f} × 10¹⁵)',K1,'-'),(6.4e-8,'small-scale bound (a_f = 6.4 × 10⁻⁸)',K2,'--')):
        ax.loglog(a,w_of(a,af),color=col,ls=ls,label=lab)
    ax.axvline(1/1090,color=GR,lw=1,ls=':'); ax.text(1/1090*1.5,1e-45,'recombination',fontsize=8,color='#555',rotation=90,va='bottom')
    ax.axhline(2.4e-3,color=K3,lw=1.2,ls='-.'); ax.text(3e-6,1e-5,'Planck limit on w (99.7%)',fontsize=8,color='#333')
    ax.set_ylim(1e-50,1); ax.set_xlabel('scale factor a'); ax.set_ylabel('equation of state w  (c_s² ≈ 2w)'); ax.legend(loc='lower left',fontsize=8)
    ax.set_title('Both formation histories stay far below the Planck limit on w',fontsize=9,loc='left'); save(f,'I2_w_of_a')
if 'II1' in which or 'II2' in which or 'IV2' in which:
    sys.path.insert(0,W0+'/xr/ad'); sys.path.insert(0,W0+'/xr'); os.chdir(W0+'/xr')
    import adlaw as AL, traffic2 as T, mwshape as Wm, v1sim as V; AL.setlaw(0.862,'adopted')
if 'II1' in which:
    S=Wm.build(7e10,1e12,10); r=S['r']; cap=S['Mph']; Md=S['Mdm']; Mconv=Md[r<=1000][-1] if np.any(r<=1000) else Md[-1]
    Mconv=np.interp(S['R200'],r,Md); rb=r[np.argmin(abs(cap-Mconv))]
    f,ax=plt.subplots(figsize=(6,3.8))
    ax.plot(r,cap/1e11,color=K1,label='capacity filled from the centre, M_cap(<r)')
    ax.plot(r,Md/1e11,color=K2,ls='--',label='droplets before the switch, M_d(<r)')
    ax.axhline(Mconv/1e11,color=GR,lw=1.2,ls=':'); ax.text(8,Mconv/1e11+0.25,'converted charge M_conv',fontsize=8,color='#555')
    ax.plot([rb],[Mconv/1e11],'o',color=K1,ms=7,mec='white',mew=1.5); ax.annotate(f'end state r_b ≈ {rb:.0f} kpc',(rb,Mconv/1e11),(130,4),fontsize=9,arrowprops=dict(arrowstyle='-',color='#777'))
    ax.set_xscale('log'); ax.set_xlim(5,400); ax.set_ylim(0,14); ax.set_xlabel('radius r (kpc)'); ax.set_ylabel('enclosed mass (10¹¹ M☉)'); ax.legend(loc='upper left',fontsize=8)
    ax.set_title('Fig. 1  The bathtub: open charge fills capacity until it is spent (Milky Way model)',fontsize=9,loc='left'); save(f,'II1_bathtub')
if 'II2' in which:
    f,ax=plt.subplots(figsize=(6,3.8)); ts=np.array([0.02,0.06,0.1,0.2,0.3,0.4,0.443,0.51,0.65,0.81,0.965,1.2,1.5,2.0])
    for Mh,col,ls in ((1.0e12,K1,'-'),(1.2e12,K2,'--'),(1.5e12,K3,'-.')):
        S=Wm.build(7e10,Mh,Wm.cD(Mh)); P=V.prep(S,N=10000,seed=4,rsamp=3.0)
        rw=[V.run(S,t,vf=825.,P=P)['rw'] for t in ts]; ax.plot(ts,rw,color=col,ls=ls,marker='o',ms=3,label=f'M₂₀₀ = {Mh/1e12:.1f} × 10¹² M☉')
    ax.plot(ts,825*1.0227*ts,color=GR,lw=1,ls=':'); ax.text(0.12,150,'free front at v_f',fontsize=8,color='#555')
    ax.axvline(0.443,color='#333',lw=1); ax.text(0.46,10,'today (z_T = 0.031)',fontsize=8)
    ax.set_xlim(0,2.05); ax.set_ylim(0,220); ax.set_xlabel('time since the switch (Gyr)'); ax.set_ylabel('filled edge r_w (kpc)'); ax.legend(loc='upper right',fontsize=8)
    ax.set_title('The Milky Way wall: fast to 50 kpc, then paced by the infall of closed charge',fontsize=9,loc='left'); save(f,'II2_wall_timeline')
if 'III1' in which:
    os.chdir(W0+'/a0'); sys.path.insert(0,W0+'/a0')
    src=open(W0+'/lam/exact_horizon.py').read().split("print()\nfor e in")[0]
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()): exec(src)
    f,ax=plt.subplots(figsize=(6,3.8))
    for eps,col in ((16.31,K1),(17.69,K2)):
        a=eps-delta; g=a*Wm-b*nn+c; gS=g.copy()
        for n_ in range(1,35):
            Z=sum(cnt*np.exp(-(a*w)) for w,cnt in sc[n_].items()); gS[n_-1]=-np.log(Z)-b*n_+c
        Sl=np.array([np.log(sum(cnt*np.exp(-a*(w-min(sc[m]))) for w,cnt in sc[m].items())) for m in range(20,35)]); p=np.polyfit(np.arange(20,35),Sl,1); gS[34:]-=np.polyval(p,nn[34:])
        ax.plot(nn,g,color=col,lw=1.2,ls='--',alpha=0.8); ax.plot(nn,gS,color=col,label=f'ε = {eps}: compact (dashed), with shape entropy (solid)')
    ax.axhline(lnR+2.2,color=GR,lw=1,ls=':'); ax.text(85,lnR+4,'barrier Λ requires',fontsize=8,color='#555')
    ax.set_xlim(0,120); ax.set_ylim(0,130); ax.set_xlabel('cluster size n (triangles)'); ax.set_ylabel('free energy G(n) (nats)'); ax.legend(loc='lower right',fontsize=8)
    ax.set_title('Fig. 1  Exact cluster free energies at the causal limit (strips 7 wide)',fontsize=9,loc='left'); save(f,'III1_barrier')
if 'IV1' in which:
    os.chdir(W0+'/sparc_data'); sys.path.insert(0,W0+'/sparc_data'); import marg as M
    src=open('hyb.py').read(); exec(src[:src.index("if __name__=='__main__'")]); yy,gg=lawH('D',L=0.8)
    names=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
    conv=1e6/3.0857e19/0.862e-10; gb=[];go=[]
    for n in names:
        d=M.load(n); r=d[:,0]; vb2=np.sign(d[:,3])*d[:,3]**2+0.5*d[:,4]**2+0.7*d[:,5]**2; ok=vb2>0
        gb+=list(vb2[ok]/r[ok]*conv); go+=list(d[ok,1]**2/r[ok]*conv)
    gb=np.array(gb); go=np.array(go); pred=np.interp(gb,yy,gg); res=np.log10(go/pred)
    f,(ax,ax2)=plt.subplots(2,1,figsize=(6,5.2),sharex=True,gridspec_kw={'height_ratios':[3,1.3]})
    ax.loglog(gb,go,'o',ms=2,color='#9dc8f7',alpha=0.5,mec='none',label=f'SPARC, 153 galaxies ({len(gb)} points), M/L 0.5 disc, 0.7 bulge')
    x=np.logspace(-3,2.5,300); ax.loglog(x,np.interp(x,yy,gg),color=K1,label='TC adopted law, a₀ = 0.862'); ax.loglog(x,x,color=GR,lw=1,ls=':',label='Newton')
    ax.set_ylabel('g_obs / a₀'); ax.legend(loc='upper left',fontsize=8); ax.set_xlim(1e-3,3e2); ax.set_ylim(5e-3,3e2)
    bins=np.logspace(-3,2.3,22); bc=np.sqrt(bins[1:]*bins[:-1]); med=[np.median(res[(gb>a)&(gb<b)]) if np.sum((gb>a)&(gb<b))>10 else np.nan for a,b in zip(bins[:-1],bins[1:])]
    ax2.semilogx(gb,res,'o',ms=2,color='#9dc8f7',alpha=0.4,mec='none'); ax2.semilogx(bc,med,color=K1,marker='o',ms=3); ax2.axhline(0,color=GR,lw=1)
    ax2.set_ylim(-0.4,0.4); ax2.set_xlabel('g_bar / a₀'); ax2.set_ylabel('residual (dex)')
    ax.set_title('Fig. 1  Radial acceleration relation and residuals at catalogue M/L',fontsize=9,loc='left'); save(f,'IV1_sparc_rar')
if 'IV2' in which:
    r=None; best=(1e9,None)
    W=Wm; exec(open(os.path.join(_tclrit_repo(),'paper4/mw/chi_new.py')).read().split('for a0 in')[0].split('G=T.G')[1])   # v1: the particle model of zt58.py
    S=Wm.build(7e10,1.2e12,Wm.cD(1.2e12)); M,rw=v1(S,0.443,825.); r=S['r']; chiTC=Wm.chi(M,r,((7e10-6.5e10)/0.5e10)**2)   # z_T = 0.031, best fit of zt58.py
    S0=Wm.build(7e10,1e12,10,ac=False); Mtc=S0['Mtc']
    bl=(1e9,None)
    S2=Wm.build(6.5e10,1.0e12,11,ac=False); ML=S2['Mb']+S2['Mdm']/T.fc; bl=(Wm.chi(ML,S2['r']),ML,S2['r'])
    f,ax=plt.subplots(figsize=(6,3.8))
    ax.plot(r,M/1e11,color=K1,label=f'TC with the wall (z_T = 0.031), χ² = {chiTC:.1f}'); ax.plot(S0['r'],Mtc/1e11,color=K1,ls=':',lw=1.5,label='TC with no wall, χ² = 21.3')
    ax.plot(bl[2],bl[1]/1e11,color=K2,ls='--',label=f'ΛCDM, free concentration, χ² = {bl[0]:.1f}')
    for x,m,e_,lab in Wm.data: ax.errorbar(x,m,e_,fmt='o',color='#333',ms=4,capsize=0,lw=1)
    ax.axvline(rw,color=GR,lw=1,ls='-.'); ax.text(rw+2,1,f'wall {rw:.0f} kpc',fontsize=8,color='#555')
    ax.set_xlim(10,130); ax.set_ylim(0,11); ax.set_xlabel('radius (kpc)'); ax.set_ylabel('enclosed mass (10¹¹ M☉)'); ax.legend(loc='upper left',fontsize=8)
    ax.set_title('Milky Way enclosed mass: data (DESI, Bird et al., Deason et al., H3) and models',fontsize=9,loc='left'); save(f,'IV2_mw_mass')
if 'IV3' in which:
    os.chdir(W0); src=open('lens/wall_ratios.py').read().split('if __name__=="__main__":')[0]; exec(src)
    Rg=np.geomspace(30,2000,40); f,axs=plt.subplots(1,2,figsize=(8,3.6),sharey=True)
    for ax,zl in zip(axs,(0.01,0.02)):
        s=setup(zl,fbp=0.035); rw=vf_kpc_Gyr*(age(zl)-age(0.037)); Mt=tc_wall(s['Mp'],s['Mdm'],rw)[0]
        rich=dsig(s['Mr']+s['Mdm'],Rg)
        ax.plot(Rg,dsig(Mt,Rg)/rich,color=K1,label='TC (wall, edge shell)'); ax.plot(Rg,dsig(s['Mp']+s['Mdm'],Rg)/rich,color=K2,ls='--',label='ΛCDM')
        ax.plot(Rg,dsig(mond(s['Mp']),Rg)/dsig(mond(s['Mr']),Rg),color=K3,ls='-.',label='MOND (poor/rich, both MOND)')
        ax.axvline(rw,color=GR,lw=1,ls=':'); ax.text(rw*1.05,1.05,f'r_w = {rw:.0f} kpc',fontsize=8,color='#555')
        ax.set_xscale('log'); ax.set_xlabel('projected radius R (kpc)'); ax.set_title(f'lens z = {zl}',fontsize=9); ax.axhline(0,color='#ccc',lw=0.8)
    axs[0].set_ylabel('gas-poor / gas-rich ΔΣ'); axs[0].set_ylim(0,1.25); axs[1].legend(loc='lower left',fontsize=7.5)
    f.suptitle('Fig. 3  Predicted lensing ratio, typical gas-poor groups (3.5% baryons), group epoch z_T = 0.037',fontsize=9,x=0.01,ha='left'); save(f,'IV3_lensing_ring')

if 'I0' in which:
    Dl,go=np.load(W0+'/a0/lat_fopen.npy'); mu=2/e
    m=(Dl>0.12)&(Dl<5.5); Do=Dl[m]; L=go[m]
    d1=np.gradient(L,Do); d2=np.gradient(d1,Do); cso=(mu-d1)/(Do*(-d2))
    Dc=np.linspace(6/mu,6*e,300); csc=mu*Dc/6-1
    f,(a1,a2)=plt.subplots(2,1,figsize=(6.4,5.6),sharex=True,gridspec_kw={'height_ratios':[1.1,1]})
    bands=((0.1,0.226,'#ececec','ghost'),(0.226,0.66,'#dff5ee','open:\ncausal'),(0.66,3.724,'#fde8dc','open:\nfaster than light'),(3.724,3*e,'#ececec','forbidden'),(3*e,6*e,'#e2eefb','condensate'))
    for ax in (a1,a2):
        for lo,hi,c,_ in bands: ax.axvspan(lo,hi,color=c,zorder=0,lw=0)
        ax.set_xscale('log'); ax.set_xlim(0.1,20)
    for lo,hi,c,t in bands: a2.text(np.sqrt(lo*hi),-0.85,t,ha='center',va='bottom',fontsize=7,color='#555')
    Dcl=np.linspace(3.724,20,300); a1.plot(Dcl,6*np.log(Dcl/3),color=K1,label='closed lattice'); Dlo=np.linspace(3,3.724,50); a1.plot(Dlo,6*np.log(Dlo/3),color=K1,lw=1,ls=':')
    a1.plot(Dl[Dl>0.1],go[Dl>0.1],color=K3,ls='--',label='open lattice')
    a1.axhline(0,color=GR,lw=1.2,label='empty plate (D = 0): ln Z = 0')
    a1.plot(np.linspace(0.1,20,200),mu*np.linspace(0.1,20,200),color=K2,lw=1.4,label='μD, μ = 2/e')
    a1.set_ylim(-1,13); a1.set_ylabel('ln Z per element'); a1.legend(loc='upper left',fontsize=7.5)
    a1.set_title('Phases of the plate on the temporal branch (μ = 2/e)',fontsize=9,loc='left')
    a2.plot(Do[(Do>0.226)&(Do<3.724)],cso[(Do>0.226)&(Do<3.724)],color=K3,ls='--',label='open plate')
    a2.plot(Dc,csc,color=K1,label='closed condensate')
    a2.axhline(1,color=GR,lw=1,ls=':'); a2.text(0.105,1.04,'c_s² = 1',fontsize=7.5,color='#555')
    a2.set_ylim(-0.9,2.2); a2.set_ylabel('sound speed c_s²'); a2.set_xlabel('registration rate D (log scale)')
    a2.set_xticks([0.1,0.226,0.66,1,3.724,3*e,6*e]); a2.set_xticklabels(['0.1','0.23','0.66','1','3.72','3e','6e'],fontsize=8)
    a2.legend(loc='upper left',fontsize=7.5); save(f,'I0_phase_diagram')
if 'I4' in which:
    P1=_os.path.join(_tclrit_repo(),'paper1'); sys.path.insert(0,P1); src=open(P1+'/droplet_N.py').read(); g={}; exec(src.split('for mu,lab in')[0],g); drop=g['drop']
    Ns=np.logspace(0,12,121); mu=2/e
    f,ax=plt.subplots(figsize=(6,3.8))
    for sg,col,lab,lw in ((17.41*0.5,K3,'g = 0.5',1.4),(17.41,K1,'computed wall, g = 1 (s = 17.4)',2.2),(17.41*2,K2,'g = 2',1.4)):
        r=[drop(N,mu,sg) for N in Ns]; E=np.array([x[1] for x in r]); cap=np.array([x[4] for x in r])
        ax.loglog(Ns[~cap],E[~cap],color=col,lw=lw,label=lab); ax.loglog(Ns[cap],E[cap],color=col,lw=1,ls=':')
        i=np.argmax(~cap); ax.plot(Ns[i],E[i],'o',color=col,ms=5,mec='white',mew=1)
    ax.axhline(3*e,color=GR,lw=1,ls='--'); ax.text(3e3,3*e*1.06,'bulk limit D₀ = 3e',fontsize=8,color='#555',va='bottom')
    ax.text(1.5,240,'dotted: interior at the causal limit (excluded)',fontsize=7.5,color='#555')
    ax.set_xlabel('charges per droplet N'); ax.set_ylabel('energy per charge (units of M)'); ax.set_ylim(7,400)
    ax.legend(loc='upper right',fontsize=8); ax.set_title('Droplet energy per charge; dots mark the smallest causal droplet',fontsize=9,loc='left')
    save(f,'I4_droplet_energy')

if 'I5' in which or 'I6' in which:
    sys.path.insert(0,W0+'/pipeline/paper1'); import params as P
if 'I5' in which:
    # Figure 5: sigma/m of the scalar realization against velocity, with the data of the Section 7 table (rebuilt 2026-12-06)
    hbarc_cm=0.19733e-13; GeV_g=1.783e-24
    def sm(v,mu=2/e,mc=P.MC):
        a=216/(4*np.pi*mu**4*mc); k=mc*(v/3e5)/2
        return 8*np.pi*(a*hbarc_cm)**2/(1+(k*a)**2)/(mc*GeV_g)
    v=np.logspace(1,4,300)
    f,ax=plt.subplots(figsize=(6.4,4.0))
    lo,hi=sm(v,mc=P.MC*1.012),sm(v,mc=P.MC/1.012)   # +/-1.2% in m_c (sigma/m ~ m_c^-3)
    ax.fill_between(v,lo,hi,color=K1,alpha=0.25,lw=0)
    ax.loglog(v,sm(v),color=K1,label=f'plateau: transfer decouples above the crossover, m_c = {P.MC:.2f} GeV')
    ax.loglog(v,sm(v,mc=6.97),color=GR,ls=':',lw=1.5,label='decoupling at sphaleron freeze-out, m_c = 6.97 GeV')
    ax.loglog(v,sm(v,mc=8.45),color=K3,ls='-.',lw=1.2,label='decoupling at T_D = 60 GeV, m_c = 8.45 GeV')
    ax.loglog(v,sm(v,mc=4.90),color=K2,ls='--',lw=1.5,label='no transfer, m_c = 4.90 GeV (illustrative: if unbound)')
    ax.add_patch(plt.Rectangle((35,1),35,1,color='#cccccc',alpha=0.7,lw=0)); ax.text(52,2.25,'dwarf cores\n(preferred)',ha='center',fontsize=7.5,color='#444')
    D='#333333'
    for x,y,dn,up in ((1150,0.5,0.2,0.2),(1550,0.19,0.09,0.09)):
        ax.errorbar(x,y,yerr=[[dn],[up]],fmt='o',color=D,ms=4,lw=1,capsize=0)
    ax.plot([],[],color='#c0392b',lw=1.2,label='cluster strong lensing (Andrade et al. 2022)')
    for x,y,c in ((1460,0.13,'#c0392b'),(900,1.0,D),(4700,0.7,D)):
        ax.errorbar(x,y,yerr=[[y*0.35],[0]],fmt='_',color=c,ms=9,lw=1)
        ax.annotate('',(x,y*0.62),(x,y),arrowprops=dict(arrowstyle='-|>',color=c,lw=1,mutation_scale=7))
    for x,y,t,ha in ((1230,0.5,' groups','left'),(1650,0.26,' relaxed clusters','left'),(840,1.0,'halo shapes ','right'),(4700,0.78,'Bullet','center')):
        ax.text(x,y,t,fontsize=7,color='#555',ha=ha,va='bottom' if ha=='center' else 'center')
    ax.errorbar(500,0.146,yerr=[[0.021],[0.020]],xerr=[[240],[200]],fmt='D',color='#7d3c98',ms=3.5,lw=1,capsize=0)
    ax.text(500,0.19,'groups, X-ray shapes\n(face value)',fontsize=6.5,color='#7d3c98',ha='center',va='bottom')
    for x,y,c,t in ((2000,0.12,'#7f8c8d','BCG wobbles (68%) '),(2600,1.0,D,'weak lensing')):
        ax.errorbar(x,y,yerr=[[y*0.35],[0]],fmt='_',color=c,ms=9,lw=1)
        ax.annotate('',(x,y*0.62),(x,y),arrowprops=dict(arrowstyle='-|>',color=c,lw=1,mutation_scale=7))
        ax.text(x*1.08,y*0.9,t,fontsize=6.5,color=c,ha='left',va='center') if y<0.5 else ax.text(x*1.06,y*1.02,t,fontsize=6.5,color=c,ha='left',va='bottom')
    ax.errorbar(1460,0.082,yerr=[[0.021],[0.027]],fmt='s',color='#c0392b',ms=3.5,lw=1,capsize=0)
    ax.text(1380,0.082,'posterior 0.082 ',fontsize=7,color='#c0392b',ha='right',va='center')
    ax.text(1380,0.135,'95% < 0.13 ',fontsize=7,color='#c0392b',ha='right',va='center')
    ax.fill_between([1000,2200],0.055,0.095,color='#888888',alpha=0.18,lw=0)
    ax.text(2300,0.06,' joint fit (68%)',fontsize=7,color='#555',ha='left',va='center')
    ax.set_xlim(20,8000); ax.set_ylim(0.01,30)
    ax.set_xlabel('relative velocity v_rel (km/s)'); ax.set_ylabel('σ/m (cm²/g)')
    ax.legend(loc='upper left',bbox_to_anchor=(0.22,1.0),fontsize=7.2)
    save(f,'I5_sigma_velocity')
if 'I6' in which:
    # Figure 4: sigma/m against the transfer decoupling temperature, from crossover_scan.txt (rebuilt 2026-12-06)
    sys.path.insert(0,W0+'/pipeline/paper1'); import crossover as C
    d=np.loadtxt(W0+'/pipeline/paper1/crossover_scan.txt')
    T=np.geomspace(15,P.TF,120); S=np.array([C.sm(C.selfcons(t)[1]) for t in T])
    lo=np.interp(T,d[:,0],d[:,5]/d[:,3])*S; hi=np.interp(T,d[:,0],d[:,6]/d[:,3])*S
    f,ax=plt.subplots(figsize=(6.4,3.8))
    ax.axhspan(0.055,0.095,color='#888888',alpha=0.18,lw=0); ax.text(18,0.0725,'joint fit, 68%',fontsize=7.5,color='#555',va='center')
    ax.axvspan(157,162,color=K4,alpha=0.25,lw=0); ax.text(165,0.008,'crossover',fontsize=7.5,color='#7a5c00')
    ax.axvline(C.TSTAR,color=GR,lw=1,ls=':'); ax.text(C.TSTAR*0.97,0.008,'sphaleron\nfreeze-out',fontsize=7.5,color='#555',ha='right')
    ax.fill_between(T,lo,hi,color=K1,alpha=0.3,lw=0); ax.plot(T,S,color=K1)
    ax.set_xscale('log'); ax.set_xlim(15,P.TF); ax.set_ylim(0,0.09)
    ax.set_xticks([15,20,30,50,70,100,150,200,300]); ax.set_xticklabels(['15','20','30','50','70','100','150','200','300']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel('transfer decoupling temperature T_D (GeV)'); ax.set_ylabel('σ/m (cm²/g)')
    top=ax.twiny(); top.set_xscale('log'); top.set_xlim(15,P.TF)
    Lt=[10,20,30,50,70,100,130]; from scipy.optimize import brentq
    top.set_xticks([brentq(lambda t: C.LamT(t)/1e3-L,1,1e3) for L in Lt]); top.set_xticklabels([str(L) for L in Lt],fontsize=8); top.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); top.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    top.set_xlabel('rate scale Λ_T (TeV)',fontsize=9); top.grid(False)
    save(f,'I6_sigma_TD')
if 'I7' in which:
    import json
    R=json.load(open(_os.path.join(_tclrit_repo(),'paper1','planck_fit','paper1_results_v3.json')))
    LK=['planck_2018_lowl.TT','planck_2018_lowl.EE_sroll2','planck_2018_highl_plik.TTTEEE_lite_native','planck_2018_lensing.native','bao.desi_dr2']
    chi=lambda v: sum(v['chi2__'+k] for k in LK)+((v['A_planck']-1)/0.0025)**2       # likelihoods + calibration prior
    eq=[chi(R['lcdm']),chi(R['tc_physical']),chi(R['profile']['-7.0']),chi(R['profile']['-6.0'])]
    ref=min(eq); noise=max(eq)-ref
    xs=np.array(sorted(float(k) for k in R['profile'])); ys=np.array([chi(R['profile'][str(x)])-ref for x in xs])
    f,ax=plt.subplots(figsize=(6,3.8))
    ax.axhspan(0,noise,color=GR,alpha=0.15,lw=0); ax.text(-6.95,noise+0.35,'minimiser noise (spread of fits identical to ΛCDM)',fontsize=7.5,color='#555')
    ax.axhline(4,color=GR,lw=1,ls='--'); ax.text(-6.95,4.35,'Δχ² = 4',fontsize=8,color='#555')
    ax.axvspan(-5.41,-5.31,color=K2,alpha=0.18,lw=0); ax.axvline(-5.3,color=K2,lw=1.4)
    ax.text(-5.45,22,'95% bound\nlog₁₀ a_f < −5.3',fontsize=8,color=K2,ha='right')
    ax.axvline(np.log10(6.4e-8),color=K3,lw=1.2,ls=':'); ax.text(np.log10(6.4e-8)+0.04,17,'small-scale\nbound',fontsize=7.5,color=K3)
    ax.plot(xs,ys,'o-',color=K1,ms=5,label='plate, best fit at each a_f')
    ax.text(-6.95,9.5,'formation model (log₁₀ a_f = −15.68, off scale):\nΔχ² = −0.02 against ΛCDM',fontsize=7.5,color='#333')
    ax.set_xlim(-7.3,-4.6); ax.set_ylim(-1,33)
    ax.set_xlabel('log₁₀ a_f  (formation scale factor)'); ax.set_ylabel('Δχ²  (Planck 2018 + DESI DR2 BAO)')
    ax.legend(loc='upper left',bbox_to_anchor=(0.1,1.0),fontsize=8)
    ax.set_title('Planck and DESI allow the plate to form any time before a ≈ 5 × 10⁻⁶',fontsize=9,loc='left'); save(f,'I7_planck_profile')

if 'II3' in which:   # the switch barrier F(n) near the critical nucleus (TC-LRIT II, Section 8)
    _here=os.path.join(_tclrit_repo(),'paper3','switch'); _src=open(os.path.join(_here,'switch_exact.py')).read()
    _src=_src.split('print("1. Strip convergence')[0]+_src[_src.index('Ds=[1.7'):_src.index('print("2. W = 9')]+_src[_src.index('coef=lambda'):_src.index('Om,OL=0.315')]
    _g={'__file__':os.path.join(_here,'switch_exact.py')}; exec(_src,_g)
    f,ax=plt.subplots(figsize=(6.4,3.8)); nn=_g['ns']
    for D,col,ls in ((1.90,K3,'-'),(1.935,K1,'-'),(2.00,K2,'-')):
        F=_g['F'](D); m=(nn>=80)&(nn<=200); ax.plot(nn[m],F[m],color=col,ls=ls,lw=1.6,label=f'D_H = {D}'+(' (switch)' if D==1.935 else ''))
    F=_g['F'](1.935); k=np.argmax(F); ax.plot(nn[k],F[k],'o',color=K1,ms=6); ax.text(nn[k]-2,F[k]+4.5,f'critical nucleus: {nn[k]} triangles, {_g["wm"][k]} walls',fontsize=8,color='#333')
    ax.axhline(244,color=GR,lw=1,ls=':'); ax.text(199,244.6,'ln N = 244 (Milky Way attempts, P10)',fontsize=8,color='#555',ha='right',va='bottom')
    ax.set_xlabel('nucleus size n (triangles)'); ax.set_ylabel('F(n) = G(n, w_min) − ln g(n)  (nats)'); ax.set_xlim(80,200)
    ax.legend(loc='lower right',fontsize=8)
    ax.set_title('Fig. 3  Nucleation barrier of open plate in closed plate, exact contractions and shape counts',fontsize=9,loc='left'); save(f,'II3_barrier')
if 'II4' in which:   # dwarfs at the adopted model (TC-LRIT II, Section 10): fig_dwarfs_adopted.py
    d=np.load(os.path.join(_tclrit_repo(),'paper4','satellites','fig_dwarfs_adopted.npz'))
    f,axs=plt.subplots(1,2,figsize=(8.4,4.3),sharey=True)
    sat=~d['iso']&~d['tidal']; tid=d['tidal']; iso=d['iso']
    for ax,(mode,col,lab) in zip(axs,(('surv',K1,'TC (P12)'),('LCDM',K2,'ΛCDM'))):
        r=d[f'{mode}_med']/d['obs']; elo=r*d['ep']/d['obs']; ehi=r*d['em']/d['obs']   # ratio errors from the measured dispersion
        ax.errorbar(d['L'][sat],r[sat],yerr=[elo[sat],ehi[sat]],fmt='o',ms=3.5,color=col,alpha=0.6,elinewidth=0.7,capsize=0,label='satellites (67)')
        ax.errorbar(d['L'][iso],r[iso],yerr=[elo[iso],ehi[iso]],fmt='D',ms=5,mfc='white',mec=col,ecolor=col,mew=1.3,elinewidth=0.9,capsize=0,label='isolated dwarfs (12)')
        ax.plot(d['L'][tid],r[tid],'x',color=GR,ms=6,mew=1.3,label='tidally disrupting (cut)')
        for nm in (d[f'{mode}_out'] if f'{mode}_out' in d.files else []):
            if nm and nm in list(d['name']):
                j=list(d['name']).index(nm); ax.plot(d['L'][j],r[j],'o',ms=11,mfc='none',mec='k',mew=1.1,label='outside central 98% (goodness of fit)')
                ax.annotate(nm,(d['L'][j],r[j]),(d['L'][j]*2.5,r[j]*1.5),fontsize=7,color='#444',arrowprops=dict(arrowstyle='-',color='#999',lw=0.7))
        k=list(d['name']).index('IC 1613'); ax.annotate('IC 1613',(d['L'][k],r[k]),(d['L'][k]*0.08,r[k]*1.35),fontsize=7,color='#444',arrowprops=dict(arrowstyle='-',color='#999',lw=0.7))
        fs=float(d['f']) if 'f' in d.files else 0.0
        if fs>0: ax.axhspan(1-fs,1+fs,color='#ececec',zorder=0,lw=0,label=f'shared intrinsic scatter (±{100*fs:.0f}%)')
        ax.axhline(1,color=GR,lw=1); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(0.25,4.5)
        ax.set_yticks([0.25,0.5,1,2,4]); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,_: f'{v:g}')); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel('L_V (L☉)'); ax.set_title(lab,fontsize=9)
    axs[0].set_ylabel('predicted / observed σ'); _h,_l=axs[0].get_legend_handles_labels(); f.legend(_h,_l,loc='lower center',ncol=4,fontsize=7.5,bbox_to_anchor=(0.5,0.0))
    f.suptitle('Fig. 4  Local Group dwarfs at the adopted model: per-galaxy apertures, ELVES scatter, rotation, shared binaries and intrinsic scatter, tidal cut',fontsize=8.5,x=0.01,ha='left'); f.tight_layout(rect=(0,0.07,1,1)); f.savefig(f'{OUT}/II4_dwarfs.png'); plt.close(f); print('saved II4_dwarfs')
