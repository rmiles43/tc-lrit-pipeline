import ajam, jam, numpy as np, os
os.chdir('/home/claude/work/sparc_data'); exec(open('hyb.py').read().rsplit("if __name__",1)[0]); os.chdir('/home/claude/work/a3d')
R=np.load('newlaw.npy',allow_pickle=True); names=R[:,0]; base=R[:,4].astype(float).sum(); sc=2.054
gs={n:ajam.setup(ajam.load(n)) for n in names}
for wk in ('D/3','D','perc'):
    yy,g=lawH(wk); aD=jam.aD*0.862/0.90; f=lambda gN,yy=yy,g=g: aD*np.interp(gN/aD,yy,g)
    c=sum(ajam.fit(gs[n],f)[0] for n in names)
    print(f"ATLAS3D hybrid {wk}: dchi2/scale vs single = {(c-base)/sc:+.1f}",flush=True)
