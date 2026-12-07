import numpy as np, traffic2 as T
G=T.G
def rb_local(S,rmin=2.0):
    r=S['r']; d=S['Mdm']-S['Mph']; k=np.where((r>rmin)&(d<0))[0]
    return r[k[0]] if len(k) else r[-1]
def run(Mb,kind,size,Mh,c,rconv=None,label='',radii=(),outer=()):
    S=T.setup(Mb,kind,size,Mh=Mh,c=c); r=S['r']; rb=rb_local(S); rc=min(rb,rconv) if rconv else rb
    g,Ms,Mc=T.survivors(S,rc)
    out=dict(rb=rb,rc=rc,R200=S['R200'])
    out['in']=[(x,np.interp(x,g,Ms)/np.interp(x,r,S['Mtc'])) for x in radii]
    Mph_rc=np.interp(rc,r,S['Mph'])
    def v_new(x): return np.sqrt(G*(np.interp(x,r,S['Mb'])+(np.interp(x,r,S['Mph']) if x<rc else Mph_rc)+np.interp(x,g,Ms))/x)
    out['out']=[(x,v_new(x),np.sqrt(G*np.interp(x,r,S['Mtc'])/x),np.sqrt(G*(np.interp(x,r,S['Mb'])+np.interp(x,r,S['Mdm']))/x)) for x in outer]
    return out
if __name__=='__main__':
    print('Milky Way (Mb=7e10, Rd=2.6): local r_b vs halo mass')
    for Mh in [0.8e12,1.0e12,1.2e12,1.5e12,2.0e12]:
        c=10**(0.905-0.101*np.log10(Mh*0.674/1e12))
        o=run(7e10,'disc',2.6,Mh,c,radii=(8,25,50,100),outer=(150,200,300))
        print('  M200=%.1e c=%.1f: r_b=%5.0f kpc (R200 %3.0f) | traffic/TC at 8,25,50,100: %s | v(150,200,300): new %s  TC %s  LCDM %s'%(Mh,c,o['rb'],o['R200'],' '.join('%.3f'%f for x,f in o['in'] if x<o['rc']) or '-',
              '/'.join('%.0f'%a[1] for a in o['out']),'/'.join('%.0f'%a[2] for a in o['out']),'/'.join('%.0f'%a[3] for a in o['out'])))
