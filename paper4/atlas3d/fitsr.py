import gzip, numpy as np, re
def hdus(path):
    b = gzip.open(path).read(); out=[]; p=0
    while p < len(b):
        hdr={}; cards=[]
        while True:
            blk=b[p:p+2880]; p+=2880
            if not blk: return out
            done=False
            for i in range(36):
                c=blk[i*80:(i+1)*80].decode('ascii','replace'); cards.append(c)
                if c.startswith('END '*1) or c.strip()=='END': done=True; break
                if '=' in c[:10]:
                    k=c[:8].strip(); v=c[10:].split('/')[0].strip().strip("'").strip()
                    hdr[k]=v
            if done: break
        bp=abs(int(hdr.get('BITPIX',8)))//8
        n=1
        nax=int(hdr.get('NAXIS',0))
        for i in range(1,nax+1): n*=int(hdr['NAXIS%d'%i])
        if nax==0: n=0
        size=bp*n*int(hdr.get('GCOUNT',1))+int(hdr.get('PCOUNT',0))*1
        data=b[p:p+size]; p+=((size+2879)//2880)*2880
        out.append((hdr,data,cards))
    return out
def table(hdr,data):
    nf=int(hdr['TFIELDS']); nr=int(hdr['NAXIS2']); dt=[]
    m={'E':'>f4','D':'>f8','J':'>i4','I':'>i2','K':'>i8','B':'u1','A':'S'}
    for i in range(1,nf+1):
        f=hdr['TFORM%d'%i]; mm=re.match(r'(\d*)([A-Z])',f); r=int(mm.group(1) or 1); t=mm.group(2)
        if t=='A': dt.append((hdr['TTYPE%d'%i],'S%d'%r))
        else: dt.append((hdr['TTYPE%d'%i],m[t],(r,)) if r>1 else (hdr['TTYPE%d'%i],m[t]))
    return np.frombuffer(data[:nr*np.dtype(dt).itemsize],dtype=dt,count=nr)
