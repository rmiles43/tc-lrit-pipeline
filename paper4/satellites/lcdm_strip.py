"""TC-LRIT II Section 10 and Appendix C: Lambda-CDM with tidally stripped subhalos, against TC, across halo scatter.

The baseline (ml_efe.py) truncates an unstripped NFW subhalo at today's Jacobi radius. Here the subhalo is first stripped
along a tidal track, which lowers its inner mass as well:
  bound fraction x = M_NFW(< r_J at pericentre) / M_NFW(< r_200), with r_peri = PERI x present distance;
  STRIP=P08 : Penarrubia et al. 2008 (NFW cusp): V_max/V_0 = 2^0.4 x^0.3 (1+x)^-0.4,  r_max/r_0 = 2^-0.3 x^0.4 (1+x)^0.3
  STRIP=EN21: Errani & Navarro 2021 track: V_max/V_0 = 2^0.4 R^0.65 (1+R^2)^-0.4 with R = r_max/r_0 (r_max from P08)
The stripped halo is an NFW with that (r_max, V_max), truncated at its own Jacobi radius today.
STRIPTC=1 strips TC's surviving closed-phase halo the same way (fair comparison); STRIPTC=0 leaves it as before.
Usage: STRIP=P08 PERI=0.5 STRIPTC=1 python3 lcdm_strip.py SIGMA      (population M*/L, main-body photometry, slope 2.4)
"""
import os, sys, numpy as np
os.environ.setdefault('TCLRIT_WORK', '/home/claude/work/pipeline/.work')
STRIP = os.environ.get('STRIP', 'P08'); PERI = float(os.environ.get('PERI', '1.0')); STRIPTC = int(os.environ.get('STRIPTC', '1'))
SG = float(sys.argv[1]); sys.argv = ['x', '0', str(SG)]
os.environ.setdefault('CORR', 'mc'); os.environ['ONLYPOP'] = '1'
src = open('/home/claude/work/pipeline/paper4/satellites/ml_efe.py').read()
# stripped halo profile, used for Lambda-CDM (and for TC survivors if STRIPTC)
STRIPDEF = '''
FN=set()   # isolated dwarfs: never stripped (no pericentre about a giant)
def _m(x): return np.log(1+x)-x/(1+x)
def stripped(Mp,c,d,h):
    r200=(3*Mp/(4*np.pi*200*rho_c))**(1/3); rs=r200/c; rp=max(PERI*d,5.0)
    rj=10.0
    for _ in range(40): rj=rp*(nfw_M(rj,Mp,c)/(3*host_M(rp,h)))**(1/3)
    x=min(1.0,nfw_M(rj,Mp,c)/nfw_M(r200,Mp,c))
    rmax0=2.163*rs; Mmax0=nfw_M(rmax0,Mp,c); V0=np.sqrt(Mmax0/rmax0)
    Rr=2**-0.3*x**0.4*(1+x)**0.3
    Vv=2**0.4*x**0.3*(1+x)**-0.4 if STRIP=='P08' else 2**0.4*Rr**0.65*(1+Rr**2)**-0.4
    Rr=min(Rr,1.0); Vv=min(Vv,1.0)
    rmax=Rr*rmax0; Mmax=(Vv*V0)**2*rmax; rs2=rmax/2.163
    Mfun=lambda r: Mmax*_m(np.asarray(r)/rs2)/_m(2.163)
    rt=10.0
    for _ in range(40): rt=d*(Mfun(rt)/(3*host_M(d,h)))**(1/3)
    return (lambda r: Mfun(np.minimum(r,rt))), rt, x
'''
src = src.replace("UL={}\nexec(core)", "UL={}\nexec(core)\nexec(STRIPDEF)")
src = src.replace("FLD=[(n,h,d,L,Re,s,em,ep) for n,L,Re,s,em,ep,h,d in FIELD]", "FLD=[(n,h,d,L,Re,s,em,ep) for n,L,Re,s,em,ep,h,d in FIELD]\nFN.update(g[0] for g in FLD)")
assert "FN.update" in src
core_old = "    Md=nfw_M(np.minimum(r,rt),Mp,c)\n    if mode=='LCDM': g=gN+G*Md*Ms/(r*kpc)**2"
core_new = ("    Md=nfw_M(np.minimum(r,rt),Mp,c)\n"
            "    Mds=Md\n    if (mode=='LCDM' or STRIPTC) and n not in FN and STRIP!='NONE':\n        _f,_rt,_x=stripped(Mp,c,d,h); Mds=_f(r)\n"
            "    if mode=='LCDM': g=gN+G*Mds*Ms/(r*kpc)**2")
src = src.replace("exec(core)\nexec(STRIPDEF)", "core=core.replace(" + repr(core_old) + "," + repr(core_new) + ")\nassert 'Mds' in core\nexec(core)\nexec(STRIPDEF)")
if STRIPTC:
    old_tc = "            g=gT+G*f*Md*Ms/(r*kpc)**2"
    src = src.replace("assert 'Mds' in core", "assert 'Mds' in core\ncore=core.replace(" + repr(old_tc) + "," + repr("            g=gT+G*f*Mds*Ms/(r*kpc)**2") + ")")
src = src.replace("grids={'LCDM':np.logspace(7.0,9.0,5)", "grids={'LCDM':np.logspace(6.5,9.5,13),'surv':np.logspace(6.5,9.5,13)} if True else {'LCDM':np.logspace(7.0,9.0,5)")
assert 'logspace(6.5,9.5,13)' in src
print(f"STRIP={STRIP} PERI={PERI} STRIPTC={STRIPTC}")
exec(compile(src, 'lcdm_strip', 'exec'))
