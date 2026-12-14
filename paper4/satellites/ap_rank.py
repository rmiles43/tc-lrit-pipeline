"""Rank galaxies by how much the aperture moves Delta(-2 ln L) = LCDM - TC between 1 R_e and the whole galaxy (adopted rules,
shared sigma_b at each aperture's fit). Usage: python3 ap_rank.py"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.update(EST='ap1', BIN='fit', CUT='pace', SCAT='elves', MMIN='8.0', ROT='1', ROTALL='1')
s = open(os.path.join(HERE, 'fit_noise.py')).read(); s = s[:s.index('print(f"EST=')]
__file__ = os.path.join(HERE, 'fit_noise.py'); exec(s)
T = np.load(os.path.join(HERE, 'fit_noise_tab_ap.npz'))
FITS = {'ap1': (6.190, 5.661, 0.714), 'apinf': (6.207, 5.895, 0.0)}
D = {}
for ap, (laT, laL, sb) in FITS.items():
    P['surv'], P['LCDM'] = T[f'surv_{ap}'], T[f'LCDM_{ap}']
    D[ap] = m2lnL_each('LCDM', laL, 0.0, sb) - m2lnL_each('surv', laT, 0.0, sb)
ch = D['ap1'] - D['apinf']; o = np.argsort(ch)
print("galaxy                 R_e(kpc)  obs   (LCDM-TC) whole / 1 R_e   change   [negative change = 1 R_e favours LCDM]")
for i in o[:25]:
    if KEEP[i]: print(f"{GAL[i][0]:22s} {GAL[i][4]:6.3f} {S[i]:6.1f}   {D['apinf'][i]:+7.2f} / {D['ap1'][i]:+7.2f}   {ch[i]:+7.2f}")
print(f"total change {ch[KEEP].sum():+.1f}; top 20 carry {np.sort(ch[KEEP])[:20].sum():+.1f}; positives {ch[KEEP][ch[KEEP]>0].sum():+.1f}")
print("largest positive changes (1 R_e favours TC):")
for i in o[::-1][:12]:
    if KEEP[i]: print(f"{GAL[i][0]:22s} {GAL[i][4]:6.3f} {S[i]:6.1f}   {D['apinf'][i]:+7.2f} / {D['ap1'][i]:+7.2f}   {ch[i]:+7.2f}")
