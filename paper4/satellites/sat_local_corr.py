"""TC-LRIT IV satellite fits (sat_local.py) with main-body photometry for NGC 147 and NGC 185 (McConnachie 2012:
M_V = -14.6 and -14.8, r_h = 623 and 458 pc, e = 0.41 and 0.15) in place of Crnojevic et al. (2014), whose deep
photometry includes NGC 147's tidal tails. Everything else as sat_local.py. Run from .work/emerge.
Optional env N147=harris uses M_V = -15.46 for NGC 147 (Harris, Harris & Alessi 2013)."""
import os, numpy as np
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'sat_local.py')).read()
MB={'NGC 147':(-15.46 if os.environ.get('N147')=='harris' else -14.6,0.623*np.sqrt(1-0.41)),'NGC 185':(-14.8,0.458*np.sqrt(1-0.15))}
src=src.replace("R72=list(rows)","rows=[(n,h,d,(10**(-0.4*(MB[n][0]-4.83)) if n in MB else L),(MB[n][1] if n in MB else Re),s,em,ep) for n,h,d,L,Re,s,em,ep in rows]\nprint('main-body photometry for',list(MB),MB)\nR72=list(rows)")
exec(compile(src,'sat_local_corr','exec'))
