"""TC-LRIT IV external-field table (jstats_ad.py) with main-body photometry for NGC 147 and NGC 185
(McConnachie 2012), as sat_local_corr.py. Run from .work/emerge: python3 jstats_corr.py adopted 0.862 [orig]"""
import sys, os, numpy as np
sys.path.insert(0, os.getcwd())
ORIG=len(sys.argv)>3 and sys.argv[3]=='orig'
src=open('jstats_ad.py').read()
if not ORIG:
    src=src.replace("J.rows[:]=rows","MB={'NGC 147':(-14.6,0.623*np.sqrt(1-0.41)),'NGC 185':(-14.8,0.458*np.sqrt(1-0.15))}\nrows=[(n,h,d,(10**(-0.4*(MB[n][0]-4.83)) if n in MB else L),(MB[n][1] if n in MB else Re),s,em,ep) for n,h,d,L,Re,s,em,ep in rows]\nJ.rows[:]=rows")
src=src.split("Us=np.arange")[0]   # the best-Upsilon scan is not affected in the quoted table
exec(src)
