"""TC-LRIT IV satellite fits (sat_local_corr.py: main-body photometry for NGC 147/185) with the stellar-to-peak-mass
slope as an input, so that TC-LRIT IV can use the slope of TC-LRIT II (2.4; Danieli et al. 2023's growing-scatter model)
as well as its original 1.8. Usage (from .work/emerge): SLOPE=2.4 python3 ../../paper4/satellites/sat_local_slope.py"""
import os
SLOPE=os.environ.get('SLOPE','2.4')
here=os.path.dirname(os.path.abspath(__file__))
s=open(os.path.join(here,'sat_local_corr.py')).read()
key="src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'sat_local.py')).read()"
assert key in s
s=s.replace(key,key+"\nsrc=src.replace(\"src=open(WORK+'/rev6/sat_surv.py').read()\",\"src=open(WORK+'/rev6/sat_surv.py').read().replace('(1/1.8)','(1/"+SLOPE+")')\")\nassert '(1/"+SLOPE+")' in src")
__file__=os.path.join(here,'sat_local_corr.py')
print('slope',SLOPE)
exec(compile(s,'sat_local_slope','exec'))
