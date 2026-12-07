"""Run after:  ./class lcdm_2018_newtonian.ini ; ./class plate_2018_newtonian.ini ; ./class fluid0_2018_newtonian.ini
(from /content/class_public, with these .ini files copied there). Prints largest fractional differences."""
import numpy as np, glob
def cl(root):
    f = sorted(glob.glob(f'output/{root}*cl_lensed.dat'))[-1]; d = np.loadtxt(f)
    return {'l': d[:,0], 'tt': d[:,1], 'ee': d[:,2], 'te': d[:,3], 'pp': d[:,5]}
L, P, F = cl('lcdm_'), cl('plate_'), cl('fluid0_')
bins = [(2,30),(30,200),(200,800),(800,1500),(1500,2500)]
for name, A, B in [('plate vs LCDM', L, P), ('w=0 fluid vs LCDM', L, F), ('plate vs w=0 fluid (the patch)', F, P)]:
    print(name)
    for k in ['tt','ee','pp']:
        r = np.abs(B[k]/A[k]-1)
        print(f'  {k}: max {r[1:2499].max():.2e}   by l: ' + '  '.join(f'{a}-{b}:{r[a-2:b-2].max():.1e}' for a,b in bins))
