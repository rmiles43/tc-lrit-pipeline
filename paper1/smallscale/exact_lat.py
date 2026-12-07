exec(open('grow_lat.py').read())
from scipy.interpolate import interp1d
Lpp0=abs(Lpp(D0))
Dg=D0+np.geomspace(1e-6,6*np.e-D0,3000)
Kg=mu-Lp(Dg); csg=cs2_D(Dg)
def make_cs2(s0,exact=True,const=None):
    if const is not None: return (lambda a: const), 0.
    K=Lpp0*D0*s0
    ag=(K/Kg)**(1/3)                 # a at which D = Dg
    f=interp1d(np.log(ag[::-1]),np.log(csg[::-1]))
    amax=ag.max(); a_form=ag.min()
    def cs2(a):
        return s0*a**-3 if a>=amax else float(np.exp(f(np.log(a))))
    return cs2,a_form
