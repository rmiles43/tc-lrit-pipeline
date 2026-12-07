import numpy as np, os
exec(open('/home/claude/work/sparc_data/hyb.py').read().rsplit("if __name__",1)[0])
CAP=float(os.environ.get('CAP','0.8'))
YY,GG=lawH('D',L=CAP)          # g/a0 vs gN/a0, crossover + cap
def make(M):
    def g_x(gb):
        return M.a0*np.interp(gb/M.a0,YY,GG,left=None)
    return g_x
