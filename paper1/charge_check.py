"""Paper I, Section 6 and Appendix B: charge bookkeeping of the transfer operators (2026-12-07).

Convention: a field in a Lagrangian term annihilates its own quanta and creates the antiquanta; its conjugate does the
reverse. Charges: Phi has D = +1; L (lepton doublet) has L = +1; u, d have B = +1/3; H carries none of B, L, D.
For each term, the change (dB, dL, dD) when every field annihilates its quantum; the term conserves Q if dQ = 0.
Checks: O_L as written in earlier drafts (Phi^2 (LH)^2) and as corrected (Phi*^2 (LH)^2); the quark operator
Phi^2 (udd)^2; sphalerons (dB = dL = 3 per generation sum, taken as dB = dL); the Weinberg operator (LH)^2; and the
nucleon-destruction process of the quark operator.
"""
FIELDS={'Phi':dict(D=1),'Phi*':dict(D=-1),'L':dict(L=1),'H':{},'u':dict(B=1/3),'d':dict(B=1/3)}
def delta(term):
    d=dict(B=0,L=0,D=0)
    for f,n in term:
        for k,v in FIELDS[f].items(): d[k]-=n*v          # annihilating a quantum of charge v changes the total by -v
    return d
def show(lab,d,charges):
    out=", ".join(f"d({c}) = {sum(s*d[k] for k,s in charges[c].items()):+g}" for c in charges)
    print(f"{lab:46s} dB = {d['B']:+g}, dL = {d['L']:+g}, dD = {d['D']:+g};  {out}")
Q={'B-L-D':dict(B=1,L=-1,D=-1),'D+L':dict(D=1,L=1),'D-L':dict(D=1,L=-1),'D-B':dict(D=1,B=-1)}
if __name__=='__main__':
    show("Phi^2 (LH)^2 (earlier drafts)",delta([('Phi',2),('L',2),('H',2)]),Q)
    show("Phi*^2 (LH)^2 (corrected O_L)",delta([('Phi*',2),('L',2),('H',2)]),Q)
    show("Phi^2 (udd)^2 (quark operator)",delta([('Phi',2),('u',2),('d',4)]),Q)
    show("sphaleron (dB = dL)",dict(B=3,L=3,D=0),Q)
    show("Weinberg operator (LH)^2",delta([('L',2),('H',2)]),Q)
    # processes: initial -> final charges
    for lab,i,f in (("Phi* n -> Phi nbar (as written)",dict(D=-1,B=1),dict(D=1,B=-1)),
                    ("Phi n -> Phi* nbar (corrected)",dict(D=1,B=1),dict(D=-1,B=-1)),
                    ("Phi Phi <-> L L H H",dict(D=2,L=0),dict(D=0,L=2))):
        d={k:f.get(k,0)-i.get(k,0) for k in ('B','L','D')}; show(lab,d,Q)
