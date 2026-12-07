"""Paper I, Section 2: sigma/m under alternative countings ln Z = k ln(D/c) (rebuilt 2026-12-06).

k relations per element at fugacity D/c. Dust point D0 = c e (where k/D = mu, mu = k/(c e)); near it
P - P* = g n^2/2 with g = D0^2/(k M^2), so a = m g/(4 pi) and, at fixed m_c (M = m_c/D0), a m = c^4 e^4/(4 pi k).
sigma/m = 8 pi a^2/(1 + k_rel^2 a^2)/m, k_rel = m v/2, at low velocity (50 km/s) and in clusters (1460 km/s).
Check: a*m by finite-difference matching of each counted P(D) against the closed form.
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import params as P
E=np.e; HBC=0.19733e-13; GEVG=1.783e-24
def sm(m,am,v): a=am/m; kk=m*(v/3e5)/2; return 8*np.pi*(a*HBC)**2/(1+(kk*a)**2)/(m*GEVG)
if __name__=='__main__':
    m=P.MC
    for k,c in ((6,3),(6,2),(6,4),(3,3),(3,2),(3,4)):
        mu=k/(c*E); D0=c*E; Pf=lambda D: -(k*np.log(D/c)-mu*D)
        h=1e-4*D0; dD=1e-3*D0; n=(Pf(D0+dD+h)-Pf(D0+dD-h))/(2*h); g=2*(Pf(D0+dD)-Pf(D0))/n**2
        am_fd=D0**2*g/(4*np.pi); am=c**4*E**4/(4*np.pi*k)
        print(f"(k, c) = ({k}, {c}): a*m = {am:.2f} (finite difference {am_fd:.2f}); sigma/m = {sm(m,am,50):.4f} at 50 km/s, "
              f"{sm(m,am,1460):.4f} at 1460 km/s; ratio to (6, 3) at low velocity {sm(m,am,50)/sm(m,58.65,50):.3f}")
