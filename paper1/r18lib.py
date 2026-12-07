"""Shared functions for round18b.py: exact Meszaros modes and the linear-GR three-fluid run with s decay."""
import numpy as np
from scipy.integrate import solve_ivp

def mesz(y):
    D1=1+1.5*y; x=np.sqrt(1+y); D2=D1*np.log((x+1)/(x-1))-3*x
    return D1,D2
def dmesz(y,h=1e-6):
    a=mesz(y*(1+h)); b=mesz(y*(1-h)); return [(a[i]-b[i])/(np.log(1+h)-np.log(1-h)) for i in (0,1)]

# 7c independent: conformal Newtonian gauge, units H_1 = 1, a_1 = 1 at t = tau (radiation only: H = 1/(2t) -> Gamma/H_1 = 2)
def gr_run(R,Gam,k,cs2_1,rc1,with_s=True,a_sw=40.0):
    """R = rho_s/rho_r at a = 1 without decay; rc1 = rho_c/rho_r at a = 1; cs2_1 = s sound speed^2 at a = 1 (~a^-2).
    State: ln(rho_r a^4), rho_s a^3, t, phi, dc, thc, ds, ths, dr, thr."""
    def bg(N,y):
        a=np.exp(N); rr=np.exp(y[0])/a**4; rs=(y[1]/a**3) if with_s else 0.0; rc=rc1/a**3
        H=np.sqrt(rr+rs+rc)               # H^2 = rho (units 8 pi G/3 = 1, rho_r(a=1) = 1)
        return a,rr,rs,rc,H
    def rhs(N,y):
        a,rr,rs,rc,H=bg(N,y); hc=a*H; G=Gam if with_s else 0.0
        tot=rr+rs+rc; Or,Os,Oc=rr/tot,rs/tot,rc/tot
        phi,dc,thc,ds,ths,dr,thr=y[3:]
        dlnr=(G*rs/(H*rr)) ; drs=-G*y[1]/H if with_s else 0.0
        dphi=-phi-(k*k*phi+1.5*hc*hc*(Or*dr+Os*ds+Oc*dc))/(3*hc*hc)
        cs2=cs2_1/a**2
        return [dlnr,drs,1/H,dphi,
                -thc/hc+3*dphi, -thc+k*k*phi/hc,
                -ths/hc+3*dphi-(G/H)*phi, -ths+k*k*phi/hc+cs2*k*k*ds/hc,
                -4/3*thr/hc+4*dphi+(G/H)*(rs/rr)*(ds-dr+phi), k*k*(dr/4+phi)/hc+(G/H)*(rs/rr)*(0.75*ths-thr)]
    ai=min(0.01/k,0.01); phi0=1.0; th0=k*k*ai*phi0/2
    y0=[0.0,R,ai**2/2,phi0,-1.5*phi0,th0,-1.5*phi0,th0,-2*phi0,th0]
    sol=solve_ivp(rhs,[np.log(ai),np.log(a_sw)],y0,method='LSODA',rtol=1e-8,atol=1e-11)
    y=sol.y[:,-1]; a,rr,rs,rc,H=bg(np.log(a_sw),y)
    F=np.exp(y[0])**0.75                          # entropy release (rho_r a^4)^(3/4)
    dc=y[4]; ddc=-y[5]/(a*H)+3*rhs(np.log(a_sw),y)[3]
    yy=rc/rr; D=mesz(yy); dD=dmesz(yy)
    M=np.array([[D[0],D[1]],[dD[0],dD[1]]]); c1,c2=np.linalg.solve(M,[dc,ddc])
    return c1,F,rs/rr

def gr_run_joint(R,Gam,k,cs2_1,rc1,a_kd,with_s=True,a_sw=150.0):
    """As gr_run, but the quanta are held to the s velocity (theta_c = theta_s) until a_kd, the momentum-relaxation
    limit gamma >> H of kd_relic.py; afterwards they move freely."""
    def bg(N,y):
        a=np.exp(N); rr=np.exp(y[0])/a**4; rs=(y[1]/a**3) if with_s else 0.0; rc=rc1/a**3
        return a,rr,rs,rc,np.sqrt(rr+rs+rc)
    def rhs(N,y):
        a,rr,rs,rc,H=bg(N,y); hc=a*H; G=Gam if with_s else 0.0
        tot=rr+rs+rc; Or,Os,Oc=rr/tot,rs/tot,rc/tot
        phi,dc,thc,ds,ths,dr,thr=y[3:]
        dlnr=(G*rs/(H*rr)); drs=-G*y[1]/H if with_s else 0.0
        dphi=-phi-(k*k*phi+1.5*hc*hc*(Or*dr+Os*ds+Oc*dc))/(3*hc*hc)
        cs2=cs2_1/a**2
        dths=-ths+k*k*phi/hc+cs2*k*k*ds/hc
        dthc=dths if (with_s and a<a_kd) else -thc+k*k*phi/hc
        return [dlnr,drs,1/H,dphi,-thc/hc+3*dphi,dthc,-ths/hc+3*dphi-(G/H)*phi,dths,
                -4/3*thr/hc+4*dphi+(G/H)*(rs/rr)*(ds-dr+phi), k*k*(dr/4+phi)/hc+(G/H)*(rs/rr)*(0.75*ths-thr)]
    ai=min(0.01/k,0.01); th0=k*k*ai/2
    y0=[0.0,R,ai**2/2,1.0,-1.5,th0,-1.5,th0,-2.0,th0]
    sol=solve_ivp(rhs,[np.log(ai),np.log(a_sw)],y0,method='LSODA',rtol=1e-8,atol=1e-11)
    y=sol.y[:,-1]; a,rr,rs,rc,H=bg(np.log(a_sw),y)
    F=np.exp(y[0])**0.75; dc=y[4]; ddc=-y[5]/(a*H)+3*rhs(np.log(a_sw),y)[3]
    yy=rc/rr; D=mesz(yy); dD=dmesz(yy)
    c1,c2=np.linalg.solve(np.array([[D[0],D[1]],[dD[0],dD[1]]]),[dc,ddc])
    return c1,F,rs/rr
