import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
Z=lambda D:1+D+D**6/729; Q=lambda D:1-1/Z(D)
Zp=lambda D:1+6*D**5/729
# Test 1: cap -> Q at r_b
fb=0.0493/0.315
Dmin=brentq(lambda D:Q(D)-fb,1e-6,5)
print("Omega_b/Omega_m=%.4f  Dmin=%.4f  alpha_max=%.3f  Geff/G=%.2f"%(fb,Dmin,2*(1-fb),1/fb))
# ellipticity of Step-2 form: transverse Q, longitudinal d(QD)/dD
D=np.linspace(1e-4,40,400001)
QD=D*Q(D); dQD=np.gradient(QD,D)
print("min Q, min d(QD)/dD on D>Dmin:",Q(D[D>Dmin]).min(),dQD[D>Dmin].min())
# paper chi-form: s=D/Z ; longitudinal coefficient d(lambda s)/ds = d(QD)/dD / (ds/dD)
s=D/Z(D); ds=np.gradient(s,D)
i=np.argmax(s); print("s peak %.4f at D=%.3f"%(s[i],D[i]))
# Test 2: vacuum offset J(y)=int_y^inf (1-Q)dy' in units a_D^2, y=D^2
J=lambda d: quad(lambda x:2*x/Z(x),d,np.inf,limit=200)[0]
C=J(0); print("C=",C," C/(12pi^2)=",C/(12*np.pi**2))
# volume average inside converted region with D=Dmin/x (flat curve, D ~ 1/r), x=r/r_b
avg=3*quad(lambda x:J(Dmin/x)*x**2,1e-6,1,limit=200)[0]
print("J(Dmin)=%.3f  <J>_vol=%.3f  -> offset inside region = %.4f rho_L"%(J(Dmin),avg,avg/(12*np.pi**2)))
# cosmic volume fraction of converted regions: overdensity within r_b
h=0.674; rho_c=2.775e11*h**2; rho_m=0.315*rho_c
Mb=6e10; Mbound=Mb/fb; rb=0.144
dens=Mbound/(4/3*np.pi*rb**3); od=dens/rho_m
print("MW: mean overdensity within r_b = %.0f"%od)
for fconv in [0.2,0.5]:
    fv=fconv/od; print("mass frac converted %.1f -> vol frac %.2e -> global offset %.1e rho_L"%(fconv,fv,fv*avg/(12*np.pi**2)))
# local relevance: offset vs matter density inside region
print("local ratio offset/matter = %.1e"%(avg/(12*np.pi**2)*0.685/(od*0.315)))
