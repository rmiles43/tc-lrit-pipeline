import numpy as np
from orbits import *
from scipy.integrate import quad
H0=67.4/977.8e3   # km/s/Mpc -> 1/Myr : 67.4 km/s/Mpc = 67.4/(3.0857e19 km) per s
H0=67.4/3.0857e19*3.156e13
def lookback(z): return quad(lambda x:1/((1+x)*np.sqrt(0.315*(1+x)**3+0.685)),0,z)[0]/H0
sat="""Bootes I|210.02|14.5135|66.37|103.0|-0.385|-1.068|2.2e4
Bootes II|209.5141|12.8553|41.69|-128.4|-2.426|-0.414|1.3e3
Bootes III|209.557|26.553|48.53|191.22|-1.176|-0.89|1.8e4
Carina II|114.1066|-57.9991|37.39|477.2|1.885|0.133|5.8e3
Carina III|114.6298|-57.8997|27.8|284.6|3.095|1.395|7.8e2
Coma Berenices|186.7454|23.9069|42.27|93.5|0.423|-1.721|4.4e3
Eridanus IV|76.4246|-9.5189|69.82|-31.5|0.25|-0.1|2.2e3
Horologium I|43.8755|-54.1174|79.43|112.8|0.847|-0.607|1.9e3
Hydrus I|37.389|-79.3089|27.54|80.4|3.781|-1.496|6.5e3
Pictor II|101.175|-59.901|44.87|326.9|1.16|1.18|9.8e2
Reticulum II|53.9203|-54.0513|31.62|64.3|2.377|-1.379|1.5e3
Segue 1|151.7504|16.0756|22.91|203.1|-2.102|-3.375|2.8e2
Tucana II|342.9796|-58.5689|56.23|-124.7|0.911|-1.28|2.7e3
Tucana IV|0.717|-60.83|46.99|15.9|0.534|-1.707|1.4e3
Tucana V|354.347|-63.266|54.95|-34.7|-0.14|-1.18|2.4e2
Ursa Major II|132.8726|63.1335|34.67|-118.0|1.731|-1.906|5.0e3
Willman 1|162.3436|51.0501|38.02|-13.0|0.299|-1.097|8.8e2
Draco|260.0684|57.9185|81.55|-292.2|0.044|-0.188|3.0e5
Ursa Minor|227.242|67.2221|70.15|-246.1|-0.12|0.071|3.0e5
Sculptor|15.0183|-33.7186|83.95|111.4|0.1|-0.158|1.7e6
Sextans|153.268|-1.62|85.9|224.3|-0.409|0.037|2.6e5
Carina|100.4065|-50.9593|105.58|222.9|0.532|0.127|5.1e5
Crater II|177.31|-18.413|116.57|89.3|-0.072|-0.112|1.6e5
Antlia II|143.8079|-36.6991|124.17|288.8|-0.093|0.1|6.7e5
Fornax|39.9583|-34.4997|142.56|55.2|0.381|-0.359|1.9e7"""
vf=1150*kms_kpcMyr  # kpc/Myr
res={}
for zT in [0.031,0.039,0.048]:
    tT=lookback(zT)
    for line in sat.splitlines():
        n,ra,de,d,vl,pa,pd,L=line.split('|'); ra,de,d,vl,pa,pd,L=map(float,(ra,de,d,vl,pa,pd,L))
        x,v=gc(ra,de,d,vl,pa,pd)
        xs=integrate(x,v,-(tT+5),dt=0.25)       # xs[i] at time -i*0.25 Myr
        r=np.linalg.norm(xs,axis=1); tgrid=-np.arange(len(r))*0.25
        gap=4.73*np.log(6e10/(2*L))
        taus=np.arange(0,gap+0.25,0.25)
        rs=np.interp(-tT+taus, tgrid[::-1], r[::-1])
        eng=np.any(rs<=vf*taus)
        res.setdefault(n,[]).append((zT,tT,np.interp(-tT,tgrid[::-1],r[::-1]),rs.min(),rs.max(),gap,eng,r[0]))
print("lookback z=0.031/0.039/0.048: %.0f %.0f %.0f Myr"%tuple(lookback(z) for z in [0.031,0.039,0.048]))
print("%-15s %5s | %-24s | %5s | engulfed (zT=.031/.039/.048)"%("name","r_now","r at z_T (.031/.039/.048)","gap"))
for n,v in res.items():
    print("%-15s %5.0f | %6.0f %6.0f %6.0f        | %5.0f | %s"%(n,v[0][7],v[0][2],v[1][2],v[2][2],v[0][5]," ".join("Y" if x[6] else "n" for x in v)))
print("\nFirst wall-crossing time tau* (z_T=0.039) vs nucleation gap:")
tT=lookback(0.039)
for line in sat.splitlines():
    n,ra,de,d,vl,pa,pd,L=line.split('|'); ra,de,d,vl,pa,pd,L=map(float,(ra,de,d,vl,pa,pd,L))
    x,v=gc(ra,de,d,vl,pa,pd); xs=integrate(x,v,-(tT+5)); r=np.linalg.norm(xs,axis=1); tg=-np.arange(len(r))*0.25
    taus=np.arange(0,tT,0.25); rs=np.interp(-tT+taus,tg[::-1],r[::-1]); hit=np.where(rs<=vf*taus)[0]
    ts=taus[hit[0]] if len(hit) else np.inf; gap=4.73*np.log(6e10/(2*L))
    if ts<200: print("  %-14s tau*=%5.1f Myr  gap=%5.1f  -> own frame needs gap slope <= %.2f x nominal"%(n,ts,gap,ts/gap))
