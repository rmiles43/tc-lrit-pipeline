#include <math.h>
#include <stdio.h>
static double tc_w_of_u(double u){ if(u<1e-3) return 0.5*u+5.*u*u/12.; double y=1./(1.-u),L=-log1p(-u); return (y-1.-L)/L; }
double tc_cs2_of_w(double w){
  if (w <= 0.) return 0.;
  if (fabs(w-1./3.) < 1e-14) return 1./3.;           /* pre-formation bath */
  double u;
  if (w < 1e-4) u = 2.*w - 10.*w*w/3.;
  else { double lo=0., hi=0.5; for(int i=0;i<100;i++){ u=0.5*(lo+hi); if(tc_w_of_u(u)<w) lo=u; else hi=u; } u=0.5*(lo+hi); }
  return u/(1.-u);
}
int main(){ double us[]={1e-40,1e-12,1e-5,9e-5,1.1e-4,1e-3,0.1,0.3,0.49};
 for(int i=0;i<9;i++){double u=us[i],w=tc_w_of_u(u); printf("u=%g w=%.6e cs2 true=%.8e from w=%.8e\n",u,w,u/(1-u),tc_cs2_of_w(w));}}
