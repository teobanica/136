#include <complex.h>
typedef double complex C;
/* backward RK4 of 3 columns from x=X to 0. arrays on half-step grid i=0..2n, x=i*h/2 */
static void f(double A,double p,double iH,C iw,const C*y,C*d){
 for(int c=0;c<3;c++){const C*Y=y+4*c;C*D=d+4*c;
  D[0]=Y[1];D[1]=A*Y[0]+p*Y[2]-Y[3];D[2]=iw*Y[0];D[3]=iw*(iH*Y[2]-p*Y[0]);}}
void run(int n,double h,double w,const double*A,const double*p,const double*iH,C*out){
 C iw=I*w,k1[12],k2[12],k3[12],k4[12],t[12];
 for(int s=n;s>0;s--){C*y=out+12*s,*z=out+12*(s-1);int i=2*s;double H=-h;
  f(A[i],p[i],iH[i],iw,y,k1);for(int j=0;j<12;j++)t[j]=y[j]+H/2*k1[j];
  f(A[i-1],p[i-1],iH[i-1],iw,t,k2);for(int j=0;j<12;j++)t[j]=y[j]+H/2*k2[j];
  f(A[i-1],p[i-1],iH[i-1],iw,t,k3);for(int j=0;j<12;j++)t[j]=y[j]+H*k3[j];
  f(A[i-2],p[i-2],iH[i-2],iw,t,k4);
  for(int j=0;j<12;j++)z[j]=y[j]+H/6*(k1[j]+2*k2[j]+2*k3[j]+k4[j]);}}
