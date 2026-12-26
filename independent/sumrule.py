import sys; sys.path.insert(0,sys.argv[1])
from scatter import *; from probes import *
from scipy.integrate import quad
# (a) high-frequency phases with their (validated) solver
s=.9; m=np.sqrt(s)
g=lambda t:profile(t,s)[1]
I1=2*quad(lambda t:(g(t)**-.25-1)*2*g(t)/np.sqrt(1-s),0,18)[0]; I2=quad(lambda t:(m/g(t)**1.5-m)*2*g(t)/np.sqrt(1-s),0,18)[0]
print('I1,I2',I1,I2)
for w in(10,40,160,640):
    F=scatter(s,w,200,12)[1]
    print(w,[np.angle(z)*np.sqrt(w) for z in(F[1,0]*np.exp(-1j*(np.sqrt(w)*I1-I2)),F[0,1]*np.exp(-1j*(np.sqrt(w)*I1+I2)))],abs(F[0,0]))
# (b) static sum rule for centred gaussian: 2/pi int L/w dw = int W h0 + (int W H_U)^2/P_U
from scipy.integrate import solve_bvp, simpson
G=mesh(s,2.,48,18); tot=0; e=[0,.001,.003,.01,.03,.1,.3,1,2.5,5,10,20,40]
n,wt=np.polynomial.legendre.leggauss(24)
for lo,hi in zip(e,e[1:]):
    for t,q in zip(n,wt):
        w=lo+(hi-lo)*(1+t)/2; tot+=(hi-lo)/2*q*spectral_reading(s,w,G)[0]/w
print('spectral static',2/np.pi*tot)
# spatial: solve B0 h0=W, even => h0'(0)=0 (orthogonal to odd H')
x=np.linspace(0,60,12001); t=np.interp(x,profile(np.linspace(0,14,200001),s)[0],np.linspace(0,14,200001)); h=1+3*(1-s)/(3*s-2)/np.cosh(t)**2
from scipy.linalg import solve_banded
N=len(x); dx=x[1]; V=1/h**4-s/h**3; W=np.exp(-x*x/8)
ab=np.zeros((3,N)); ab[1]=2/dx**2+V; ab[0,1:]=-1/dx**2; ab[2,:-1]=-1/dx**2; ab[0,1]=-2/dx**2
def solve(rhs,ab=ab): return solve_banded((1,1),ab,rhs)
h0=solve(W); 
# B0 H_U = -d/dU(...)= -(q a)(1/H^2-1/a^2) from differentiating tau H''=F(H)-F(a): B0 H_U = -m*(1/h^2-1)
HU=solve(-m*(1/h**2-1)); I=lambda y:2*simpson(y,x=x)
b=3*s-2; PU=8*np.sqrt(3)*(b+8)*np.sqrt(1-b)/(3*b**3)
u=m/h; uU=1/h-m*HU/h**2; print('P_U',PU,I(HU*(u-m)+(h-1)*(uU-1)))
print('spatial static',I(W*h0)+I(W*HU)**2/PU)
