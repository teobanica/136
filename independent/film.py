"""Independent solver: shooting in x from the right tail, both binding laws.
Units a=tau=1 and mu'(1)=1 (c=1). beta=None is the inverse cubic law."""
import numpy as np, ctypes as ct
lib=ct.CDLL('./rk.so')
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
class Film:
    def __init__(s,m,beta=None,a=1.,A=None,X=None):
        s.a=a; s.beta=beta; s.U=m; s.q=a*m
        s.al=(1/3. if beta is None else (1+beta)**2/(beta*(3*beta+4))) if A is None else A
        s.c=np.sqrt(a*s.dmu(a))
        W=lambda h:s.WE(h)/(h-a)**2
        h=a*(1+1e-3)
        g=np.geomspace(1e-3,1e5,4000)*a+a
        w=np.array([W(x) for x in g]); i=np.where(w<=0)[0][0]
        s.top=brentq(W,g[i-1],g[i],xtol=1e-15,rtol=1e-15)
        s.kap=np.sqrt(s.dmu(a)-s.q**2/a**3)
        s.X=X or 34/s.kap+4*s.top
        # x(theta)=int, with H=a+(top-a)/cosh^2 theta. GL quadrature, spline inverse
        th=np.linspace(0,np.sqrt(1)*24,24001); dt=th[1]
        gx,gw=np.polynomial.legendre.leggauss(6); T=(th[:-1,None]+dt*(gx+1)/2)
        D=s.top-s.a; H=s.a+D/np.cosh(T)**2
        dx=2*D*np.sinh(T)/np.cosh(T)**3/np.sqrt(2*s.WEv(D/np.cosh(T)**2,D*np.tanh(T)**2))
        x=np.concatenate([[0],np.cumsum((dx*gw).sum(1)*dt/2)])
        k=np.searchsorted(x,s.X)
        if k>=len(x): s.X=x[-1]; k=len(x)-1
        from scipy.interpolate import make_interp_spline
        s.spl=make_interp_spline(x,th,k=5)
    def WEv(s,e,gap):
        """W_E, from the far end or from the crest (gap=top-h given accurately)"""
        x,w=np.polynomial.legendre.leggauss(24)
        h=s.a+e; d=e[...,None]; v=s.a+d*(x+1)/2
        A=(d[...,0]/2)*np.sum(w*d*(1-x)/2*(s.dmu(v)-s.q**2/v**3),-1)
        # from crest: W=int_h^top (F(a)-F(v))dv, in log-spaced variable for tall pulses
        g=gap[...,None]; r=np.log(s.top/(s.top-g)); y=s.top*np.exp(-r*(x+1)/2)
        B=(r[...,0]/2)*np.sum(w*y*(s.F(s.a)-s.F(y)),-1)
        return np.where(e<0.3*s.a*min(1,s.top-s.a),A,B)
    def mu(s,h): return -s.al/h**3 if s.beta is None else -s.al*s.beta/(h**3*(h+s.beta))
    def dmu(s,h):
        b=s.beta
        return 3*s.al/h**4 if b is None else s.al*b*(3*b+4*h)/(h**4*(h+b)**2)
    def Phi(s,h):
        b=s.beta
        if b is None: return s.al/(2*h*h)
        # antiderivative of -al*b/(h^3(h+b))
        return -s.al*b*(-1/(2*b*h*h)+1/(b*b*h)+np.log(h/(h+b))/b**3)
    def F(s,h): return s.q**2/(2*h*h)+s.mu(h)
    def WE(s,h):
        a=s.a; d=h-a
        if abs(d)<0.05*a:   # Gauss-Legendre of int (h-v)F'(v)dv, no cancellation
            x,w=np.polynomial.legendre.leggauss(16); v=a+d*(x+1)/2
            return d/2*np.sum(w*(h-v)*(s.dmu(v)-s.q**2/v**3))
        G=lambda y:-s.q**2/(2*y)+s.Phi(y)
        return G(h)-G(a)-s.F(a)*d
    def H(s,x):
        t=s.spl(np.abs(x)); return s.a+(s.top-s.a)/np.cosh(t)**2
    def waves(s,w):
        a,U,c=s.a,s.U,s.c
        k=np.roots([a,0,c*c-U*U,2*U*w,-w*w])
        # polish
        for _ in range(3): k=k-(a*k**4+(c*c-U*U)*k**2+2*U*w*k-w*w)/(4*a*k**3+2*(c*c-U*U)*k+2*U*w)
        re=k[abs(k.imag)<1e-10*abs(k)].real
        kr,kl=max(re),min(re); kd=k[np.argmax(k.imag)]
        return kr,kl,kd
    def vec(s,k,w):
        l=w/k; return np.array([1,1j*k,l,l*(l-s.U)/s.a])
    def grid(s,h=0.002):
        n=int(np.ceil(s.X/h)); s.h=s.X/n; s.n=n
        s.x2=np.linspace(0,s.X,2*n+1); s.H2=s.H(s.x2); u=s.q/s.H2
        s.gA=np.ascontiguousarray(s.dmu(s.H2)-u*u/s.H2); s.gp=u/s.H2; s.gi=1/s.H2; s.xs=s.x2[::2]
    def solve(s,w):
        if not hasattr(s,'n'): s.grid()
        kr,kl,kd=s.waves(w); X=s.X
        out=np.zeros((s.n+1,12),complex)
        out[-1]=np.concatenate([s.vec(kr,w)*np.exp(1j*kr*X),s.vec(kl,w)*np.exp(1j*kl*X),s.vec(kd,w)])
        D=lambda a:a.ctypes.data_as(ct.c_void_p)
        lib.run(s.n,ct.c_double(s.h),ct.c_double(w),D(s.gA),D(s.gp),D(s.gi),D(out))
        s.out=out; P,Lg,Dd=out[0].reshape(3,4)
        J=np.array([1,-1,1,1]); PL,LL,DL=J*P.conj(),J*Lg.conj(),J*Dd.conj()
        x=np.linalg.solve(np.array([LL,DL,-P,-Dd]).T,-PL)
        y=np.linalg.solve(np.array([P,Dd,-LL,-DL]).T,-Lg)
        s.co=(x,y)
        fl=lambda k:0.5*((w/k)**2*(w/k-s.U)/s.a+k*w)
        s.f=(fl(kr),-fl(kl)); Rp,Tp,Rm,Tm=x[0],x[2],y[0],y[2]
        q=np.sqrt(s.f[1]/s.f[0])
        return Rp,Tp,Rm,Tm,Rp*q,Rm/q
    def loss(s,W,w):
        """W vectorized; trapezoid/Simpson on both half lines"""
        s.solve(w); p,l,d=s.out[:,0],s.out[:,4],s.out[:,8]; x,y=s.co
        R=[x[2]*p+x[3]*d, l+y[0]*p+y[1]*d]
        L=[p.conj()+x[0]*l.conj()+x[1]*d.conj(), y[2]*l.conj()+y[3]*d.conj()]
        wt=np.full(s.n+1,s.h); wt[0]=wt[-1]=s.h/2
        I=[abs(np.sum(wt*(np.conj(W(s.xs))*R[i]+np.conj(W(-s.xs))*L[i])))**2 for i in(0,1)]
        return w/8*(I[0]/s.f[0]+I[1]/s.f[1])
