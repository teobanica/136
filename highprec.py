"""Adapted from Claude, report on stick-3. High precision sign changes of the reflection amplitude: Frobenius at infinity, then Taylor steps.
These are numerical midpoint operations, not certified enclosures.
Only certify.py is used in the interval proof.
"""
import sys
from flint import arb,acb,acb_mat,arb_poly,ctx
ctx.prec=500
def P0(s,W):
    i=acb(0,1); m=s.sqrt(); de=(1-s).sqrt(); d=3*(1-s)/(3*s-2); rho=1+2*d-2*(d*(d+1)).sqrt()
    D=arb_poly([1,rho-1]); B=arb_poly([1,rho**2-1]); one=arb_poly([1,-1]); Q=one*D**2*B**3
    E={(0,1):B**4,(1,0):D**8-s*D**6*B,(1,2):m*D**4*B**2,(1,3):-B**4,(2,0):W*B**4,(3,0):-W*m*D**4*B**2,(3,2):W*D**2*B**3}
    return m,de,1/(1+rho),Q,{k:(-1/de)*p for k,p in E.items()}   # rows 2,3 still need a factor i
def mats(E,sh,n):
    out=[]
    F={k:p(arb_poly([sh,1])) for k,p in E.items()}
    for j in range(n):
        M=acb_mat(4,4)
        for (r,c),p in F.items(): M[r,c]=p[j]*(acb(0,1) if r>1 else 1)
        out.append(M)
    return out
def cols(s,W):
    m,de,vc,Q,E=P0(s,W); i=acb(0,1)
    ks=[k for k in arb_poly([-W*W,2*m*W,1-s,0,1]).complex_roots(tol=arb(2)**(-450),maxprec=4000)]
    re=[k for k in ks if abs(float(k.imag.mid()))<1e-30]; up=[k for k in ks if float(k.imag.mid())>1e-30]
    kr=[acb(k.real.mid()) for k in re if float(k.real.mid())>0][0]; kl=[acb(k.real.mid()) for k in re if float(k.real.mid())<0][0]; up=[acb(up[0].real.mid(),up[0].imag.mid())]
    PJ=mats(E,arb(0),9); q=[Q[j] for j in range(9)]; C0=PJ[0]
    v1=arb('0.45'); N=int(ctx.prec/1.1)+40; Y=[]
    lam=[]
    for k in (kr,kl,up[0]):
        l=-i*k/de; lam.append(l); y=[acb_mat([[1],[i*k],[W/k],[(W/k)*(W/k-m)]])]
        for n in range(1,N):
            z=acb_mat(4,1)
            for j in range(1,min(8,n)+1): z+=PJ[j]*y[n-j]-y[n-j]*(q[j]*(l+n-j))
            A=acb_mat(4,4); 
            for a in range(4): A[a,a]=l+n
            y.append(((A-C0).solve(z)))
            y[-1]=acb_mat([[y[-1][a,0].mid()] for a in range(4)])
        t=y[-1]
        for u in reversed(y[:-1]): t=t*v1+u
        Y.append(t*(acb(v1)**l))
    Z=acb_mat([[Y[c][r,0].mid() for c in range(3)] for r in range(4)])
    v=v1
    while float((vc-v).mid())>0:
        h=(1-v)*arb('0.5'); h=h.mid()
        if float((v+h-vc).mid())>0: h=(vc-v).mid(); last=True
        else: last=False
        PJ=mats(E,v,9); qq=(Q*arb_poly([0,1]))(arb_poly([v,1])); q=[qq[j] for j in range(10)]
        a=[Z]; n_=int(ctx.prec)+20
        for n in range(n_):
            z=acb_mat(4,3)
            for j in range(0,min(8,n)+1): z+=PJ[j]*a[n-j]
            for j in range(1,min(9,n)+1): z-=a[n-j+1]*(q[j]*(n-j+1))
            u=z*(1/(q[0]*(n+1))); a.append(acb_mat([[u[r,c].mid() for c in range(3)] for r in range(4)]))
        t=a[-1]
        for u in reversed(a[:-1]): t=t*h+u
        Z=acb_mat([[t[r,c].mid() for c in range(3)] for r in range(4)]); v=(v+h).mid()
        if last: break
    fl=lambda k:(W/k)**2*(W/k-m)+k*W
    return Z,(fl(kl)/fl(kr)).abs_upper()
def refl(s,W):
    Z,rat=cols(arb(s),arb(W)); J=[1,-1,1,1]
    c=lambda k:[Z[r,k] for r in range(4)]; g=lambda k:[J[r]*Z[r,k].conjugate() for r in range(4)]
    det=lambda *a:acb_mat([list(x) for x in zip(*a)]).det()
    num=det(c(0),c(2),g(0),g(2)); den=det(c(0),c(2),g(1),g(2))
    return (1 if float((num.imag/den.abs_upper()*arb(10)**60).mid())>0 else -1), float((num/den).abs_upper().log().mid())/2.302585092994+float(rat.log().mid())/2/2.302585092994
