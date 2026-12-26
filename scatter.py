#!/usr/bin/env python3
"""Scattering by a stationary elevation pulse in a uniform helium film.

The far thickness, long-wave speed, dispersion length and time unit are
a, c, ell=sqrt(tau*a)/c and ell/c. Thus a=c=tau=1 below. The far
flow speed m>0 is sqrt(s). Time dependence exp(-i*omega*t). Incoming and
outgoing amplitudes refer to the height perturbation, with the phase
origin at the pulse crest. No incident evanescent waves.

Requirements: Python 3, NumPy, SciPy. Try:
  python scatter.py
  python scatter.py --s .9 --omega .0003 .001 .003 .01 --check
  python scatter.py --low

The mesh, truncation and unitarity errors are diagnostics, not rigorous
bounds. At very small frequencies the translation mode makes the solve
ill-conditioned. Always compare multiple frequencies, lengths and meshes.
"""
import argparse
import numpy as np
from numpy.polynomial import Polynomial
from scipy.linalg import solve_banded


def profile(t, s):
    """Exact pulse, with x'(t) = 2 h(t)/sqrt(1-s). Here t is a coordinate."""
    b, delta = 3.0*s - 2.0, 1.0-s
    d = 3.0*delta/b
    return (2.0/np.sqrt(delta)*(t + d*np.tanh(t)), 1.0 + d/np.cosh(t)**2)


def waves(s, omega):
    """Modes ordered as right, left, decaying to right, decaying to left."""
    m = np.sqrt(s)
    k = np.roots([1, 0, 1-s, 2*m*omega, -omega**2])
    real = k[np.isreal(k)].real
    if real.size != 2:
        raise ArithmeticError("The dispersion polynomial must have two real roots.")
    k = np.array([real.max(), real.min(), k[k.imag>0][0], k[k.imag<0][0]])
    j = omega/k
    vectors = np.array([np.ones(4), 1j*k, j, j*(j-m)])
    # Conserved flux Re(conj(J)*B) + omega*Im(conj(eta)*eta').
    flux = (j[:2]**2*(j[:2]-m) + omega*k[:2]).real
    return k, vectors, flux


def gauss(n):
    """n-stage Gauss collocation coefficients on [0,1]."""
    nodes, weights = np.polynomial.legendre.leggauss(n)
    nodes = (nodes+1)/2
    a = np.empty((n,n))
    for j in range(n):
        p = Polynomial.fromroots(np.delete(nodes,j))
        a[:,j] = p.integ()(nodes)/p(nodes[j])
    return nodes, a, weights/2


def local_maps(s, omega, t, n):
    """Construct independent short transfer maps, never a long product."""
    nodes, a, weights = gauss(n)
    dt = np.diff(t)
    _, h = profile(t[:-1,None]+nodes[None,:]*dt[:,None], s)
    # Spatial state Y=(eta, eta', J, B) with
    # J=u*eta+h*v and B=u*v+eta/h**4-eta'', u=m/h.
    M = np.zeros(h.shape+(4,4), complex)
    M[:,:,0,1] = 1
    M[:,:,1,0] = (1-s*h)/h**4
    M[:,:,1,2] = np.sqrt(s)/h**2
    M[:,:,1,3] = -1
    M[:,:,2,0] = 1j*omega
    M[:,:,3,0] = -1j*omega*np.sqrt(s)/h**2
    M[:,:,3,2] = 1j*omega/h
    M *= (2*dt[:,None]*h/np.sqrt(1-s))[:,:,None,None]
    # Stage increments D_i=M_i (Y + sum_j a_ij D_j).
    blocks = M[:,:,:,None,:]*a[None,:,None,:,None]
    increments = np.linalg.solve(np.eye(4*n)-blocks.reshape(-1,4*n,4*n),
                                 M.reshape(-1,4*n,4)).reshape(-1,n,4,4)
    return np.eye(4) + np.einsum('j,ijkl->ikl',weights,increments)


def scatter(s, omega, steps=20, cutoff=14., stages=4):
    """Return height S and flux-normalized S. Rows and columns both left,right."""
    if not (2/3 < s < 1 and omega > 0 and cutoff > 0 and steps > 0 and stages>=2):
        raise ValueError("Require 2/3<s<1, omega,cutoff,steps>0 and stages>=2.")
    N = 2*int(np.ceil(cutoff*steps))
    t = np.linspace(-cutoff,cutoff,N+1)
    X = profile(cutoff,s)[0]
    k, vectors, flux = waves(s,omega)
    dual = np.linalg.inv(vectors)
    maps = local_maps(s,omega,t,stages)
    # Unknowns Y(t_j). First and last two rows impose incident conditions.
    # Interior rows impose Y(t_{j+1}) - maps[j] @ Y(t_j) = 0.
    size = 4*(N+1)
    ab = np.zeros((11,size),complex)
    rhs = np.zeros((size,2),complex)
    for i in range(4):
        for j in range(4):
            ab[5+2+i-j,j:4*N:4] = -maps[:,i,j]
        ab[5-2,4+i::4] = 1
    for i in range(2):
        for j in range(4):
            ab[5+i-j,j] = dual[2*i,j]
            ab[5+2+i-j,size-4+j] = dual[1+2*i,j]
    rhs[0,0] = np.exp(-1j*k[0]*X)
    rhs[-2,1] = np.exp(1j*k[1]*X)
    Y = solve_banded((5,5),ab,rhs,overwrite_ab=True,check_finite=False)
    S = np.array([np.exp(1j*k[1]*X)*(dual[1]@Y[:4]),
                  np.exp(-1j*k[0]*X)*(dual[0]@Y[-4:])])
    weight = np.sqrt(abs(flux))
    Sf = S*weight[::-1,None]/weight[None,:]
    return S, Sf


def slopes(s):
    """Analytic coefficient of i*omega for the height scattering matrix."""
    m = np.sqrt(s)
    a = 6*s/(np.sqrt(1-s)*(s+2)*(3*s-2)**2)
    def r(u):
        return a*(1+u)**2*(3*s+2)
    def t(u):
        return a*(1-u)*(s+8*u+6)/(1+u)
    return np.array([[r(m), t(-m)], [t(m), r(-m)]])


def low_check(args):
    """Compare four independently computed numerical derivatives to theory."""
    s = args.s
    expected = slopes(s)
    f = (1-s)**1.5
    print("Imaginary parts divided by omega. Height amplitudes.")
    print("omega              rL               rR               tL                tR")
    def row(label, M):
        print(f"{label:<11} "+ " ".join(f"{z:16.10g}"
              for z in [M[0,0], M[1,1], M[1,0], M[0,1]]))
    for w in f*np.array([1.e-3, 5.e-4, 2.e-4, 1.e-4, 5.e-5]):
        S, _ = scatter(s,w,args.steps,args.cutoff,args.stages)
        row(f"{w:.5g}",S.imag/w)
    row("theory",expected)
    print("Flux-normalized reflection slope",expected[0,0]*(1-np.sqrt(s))/(1+np.sqrt(s)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s",type=float,default=.9)
    parser.add_argument("--omega",nargs="+",type=float,default=[.0001,.001,.005,.01,.03,.1,.3])
    parser.add_argument("--steps",type=int,default=20,help="subintervals per unit coordinate")
    parser.add_argument("--cutoff",type=float,default=14.)
    parser.add_argument("--stages",type=int,default=4)
    parser.add_argument("--check",action="store_true",help="also refine mesh and length")
    parser.add_argument("--low",action="store_true",help="run a separate low-frequency test")
    args = parser.parse_args()
    print(f"s={args.s:.10g}, m={np.sqrt(args.s):.10g}, stages={args.stages}, steps={args.steps}, cutoff={args.cutoff:g}")
    if args.low:
        low_check(args)
        return
    print("omega      Re(rL)        Im(rL)        R_flux       |rL|/omega   |rL_flux|/omega   unitarity" +
          ("      mesh_diff      length_diff" if args.check else ""))
    for w in args.omega:
        def solve(p,d):
            return scatter(args.s,w,p,d,args.stages)
        S,F = solve(args.steps,args.cutoff)
        r,f = S[0,0], F[0,0]
        vals = [r.real,r.imag,abs(f)**2,abs(r)/w,abs(f)/w,
                np.max(abs(F.conj().T@F-np.eye(2)))]
        if args.check:
            _,F1 = solve(2*args.steps,args.cutoff)
            _,F2 = solve(args.steps,args.cutoff+2)
            vals.extend([np.max(abs(F1-F)),np.max(abs(F2-F))])
        print(f"{w:<9.4g} "+" ".join(f"{z:13.6e}" for z in vals))


if __name__ == "__main__":
    main()
