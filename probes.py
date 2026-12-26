#!/usr/bin/env python3
"""Height susceptibility of a solitary helium pulse to two localized probes.

Run in the same directory as scatter.py, using Python 3, NumPy and SciPy.
    python probes.py
    python probes.py --check
    python probes.py --moments
    python probes.py --s .9 --width 2 --omega .0001 .001 .01 .1

The variables and far-wave conventions are those of scatter.py, with
a = c = tau = 1, m = sqrt(s), and harmonic factor exp(-i*omega*time).
The perturbation of the Hamiltonian is -int P(x)*eta(x) dx. The two
probes P are a centered Gaussian of width w and x/w times this Gaussian.
The output compares the imaginary part of the driven susceptibility
against the two incident scattering overlaps and the radiated power.
The optional --moments integrates the overlap spectrum over a finite
frequency interval and compares it with two whole-line sum rules.
Its quadrature settings target the default pulse and Gaussian width.
Mesh comparisons and small residuals are floating-point diagnostics.
"""

import argparse
import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import solve_banded
from scatter import gauss, local_maps, profile, waves


def probes(x, width):
    """Last index enumerates even and odd profiles."""
    y = np.asarray(x)/width
    p = np.exp(-y*y/2)
    return np.stack((p, y*p), axis=-1)


def affine_steps(s, omega, t, width, stages):
    """Short steps Y_next = T Y + b for both forced problems."""
    nodes, a, weights = gauss(stages)
    dt = np.diff(t)
    x, h = profile(t[:-1,None]+nodes[None,:]*dt[:,None],s)
    # e = u*v + eta/h^4 - eta_xx - P, so eta_xx contains -P.
    m = np.sqrt(s)
    B = np.zeros(h.shape+(4,6), complex)
    B[:,:,0,1] = 1
    B[:,:,1,0] = (1-s*h)/h**4
    B[:,:,1,2] = m/h**2
    B[:,:,1,3] = -1
    B[:,:,1,4:] = -probes(x,width)
    B[:,:,2,0] = 1j*omega
    B[:,:,3,0] = -1j*omega*m/h**2
    B[:,:,3,2] = 1j*omega/h
    B *= (2*dt[:,None]*h/np.sqrt(1-s))[:,:,None,None]
    blocks = B[:,:,:,:4][:,:,:,None,:]*a[None,:,None,:,None]
    n = 4*stages
    D = np.linalg.solve(np.eye(n)-blocks.reshape(-1,n,n),B.reshape(-1,n,6))
    step = np.einsum('j,ijkl->ikl',weights,D.reshape(-1,stages,4,6))
    return np.eye(4)+step[:,:,:4], step[:,:,4:]


def match(maps, dual, left, right, source=None):
    """Banded solve. The two columns of the solution have separate data."""
    N = len(maps)
    size = 4*(N+1)
    ab = np.zeros((11,size),complex)
    rhs = np.zeros((size,2),complex)
    for i in range(4):
        for j in range(4):
            ab[7+i-j,j:4*N:4] = -maps[:,i,j]
        ab[3,4+i::4] = 1
    for i in range(2):
        for j in range(4):
            ab[5+i-j,j] = dual[2*i,j]
            ab[7+i-j,size-4+j] = dual[1+2*i,j]
    if source is not None:
        rhs[2:-2] = source.reshape(-1,2)
    rhs[0] = left
    rhs[-2] = right
    return solve_banded((5,5),ab,rhs,overwrite_ab=True).reshape(N+1,4,2)


def mesh(s, width, steps, cutoff):
    """Trapezoid weights for both probes with the exact dx/dt Jacobian."""
    N = 2*int(np.ceil(cutoff*steps))
    t = np.linspace(-cutoff,cutoff,N+1)
    x,h = profile(t,s)
    if x[-1] < 10*width:
        raise ValueError("Increase cutoff to resolve the Gaussian tails.")
    dx = (2*cutoff/N)*2*h/np.sqrt(1-s)
    dx[[0,-1]] *= .5
    return t, x, probes(x,width).T*dx


def spectral_reading(s, omega, grid, stages=4):
    """Imaginary susceptibility from two homogeneous unit incident waves."""
    t,x,readings = grid
    k, vectors, flux2 = waves(s,omega)
    dual = np.linalg.inv(vectors)
    F = np.abs(flux2)/2  # scatter.waves gives twice the signed averaged flux
    T0 = local_maps(s,omega,t,stages)
    incident = match(T0,dual,[np.exp(1j*k[0]*x[0]),0],
                     [0,np.exp(1j*k[1]*x[-1])])
    overlaps = readings @ incident[:,0,:]
    return (omega/8)*(abs(overlaps)**2 @ (1/F))


def response(s, omega, width=2., steps=24, cutoff=16., stages=4):
    """Return complex susceptibility, overlap prediction and 2*power/omega."""
    if not (2/3 < s < 1 and omega > 0 and width > 0 and steps > 0
            and cutoff > 0 and stages >= 2):
        raise ValueError("Check s, omega, width, steps, cutoff and stages.")
    grid = mesh(s,width,steps,cutoff)
    t, _, readings = grid
    _, vectors, flux2 = waves(s,omega)
    dual = np.linalg.inv(vectors)
    F = np.abs(flux2)/2
    # Outgoing solution, no incident waves. Read off its height and far powers.
    T, source = affine_steps(s,omega,t,width,stages)
    forced = match(T,dual,0,0,source)
    chi = np.diag(readings @ forced[:,0,:])
    power = (F[1]*abs(dual[1] @ forced[0])**2
             + F[0]*abs(dual[0] @ forced[-1])**2)

    prediction = spectral_reading(s,omega,grid,stages)
    return chi, prediction, 2*power/omega


def low_limits(s, width=2.):
    """Predict lim chi_even''/omega and lim omega*chi_odd'' independently."""
    m, b = np.sqrt(s), 3*s-2
    signs = np.array([1.,-1.])
    d, scale = (1-b)/b, 2/np.sqrt(1-s)
    A = (signs*(3*s*s+4)+8*m)/(2*(s+2))
    # Derivative in direction (da,dU)=(1,sign-A) with alpha,tau fixed.
    ds = 3*s+2*m*(signs-A)
    dd = -3*ds/b**2
    dlogscale = 2+ds/(2*(1-s))

    def integrand(t):
        x,h = profile(t,s)
        even,odd = probes(x,width)
        z = np.tanh(t)
        dxdt = scale*h
        dhdt = -2*d*z/np.cosh(t)**2
        # The parameter derivative is at fixed physical x.
        dt = -((t+d*z)*dlogscale+dd*z)/h
        dh = h+dd/np.cosh(t)**2+dhdt*dt
        return np.stack((even*dh*dxdt,odd*A*dhdt))

    # Both integrands are even. The linear part of x(t) bounds the tail.
    stop = min(40.,14*width/scale)
    I = 2*quad_vec(integrand,0,stop,epsabs=1e-12,epsrel=1e-12)[0]
    return (I**2 @ (1/(m+signs)**2))/4


def spatial_moments(s, width):
    """Integrals giving the first and third odd moments and translation term."""
    b, m = 3*s-2, np.sqrt(s)
    pu = 8*np.sqrt(3)*(b+8)*np.sqrt(1-b)/(3*b**3)
    scale = 2/np.sqrt(1-s)

    def integrand(t):
        x,h = profile(t,s)
        jac = scale*h
        hp = -2*((1-b)/b)*np.tanh(t)/(np.cosh(t)**2*jac)
        hpp = .5*s*(h**-2-1)-(h**-3-1)/3
        u,up = m/h,-m*hp/h**2
        y = x/width
        p = probes(x,width)
        dp = p[0]*np.array([-y,1-y**2])/width
        d2p = p[0]*np.array([y**2-1,y**3-3*y])/width**2
        d3p = p[0]*np.array([3*y-y**3,-y**4+6*y**2-3])/width**3
        L,N = hp*dp+h*d2p, up*dp+u*d2p
        dL = hpp*dp+2*hp*d2p+h*d3p
        return jac*np.stack((p*hp,h*dp**2,dL**2+L**2/h**4+2*u*L*N+h*N**2))

    stop = min(40.,14*width/scale)
    shift, second, fourth = quad_vec(integrand,-stop,stop,
                                      epsabs=1.e-12,epsrel=1.e-12)[0]
    pole = shift**2/pu
    return np.stack((second+pole,fourth)), pole


def integrated_moments(s, width, steps, cutoff, order):
    """Gauss-Legendre on eight intervals. Very narrow probes need a higher cap."""
    grid = mesh(s,width,steps,cutoff)
    edges = [0,.003,.03,.3,1,2.5,5,10,20]
    nodes,weights = np.polynomial.legendre.leggauss(order)
    total = np.zeros((2,2))
    for lo,hi in zip(edges,edges[1:]):
        for t,w in zip(nodes,weights):
            omega = lo+(hi-lo)*(1+t)/2
            y = spectral_reading(s,omega,grid)
            total += ((hi-lo)*w*omega/np.pi)*np.stack((y,omega**2*y))
    return total


def moment_check(args):
    """Compare truncated spectral moments and independent spatial formulas."""
    expected, pole = spatial_moments(args.s,args.width)
    print("Predicted coefficients of the real double pole (even,odd):",
          *(f"{v:.11g}" for v in pole))
    print("Moment order, spatial and spectral values (even,odd), max rel. error")
    for factor,order in [(1,16)]+([(2,24)] if args.check else []):
        steps,cutoff = factor*args.steps,args.cutoff+2*(factor-1)
        total = integrated_moments(args.s,args.width,steps,cutoff,order)
        print(f"omega up to 20, {order} nodes per interval, {steps} steps, cutoff {cutoff:g}")
        for i in range(2):
            discrepancy = np.max(abs(total[i]-expected[i])/abs(expected[i]))
            print(2*i+1, *(f"{v:.12g}" for v in expected[i]),
                  *(f"{v:.12g}" for v in total[i]), f"{discrepancy:.4g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s",type=float,default=.9)
    parser.add_argument("--width",type=float,default=2.)
    parser.add_argument("--omega",nargs="+",type=float,
                        default=[.0001,.001,.01,.03,.1,.3])
    parser.add_argument("--steps",type=int,default=24)
    parser.add_argument("--cutoff",type=float,default=16.)
    parser.add_argument("--check",action="store_true",help="refine mesh and cutoff")
    parser.add_argument("--moments",action="store_true",help="also estimate the two sum rules")
    args = parser.parse_args()
    print("Limits chi_even''/omega and omega*chi_odd'' at zero:",
          *(f"{v:.11g}" for v in low_limits(args.s,args.width)))
    print("omega       chi_even''     chi_odd''      even/omega     odd*omega"
          "       overlap_err   power_err"+("      mesh_err" if args.check else ""))
    def relative(x,y):
        return np.max(np.abs(x-y)/np.maximum(abs(x),1.e-30))
    for w in args.omega:
        chi, pred, power = response(args.s,w,args.width,args.steps,args.cutoff)
        ev,od = chi.imag
        errors = [relative(chi.imag,pred),relative(chi.imag,power)]
        if args.check:
            refined = response(args.s,w,args.width,2*args.steps,args.cutoff+2)[0]
            errors.append(relative(chi.imag,refined.imag))
        print(f"{w:<9.5g}"," ".join(f"{z:14.7g}" for z in [ev,od,ev/w,od*w]),
              " ".join(f"{e:12.4g}" for e in errors))


    if args.moments:
        moment_check(args)


if __name__ == "__main__":
    main()
