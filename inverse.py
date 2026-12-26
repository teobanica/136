#!/usr/bin/env python3
"""Check current and height recovery with one Gaussian window.

Run alongside probes.py and scatter.py using Python 3, NumPy and SciPy.
    OPENBLAS_NUM_THREADS=1 python inverse.py --check

Units a=c=tau=1, W=exp(i*k*x)*exp(-(x-X)^2/8). For positive frequency
the readings are the imaginary height susceptibilities from scattering
overlaps. The negative-frequency contribution uses the conjugate window.
Both moments are compared with independent spatial integrals. The second
moment's leading coefficient is recovered from four squared carriers.
These are floating-point diagnostics with finite integration cutoffs.
"""
import argparse
import numpy as np
from scipy.integrate import quad_vec
from probes import mesh, spectral_reading
from scatter import profile


S, X, WIDTH = 0.9, 3.0, 2.0
K = 0.4*np.arange(-3,4)


def spectral(steps, cutoff, order, cap):
    """Integrate omega^2 times the difference and omega^3 times the sum."""
    t, x, _ = mesh(S, WIDTH, steps, cutoff)
    _, h = profile(t, S)
    dx = (t[1]-t[0])*2*h/np.sqrt(1-S)
    dx[[0,-1]] *= .5
    w = np.exp(-.5*((x-X)/WIDTH)**2)
    grid = t, x, np.exp(-1j*K[:,None]*x)*(w*dx)
    edges = [0,.003,.03,.3,1,2.5,5,10,15,20]
    if cap > 20:
        edges.append(cap)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    total = np.zeros((2,len(K)))
    for lo, hi in zip(edges, edges[1:]):
        for node, weight in zip(nodes, weights):
            omega = lo + (hi-lo)*(1+node)/2
            y = spectral_reading(S, omega, grid)
            pair = np.stack((y-y[::-1], omega*(y+y[::-1])))
            total += (hi-lo)*weight*omega**2/(2*np.pi)*pair
    return total


def spatial():
    """M1 per unit current, M2, and the coefficient of k^6 in M2."""
    m = np.sqrt(S)
    norm = WIDTH*np.sqrt(np.pi)
    current_factor = 2*norm*(K**3 + 3*K/(2*WIDTH**2))

    def integrand(t):
        x, h = profile(t, S)
        jac = 2*h/np.sqrt(1-S)
        hp = -2*(h-1)*np.tanh(t)/jac
        hpp = .5*S*(h**-2-1)-(h**-3-1)/3
        u, up = m/h, -m*hp/h**2
        # Strip the common W factor from its first three derivatives.
        d = 1/WIDTH**2
        a = 1j*K-(x-X)*d
        b, c = a*a-d, a**3-3*d*a
        L, N = hp*a+h*b, up*a+u*b
        dL = hpp*a+2*hp*b+h*c
        energy = (abs(dL)**2+abs(L)**2/h**4
                  + 2*u*(L.conj()*N).real+h*abs(N)**2)
        return jac*np.exp(-d*(x-X)**2)*np.append(energy,h*h)

    vals = quad_vec(integrand, -8., 8., epsabs=1e-12, epsrel=1e-12)[0]
    return current_factor, vals[:-1], vals[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="also refine mesh, length and frequency quadrature")
    args = parser.parse_args()
    factor, expected, lead = spatial()
    print(f"s={S}, X={X}, width={WIDTH}, q={np.sqrt(S):.12g}, "
          f"integral H^2 w^2={lead:.12g}")
    runs = [(24,16,16,20)] + ([(48,18,24,30)] if args.check else [])
    for steps, cutoff, order, cap in runs:
        first, second = spectral(steps, cutoff, order, cap)
        print(f"steps={steps}, cutoff={cutoff}, Gauss order={order}, omega max={cap}")
        print("    k     M1(spectral)     M1(spatial)     M2(spectral)     M2(spatial)")
        for k, a, b, c, d in zip(K, first, factor*np.sqrt(S), second, expected):
            print(f"{k:5.1f} {a:16.10g} {b:15.10g} {c:16.10g} {d:15.10g}")
        positive = K > 0
        q = first[positive]/factor[positive]
        z = K[K>=0]**2
        coeff = np.linalg.solve(np.vander(z,4,increasing=True), second[K>=0])
        print("q from positive k:", *(f"{v:.12g}" for v in q))
        print("M2 coefficients in ascending powers of k^2:",
              *(f"{v:.12g}" for v in coeff))
        print("Max rel. errors in q, M2 and leading coefficient:",
              f"{np.max(abs(q/np.sqrt(S)-1)):.4g}",
              f"{np.max(abs(second/expected-1)):.4g}",
              f"{abs(coeff[-1]/lead-1):.4g}")


if __name__ == "__main__":
    main()
