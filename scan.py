
#!/usr/bin/env python3
"""Synthetic scan with a single real Gaussian, centred at each X.

Dimensionless units a=c=tau=1, s=.9, sigma=2. The input to the
reconstruction consists of three low-frequency scans and the M0
integrals at X=0 and X=60. The inversion uses evenness about zero
and monotonicity on the right, no analytic formula for the pulse.
The analytic profile enters the forward problem and final comparison.
Run with OPENBLAS_NUM_THREADS=1 python scan.py --check
"""
import argparse
import numpy as np
from scipy.interpolate import CubicSpline
from probes import mesh, spectral_reading
from scatter import profile


S, W, R = .9, 2., 60.
X = np.arange(-480,480)/8


def gaussian_grid(positions,steps,cutoff):
    t,x,_ = mesh(S,W,steps,cutoff)
    _,h = profile(t,S)
    dx = (t[1]-t[0])*2*h/np.sqrt(1-S)
    dx[[0,-1]] *= .5
    readings = np.exp(-.5*((positions[:,None]-x)/W)**2)*dx
    return t,x,readings


def data(steps,cutoff,order,base):
    # Three values of omega*L, extrapolated as a quadratic in omega^2.
    full = gaussian_grid(X,steps,cutoff)
    omega = base*np.array([1.,2.,4.])
    y = np.array([v*spectral_reading(S,v,full) for v in omega])
    low = np.array([64,-20,1])@y/45
    # Finite frequency approximation of the zeroth moments.
    spots = gaussian_grid(np.array([0.,R]),steps,cutoff)
    edges = [0,.003,.03,.3,1,2.5,5,10,20]
    nodes,weights = np.polynomial.legendre.leggauss(order)
    vals = np.zeros(2)
    for lo,hi in zip(edges,edges[1:]):
        for t,w in zip(nodes,weights):
            v = lo+(hi-lo)*(1+t)/2
            vals += (hi-lo)*w*v/np.pi*spectral_reading(S,v,spots)
    return low,vals


def reconstruct(low,vals,kmax):
    # Take the odd root negative on the right. Impose zero at each
    # symmetry point of the periodic grid, then integrate in Fourier space.
    low = (low+np.roll(low[::-1],1))/2
    root = -np.sign(X)*np.sqrt(np.maximum(0.,low))
    root[0] = 0.
    k = 2*np.pi*np.fft.fftfreq(len(X),X[1]-X[0])
    mask = (abs(k)>0)&(abs(k)<=kmax)
    g = np.fft.fft(root)
    g[~mask] = 0.
    g[mask] /= 1j*k[mask]*np.exp(-.5*(W*k[mask])**2)
    h = np.fft.ifft(g).real
    h -= h[0]
    # The unknown normalization cancels when matching the central moment.
    d2 = (X/W**2)**2*np.exp(-(X/W)**2)
    a = vals[1]/(np.sqrt(np.pi)/(2*W))
    h *= (vals[0]-vals[1])/((X[1]-X[0])*(h@d2))
    return h+a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--curves", action="store_true",help="print the three plot series")
    args = parser.parse_args()
    x,h = profile(np.linspace(-12,12,24001),S)
    actual = CubicSpline(x,h)(X)
    if args.curves:
        low,vals = data(48,18,24,2.5e-5)
        recovered = reconstruct(low,vals,1.5)
        for series,step in [(low,4),(actual-1,4),(recovered-1,16)]:
            print(" ".join(f"({v:g},{y:.8f})" for v,y in zip(X[::step],series[::step])
                           if abs(v)<=20))
        return
    for setup in [(24,16,16,5.e-5)]+([(48,18,24,2.5e-5)] if args.check else []):
        low,vals = data(*setup)
        print("Steps, cutoff, order, lowest frequency:",*setup)
        print("M0 at 0 and R:",*vals)
        for kmax in [1.2,1.5,1.8]:
            result = reconstruct(low,vals,kmax)
            print("kmax, crest, maximum height error:",kmax,result[480],
                  np.max(abs(actual-result)))
            if kmax==1.5:
                print("X, low-frequency coefficient, reconstructed, exact")
                for i in [480,496,512,528,544,560,576,608,640,720,800]:
                    print(f"{X[i]:g} {low[i]:.9g} {result[i]:.9f} {actual[i]:.9f}")


if __name__ == "__main__":
    main()

