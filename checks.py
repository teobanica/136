#!/usr/bin/env python3
"""Independent phase quadrature, laboratory scales and scattering checks."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scatter import scatter, slopes


def phase(lam, height):
    # Units a=alpha=1. lam=a/beta; r0=1, delta=1-1/height.
    d = 1-1/height
    def G(t):
        return t*t*(3*t+4*lam)/(t+lam)**2
    def Gp(t):
        return t*(3*t**2+9*lam*t+8*lam**2)/(t+lam)**3
    def integrate(f):
        return quad(f, 0, 1, epsabs=1e-12, epsrel=1e-12)[0]
    q2 = 2*integrate(lambda v:(1-v)*G(1-d*v))
    z0 = brentq(lambda z:G(1-d*z)-q2,0,1,xtol=1e-15)
    # Divided differences avoid subtracting comparable terms at both endpoints.
    def integrand(t):
        t *= np.pi/2
        z = z0+(1-z0)*np.sin(t)**2
        R = integrate(lambda v:v*(1-v)*integrate(
            lambda u:Gp(1-d*v*(z+u*(1-z)))))
        D = integrate(lambda u:Gp(1-d*(z0+u*(z-z0))))
        return (1-z0)*np.sin(t)**2*np.sqrt(D/(2*R))/z
    return integrate(integrand)


def curves():
    for s in [.75,.8,.9]:
        x = np.arange(-3,-.99,.025)
        y = np.array([abs(scatter(s,10**p,24,16)[1][0,0])**2 for p in x])
        print(s,' '.join('(%0.3f,%0.6f)'%(p,np.log10(t)) for p,t in zip(x,y)))


def main():
    print('Phase cycles for crest ratios 1.2, 2, 10, 100')
    for lam in [0,.05,.5,1,10]:
        f = np.array([phase(lam,h) for h in [1.2,2,10,100]])
        print(lam,' '.join(f'{v:.6f}' for v in f))
        if lam == 0:
            assert max(abs(f-(np.sqrt(3)-1))) < 1.e-10
        else:
            assert max(f) < np.sqrt(3)-1
    print('a [nm], c, ell [nm], ac, maximum speed at s=.99, separation [micrometres], Bond ratio')
    for a,alpha,sigma in [(6.7e-9,3.5e-24,3.54e-4),(100e-9,2.6e-24,3.79e-4)]:
        c = np.sqrt(3*alpha/a**3)
        ell = np.sqrt(sigma*a/145)/c
        s = .99
        b = 3*s-2
        w = np.sqrt(2/(3*s))
        width = 4*ell/np.sqrt(1-s)*(np.arctanh(w)+(1-b)*w/b)
        print(a*1e9,c,ell*1e9,a*c,c*np.sqrt(s)*(1-b),width*1e6,(ell/a)**2)
    print('Tall pulses. Columns xi=1/(4 sqrt(12)),1/sqrt(12),2/sqrt(12),4/sqrt(12)')
    xi = np.array([.25,1,2,4])/np.sqrt(12)
    for b in [.1,.05,.02,.01,.005,.002]:
        row = []
        diff = 0.
        for x in xi:
            F = scatter((2+b)/3,b*b*x,32,16)[1]
            F2 = scatter((2+b)/3,b*b*x,64,18)[1]
            diff=max(diff,np.max(abs(F-F2)))
            row.append(abs(F[0,0])**2)
        print(b,' '.join(f'{v:.6f}' for v in row), 'matrix change',diff)
    print('limit',12*xi**2/(1+12*xi**2))
    print('Normalized low frequency slope tests')
    for s in [.7,.75,.8,.85,8/9,.9,.95,.99]:
        w = (1-s)**1.5*1.e-4
        S,F = scatter(s,w,32,16)
        m = np.sqrt(s)
        d = 6*s*np.sqrt(1-s)*(3*s+2)/((s+2)*(3*s-2)**2)
        e = np.max(abs(S.imag/w-slopes(s)) / (1+abs(slopes(s))))
        ratio = (slopes(s)[1,0]-slopes(s)[0,1])/d
        assert np.isclose(ratio,4*m*(3*s-2)/((1-s)**2*(3*s+2)))
        assert np.max(abs(F.conj().T@F-np.eye(2))) < 1.e-6
        print(s, F[0,0].imag/w, d, 'max scaled error',e)
        assert e < 1.e-3


if __name__ == '__main__':
    import sys
    if '--curves' in sys.argv:
        curves()
    else:
        main()

