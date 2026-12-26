#!/usr/bin/env python3
"""Theorem 9.7. Exact identities and spatial moments for films with the same H."""
import math
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq


def check_identities():
    b, e, h, r = sp.symbols("b e h r", positive=True)
    s = (b+2)/3
    T = 1+e*(1/h-1)
    W = (h-1)**2*(1-b*h)/(6*h**2)
    mu = s/2-s/(2*h**2)+(T*W).diff(h)
    G = (h**3*mu.diff(h)).subs(h,1/r)
    # H''=W'(H) and H'^2=2W(H) for every member of this family.
    V = mu.diff(h)-T.diff(h)*W.diff(h)-T.diff(h,2)*W
    x, d = sp.symbols("x d")
    w = sp.exp(-d*x*x)
    g = w**2
    checks = [
        G-r-e*(r-1)*(2*r-1-b),
        V-s/h**3-(T*W.diff(h)).diff(h),
        V.subs(e,0)-1/h**4,
        (w.diff(x,3)**2/g).expand().coeff(x,6)-(g.diff(x,6)/g).expand().coeff(x,6)/64,
    ]
    for expr in checks:
        if sp.cancel(expr) != 0:
            raise ArithmeticError(expr)
    print("G, translation identity, potential and sixth derivative coefficient passed.")


s = .9
b = 3*s-2
d = (1-b)/b
lam = math.sqrt(1-s)
eps = .25


def pulse(x):
    y = lam*x/2
    z = brentq(lambda z: z+d*math.tanh(z)-y, y-d-1, y+d+1, xtol=1.e-14)
    delta = d/(math.cosh(z)**2)
    h = 1+delta
    dh = -lam*delta*math.tanh(z)/h
    ddh = delta*(2-b*h-b*h*h)/(6*h**3)
    return h, dh, ddh


def window(t):
    w = math.exp(-t*t/8)
    return -t*w/4, (t*t/16-1/4)*w, (3*t/16-t**3/64)*w


def integrand(t, X, e):
    h, dh, ddh = pulse(X+t)
    u = math.sqrt(s)/h
    w1, w2, w3 = window(t)
    F = dh*w1+h*w2
    F1 = ddh*w1+2*dh*w2+h*w3
    G = u*(w2-dh*w1/h)
    T = 1+e*(1/h-1)
    V = s/h**3+T*(1/h**4-s/h**3)-e*ddh/h**2
    return T*F1*F1 + V*F*F + 2*u*F*G + h*G*G


def integrate(fun):
    return quad(fun, -30, 30, epsabs=2.e-14, epsrel=2.e-13, points=[0])[0]


if __name__ == "__main__":
    check_identities()
    coefficient = integrate(lambda t: math.exp(-lam*t) *
                            (window(t)[2]**2+2*lam**2*window(t)[1]**2))
    print("Limiting ratio", -eps*coefficient)
    print("X, M2(0), M2(eps), ratio, estimate of epsilon")
    for X in (10, 20, 30, 40, 50):
        base, shifted = [integrate(lambda t: integrand(t,X,e)) for e in (0,eps)]
        ratio = (shifted-base)/(pulse(X)[0]-1)
        estimate = -ratio/coefficient
        print(X, base, shifted, ratio, estimate)
    if abs(estimate-eps) > 2.e-5:
        raise ArithmeticError(estimate)
