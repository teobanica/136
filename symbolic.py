#!/usr/bin/env python3
"""Exact algebra checks for the inverse theorem, virial and scattering slopes."""
import sympy as sp


def zero(expr):
    val = sp.factor(sp.cancel(expr))
    if val != 0:
        raise ArithmeticError(val)


def phase():
    z, t, k = sp.symbols("z t k")
    theta = sp.symbols("theta",real=True)
    U = z**2*(1-z)
    # First variation at the cubic, after cancelling the endpoint factors.
    for j, expected in zip((1,2,3),(0,sp.Rational(1,6),sp.Rational(7,18))):
        g = sp.cancel((-(U*z**j).diff(z,2)/2-(3*z-1)*z**j)/z)
        zero(sp.integrate(g.subs(z,(2+sp.cos(theta))/3),(theta,0,sp.pi))-expected*sp.pi)
    # Taylor coefficients of the comparison with the projective orbit.
    a,b,c = sp.symbols("a b c")
    R = 1+a*t*(1+z)+b*t**2*(1+z+z**2)+c*t**3*(1+z+z**2+z**3)
    p = R.diff(z).subs(z,0)/(2*R.subs(z,0))
    diff = sp.series(R/R.subs(z,0)-(1-p*z)**-2,t,0,4).removeO().expand()
    zero(diff.coeff(t,2)-(b-3*a**2/4)*z**2)
    zero(diff.subs({a:4*k,b:12*k**2,c:28*k**3})-4*k**3*t**3*(z**2-z**3))
    print("Cubic variation and inverse theorem passed.")


def virial():
    x = sp.symbols("x")
    F,K,f = [sp.Function(u)(x) for u in ("F","K","f")]
    n = -F.diff(x)/F
    V = (K*F.diff(x,2)).diff(x)/F.diff(x)
    def B(y):
        return -(K*y.diff(x)).diff(x)+V*y
    A = 3*K*n.diff(x)+K.diff(x)*n
    h = A*(f.diff(x)+n*f)
    zero(-n*B(f.diff(x))+B(n*f).diff(x)+h.diff(x)-n*h)
    print("Virial factorization passed.")


def slopes():
    # Keep b independent until all physical parameter derivatives are taken.
    a,U,L,c,b,m = sp.symbols("a U L c b m",positive=True)
    N = 4*a*L*(b+2)*sp.sqrt(1-b)/(3*b**2)
    J = -4*U*L*sp.sqrt(1-b)/b
    P = -U*N-a*J
    def da(f):
        return f.diff(a)+(2*L*f.diff(L)+3*(b+2)*f.diff(b))/a
    def du(f):
        return f.diff(U)+2*(b+2)*f.diff(b)/U
    def subst(f):
        return sp.factor(f).subs({U:c*m,b:3*m**2-2})
    zero(du(P)-8*a*L*sp.sqrt(1-b)*(b+8)/(3*b**3))
    p = c/a
    A = sp.factor((da(P)+J+p*(du(P)+N))/du(P))
    zero(subst(A)-c*(3*m**4+8*m+4)/(2*a*(m**2+2)))
    x,y = [sp.factor(da(f)+(p-A)*du(f)) for f in (N,J)]
    r = subst((y/p-x)/(2*(U-c)))
    t = subst((x+y/p)/(2*(U+c)))
    D = 2*sp.sqrt(3)*L*m**2/(c*sp.sqrt(1-m**2)*(m**2+2)*(3*m**2-2)**2)
    zero(r-D*(1+m)**2*(3*m**2+2))
    zero(t-D*(1-m)*(m**2+8*m+6)/(1+m))
    d = r*(1-m)/(1+m)
    zero((t-t.subs(m,-m))/d-4*m*(3*m**2-2)/((1-m**2)**2*(3*m**2+2)))
    zero(((3*m**2-2)**2*d).cancel().subs({m:sp.sqrt(sp.Rational(2,3)),L:sp.sqrt(3),c:1})-2*sp.sqrt(3))
    print("Momentum, translation residue, slopes, inverse ratio and tall limit passed.")


if __name__ == "__main__":
    phase()
    virial()
    slopes()

