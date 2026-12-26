#!/usr/bin/env python3
"""Ball-arithmetic proof of perfect transmission in fifteen intervals.

See Section 11 of Third sound and acoustic horizons on a helium stick.
Requires python-flint. All parameters enter as rational strings. All
decisions in the certificate use strict inequalities between real balls.
"""
from flint import arb, acb, acb_mat, arb_poly, ctx
from time import perf_counter
from decimal import Decimal
from concurrent.futures import ProcessPoolExecutor
import argparse

# Decimal midpoints refined from the numerical search in Claude's report.
# Only the subsequent ball computations are used to prove existence.
MIDPOINTS = {
    "3/4": ("0.045786211226", "0.109611071765", "0.193863864389",
            "0.298445678836", "0.423271443175"),
    "4/5": ("0.081705761195", "0.198405560120", "0.347424458344",
            "0.530283354946", "0.748514723059"),
    "9/10": ("0.162869819192", "0.394870198870", "0.680031474934",
             "1.026920075192", "1.444429735507"),
}
RADIUS = Decimal("1e-12")
PREC, N = 9400, 1260


def require(condition):
    if not condition:
        raise ArithmeticError("Inconclusive enclosure")


def right_columns(s, omega, N):
    i = acb(0, 1)
    m, delta = s.sqrt(), (1-s).sqrt()
    d = 3*(1-s)/(3*s-2)
    rho = (1+2*d)-2*(d*(d+1)).sqrt()
    require(rho > 0 and rho < 1)
    v = 1/(1+rho)                 # value at the crest
    D = arb_poly([1, rho-1])
    B = arb_poly([1, rho**2-1])
    Q = arb_poly([1,-1])*D**2*B**3
    # Q C, with v Y_v=C(v)Y. The four entries of Y are eta, eta_x, j, e.
    P = {(0,1): B**4,
         (1,0): D**8-s*D**6*B, (1,2): m*D**4*B**2, (1,3): -B**4,
         (2,0): i*omega*B**4,
         (3,0): -i*omega*m*D**4*B**2, (3,2): i*omega*D**2*B**3}
    P = {key: (-1/delta)*p for key,p in P.items()}
    require(Q[0] == 1 and Q.degree() <= 8 and all(p.degree() <= 8 for p in P.values()))
    q = [Q[j] for j in range(9)]
    Pj = [acb_mat([[P[r,c][j] if (r,c) in P else 0
                    for c in range(4)] for r in range(4)]) for j in range(9)]
    # Isolate all four simple roots of the far-field dispersion equation.
    poly = arb_poly([-omega**2, 2*m*omega, 1-s, 0, 1])
    ks = poly.complex_roots(tol=arb(2)**(128-ctx.prec), maxprec=2*ctx.prec)
    require(len(ks) == 4)
    right, decay = [], []
    for j,k in enumerate(ks):
        if k.imag > 0:
            decay.append(j)
        elif not (k.imag < 0):
            require(k.real > 0 or k.real < 0)
            if k.real > 0:
                right.append(j)
    require(len(right) == len(decay) == 1 and sum(k.imag < 0 for k in ks) == 1)
    modes = acb_mat([[1 for k in ks], [i*k for k in ks],
                     [omega/k for k in ks], [(omega/k)*(omega/k-m) for k in ks]])
    mi = modes.inv()
    ex = [-i*k/delta for k in ks]
    # Scalar coefficient norms at v. Bound |1-n*rho| by 1+n*rho in H.
    # H^{-1}=1-(1-rho)^2 v + rho^2(1-rho)^2 v^2/B.
    h = 1/D(v)+rho*(1-rho)*v/D(v)**2
    g = 1+(1-rho)**2*v+rho**2*(1-rho)**2*v**2/B(v)
    # Bound all four row sums by a common majorant.
    cnorm = (h+g**3+s*g**2+m*g+omega*(h+m*g+1))/(delta*(1-v))
    qinv = 1/Q(v)
    require(qinv > 0)
    cols, errors = [], []
    for idx in right+decay:
        lam = ex[idx]
        gap = N+1-lam.abs_upper()-cnorm
        require(gap > 0)
        data = [acb_mat([[modes[r,idx]] for r in range(4)])]
        # Residual coefficients in (P-Q*(lam+v*d/dv))*y.
        def rhs(n):
            z = acb_mat(4,1)
            for l in range(max(1,n-N),min(8,n)+1):
                y = data[n-l]
                z = z + (Pj[l]*y-y*(q[l]*(lam+n-l)))
            return z

        for n in range(1,N+1):
            f = mi*rhs(n)
            for j in range(4):
                denom = n+lam-ex[j]
                require(denom.abs_lower() > 0)
                f[j,0] = f[j,0]/denom
            data.append(modes*f)
        residual = arb(0)
        for n in range(N+1,N+9):
            z = rhs(n)
            residual += v**n * sum(z[j,0].abs_upper() for j in range(4))
        err = (qinv*residual/gap).upper()
        require(err < arb("1e-23"))
        errors.append(err)
        total = data[N]
        for j in reversed(range(N)):
            total = total*v+data[j]
        pad = acb(arb(0,err),arb(0,err))
        cols.append([total[j,0]+pad for j in range(4)])
    return cols, errors


def determinant(s, omega, N):
    cols, errors = right_columns(arb(s),arb(omega),N)
    def reflected(col):
        return [(-1 if j == 1 else 1)*z.conjugate() for j,z in enumerate(col)]
    mat = acb_mat(list(zip(*[cols[0],cols[1],reflected(cols[0]),reflected(cols[1])])))
    det = mat.det()
    require(0 in det.real)
    sign = 1 if det.imag > 0 else -1 if det.imag < 0 else 0
    require(sign != 0 and abs(det.imag) > arb("1e-14"))
    return det.imag, sign, errors


def certify(job):
    ctx.prec = PREC
    s, index, center = job
    mid = Decimal(center)
    expected = -1 if index % 2 == 1 else 1
    details = []
    margins, tails = [], []
    for side in (-1, 1):
        endpoint = str(mid + side*RADIUS)
        value, sign, errors = determinant(s, endpoint, N)
        require(sign == (-side)*expected)
        margins.append(abs(value).lower())
        tails.extend(errors)
        details.append(("s=%s, interval %d, omega=%s, D=%s, tails=%s %s" %
                        (s, index, endpoint, value.str(12),
                         errors[0].str(5), errors[1].str(5))))
    return details, min(margins).str(10), max(tails).str(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3, help="worker processes")
    args = parser.parse_args()
    require(args.jobs >= 1)
    ctx.prec = PREC
    jobs = []
    for s, mids in MIDPOINTS.items():
        prev = Decimal(0)
        for index, center in enumerate(mids, 1):
            require(Decimal(center)-RADIUS > prev)
            prev = Decimal(center)+RADIUS
            jobs.append((s, index, center))
    start = perf_counter()
    print("Precision %d bits. N = %d. Radius %s." % (PREC, N, RADIUS), flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for details, margin, tail in pool.map(certify, jobs):
            for line in details:
                print(line, flush=True)
            print("Lower bound on |D|:", margin, "Upper bound on tails:", tail, flush=True)
    print("All |D| > 1e-14. All tail bounds < 1e-23.")
    print("All %d sign changes certified. Time %.2f seconds." %
          (len(jobs), perf_counter()-start))


if __name__ == "__main__":
    main()
