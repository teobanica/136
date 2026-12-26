
"""Numerical tests for the conjecture in Section 11, following Claude.
The 500-bit solver takes midpoints. Sign and order-of-magnitude checks
here are empirical, unlike the proof of 15 zeros in certify.py.
Run python ladder.py --jobs 3. Optional --bits 600 for comparison.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import math
import mpmath as mp
from highprec import refl,ctx

def scales(s):
    with mp.workdps(35):
        h=mp.mpf(s)
        d=3*(1-h)/(3*h-2)
        u=mp.asinh(mp.sqrt(d))
        f=lambda t:(1+d/mp.cosh(t)**2)**mp.mpf('.75')-1
        g=lambda t:mp.re((1-d/mp.sinh(t)**2)**mp.mpf('.75'))-1
        A=2*mp.pi/mp.sqrt(1-h)
        B=4*(u+mp.quad(f,[0,1,3,mp.inf])-mp.quad(g,[u,u+1,u+3,mp.inf]))/mp.sqrt(1-h)
        return float(A),float(B)

def evaluate(args):
    s,B,x,bits=args
    ctx.prec=bits
    return refl(s,repr((x*math.pi/B)**2))

def refine(args):
    s,B,n,sg,bits=args
    a,b=n+0.25,n+1.25
    for _ in range(13):
        mid=(a+b)/2
        if evaluate((s,B,mid,bits))[0]==sg:
            a=mid
        else:
            b=mid
    return (a+b)/2-n

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--bits',type=int,default=500)
    p.add_argument('--samples',action='store_true',help='show signed amplitude samples')
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for s in ['0.75','0.80','0.90']:
            A,B=scales(s)
            print("s, A, B:",s,A,B,flush=True)
            data=list(pool.map(evaluate,[(s,B,n+.25,args.bits) for n in range(1,30)]))
            if args.samples:
                for n,(sign,logr) in enumerate(data,1):
                    print(n+.25,sign,logr,flush=True)
            changes=[n for n in range(1,29) if data[n][0]!=data[n-1][0]]
            print("Sign changes in 28 intervals:",len(changes),flush=True)
            if len(changes)!=28:
                print("Missing changes:", sorted(set(range(1,29))-set(changes)),flush=True)
            ns=[n for n in [10,20,28] if n in changes]
            phase=list(pool.map(refine,[(s,B,n,data[n-1][0],args.bits) for n in ns]))
            print('n and offset:',list(zip(ns,phase)),flush=True)
            samples=[((n+.25)*math.pi/B,data[n-1][1]*math.log(10.)) for n in range(15,30)]
            mean=sum(x for x,y in samples)/len(samples)
            slope=sum((x-mean)*y for x,y in samples)/sum((x-mean)**2 for x,y in samples)
            print('Fitted decay:',-slope,flush=True)

