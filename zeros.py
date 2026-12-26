"""Locate possible transmission resonances. This is floating point evidence."""
import numpy as np
from scipy.optimize import brentq
from scatter import scatter


def dip(s, a, b, steps, cutoff):
    def matrix(w):
        return scatter(s, w, steps, cutoff)[1]
    ref=np.linalg.det(matrix((a+b)/2))
    def signed(w):
        S=matrix(w)
        d=np.linalg.det(S)/ref
        if d.real <= 0:
            raise ValueError("use a smaller bracket")
        return (S[0,0]/np.sqrt(ref)/np.sqrt(d)).real
    root=brentq(signed,a,b,xtol=1.e-14)
    S=matrix(root)
    return root, abs(S[0,0]), abs(S[1,1]), signed(a), signed(b)


if __name__ == '__main__':
    for s,left,right in ((.75,.044,.048),(.8,.08,.084)):
        for n,T in ((24,16),(48,18)):
            vals=dip(s,left,right,n,T)
            print(s,n,T,' '.join('%.12g'%x for x in vals))

