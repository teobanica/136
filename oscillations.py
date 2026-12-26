
"""Rescaled reflection curves in Section 11. Floating point illustration only."""
import numpy as np
from scatter import scatter


def curve(s,t,steps=32,cutoff=18):
    S = np.array([scatter(s,y*y,steps,cutoff)[1] for y in t])
    half = np.unwrap(np.angle(np.linalg.det(S)))/2
    signed = np.real(S[:,0,0]*np.exp(-1j*half))
    signed *= np.sign(signed[0])
    return np.exp(2*np.pi*t/np.sqrt(1-s))*signed


if __name__=="__main__":
    for s in [.75,.8,.9]:
        t=np.arange(4,485)/400
        v=curve(s,t)
        print(s,' '.join('(%0.4f,%0.6f)'%(x,y) for x,y in zip(t,v)))

