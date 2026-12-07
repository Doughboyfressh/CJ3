"""Numpy-only unit test of eat.py's search: donor = ground truth (a+b)%113."""
import time, numpy as np, sys
sys.path.insert(0, ".")
from eat import search, fmt, n_nodes

p = 113
a = np.repeat(np.arange(p), p)
b = np.tile(np.arange(p), p)
Y = (a + b) % p
rng = np.random.default_rng(1234)
perm = rng.permutation(len(a))
tr, ho = perm[:2000], perm[2000:]
t0 = time.time()
winner, tried, best, best_e = search(a[tr], b[tr], Y[tr], p, max_size=7, probe_n=200)
print("winner:", fmt(winner) if winner else None, "nodes:", n_nodes(winner) if winner else None)
print("tried:", tried, "best train match:", best, "time: %.1fs" % (time.time() - t0))
# held-out check
import eat
out = eat.ev(winner, a[ho], b[ho])
print("held-out match: %.4f (%d/%d)" % ((out == Y[ho]).mean(), (out == Y[ho]).sum(), len(ho)))
