"""Consensus among a captioner's own captions (minimum Bayes risk with an n-gram cosine, 1-4 grams), the label-free rival of the eye."""
import numpy as np
from collections import Counter
def grams(t):
    w = t.split(); return [Counter(tuple(w[k:k + n]) for k in range(len(w) - n + 1)) for n in (1, 2, 3, 4)]
def consensus(T, S):
    G = [grams(s) for s in S]; df = [Counter(g for c in G for g in c[n]) for n in range(4)]; N = len(S) + 1; out = []
    vec = lambda c, n: {g: k * np.log(2 * N / (1 + df[n][g])) for g, k in c.items()}; V = [[vec(c[n], n) for n in range(4)] for c in G]; norm = lambda v: np.sqrt(sum(x * x for x in v.values())) + 1e-9; Z = [[norm(v) for v in c] for c in V]
    for t in T:
        c = grams(t); q = [vec(c[n], n) for n in range(4)]; z = [norm(v) for v in q]; out.append(np.mean([np.mean([sum(x * V[j][n].get(g, 0) for g, x in q[n].items()) / z[n] / Z[j][n] for n in range(4)]) for j in range(len(S)) if S[j] != t]))
    return np.array(out)
