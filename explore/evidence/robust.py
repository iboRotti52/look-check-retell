"""Controls for the name-memory gate on S4 replaces: neighbour count, temperature, image content vs name frequency. Exploratory."""
from memory import *
from lcr.vocab import CLASS_INDEX
rows = load("A_B_lcr4.json"); rep = F["action"] == 2; idx = np.where(rep)[0]
sub = np.array([CLASS_INDEX[next(x for x in rows[ri[i]]["claims"] if x["cls"] == CLASSES[k[i]])["rec_att"]["substitute"]] for i in idx])
new, old = np.array([CNT[ri[i]][s] > 0 for i, s in zip(idx, sub)]), F["cnt"][idx] > 0
B = np.where(bank)[0]; prior = np.bincount(k[B], minlength=len(CLASSES))
def report(n, act):
    either = new ^ old                      # people named exactly one of the two: salience of the object is held fixed
    f = lambda w: [(w * (act & either & new)).sum() / max((w * (act & either)).sum(), 1e-9), (w * (~act & either & new)).sum() / max((w * (~act & either)).sum(), 1e-9), 0]
    def h(w): a = f(w); return [a[0], a[1], a[0] - a[1]]
    print(f"{n:38s} acts {act.sum():2d}/{len(idx)}; people named exactly one: acted {int((act&either).sum())}, held {int((~act&either).sum())}; new name is people's name: acted, held, diff {fmt(boot(h, ri[idx], 1000))}")
def direct(E, K, T):
    """log-odds of S4's own substitute against the claim among the nearest regions"""
    o = []
    for i, s in zip(idx, sub):
        S = E[B] @ E[i]; S[ri[B] == ri[i]] = -9; t = np.argsort(-S)[:K]; w = np.exp((S[t] - S[t].max()) / T)
        o.append(np.log((w[k[B][t] == s].sum() + .5) / (w[k[B][t] == k[i]].sum() + .5)))
    return np.array(o)
report("no gate", np.ones(len(idx), bool)); report("control: substitute is the commoner name", prior[sub] > prior[k[idx]])
rng = np.random.default_rng(0); sh = E["look"][rng.permutation(len(k))]; report("control: a random region's neighbours", direct(np.where(rep[:, None], sh, E["look"]), 30, .05) > 0)
for K in (10, 30, 100):
    for T in (.02, .05, .2): report(f"Look box K={K} T={T}", direct(E["look"], K, T) > 0)
