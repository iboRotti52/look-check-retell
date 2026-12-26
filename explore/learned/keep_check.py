import sys,numpy as np
sys.path[:0]=['explore/learned','explore/combined','explore/evidence','.','scripts']
import eye_law as L, seeing_edits as E, rank_edits as Q
from lcr import cache,chair,coco
C=L.C; coco.register(); m=chair.Chair.load(coco.ROOT/'chair_synonyms.txt'); ev=L.ev(); B=E.belief(); memo={}; said=lambda t: memo.setdefault(t,frozenset(set(m.mentions(t))-{'orange'}))
D=Q.edited('fit'); lp=cache.load_json(L.OUT/'edit_lp_fit.json'); pools=cache.load_json(L.OUT/'seeing_edits_fit.json')['pool']; seen=E.S.seen('fit'); diff={}
def pick(draft,word,edits,pool,b,mode):
    home=C.words(draft); ok=[t for t in pool if t and t!=home and word not in said(t) and not C.broken(t,home) and all(b(o)>=.5 for o in said(t))]
    if not ok: return E.repair(draft,dict(obj=word,cls=None),edits,pool,b,said,True)
    good={o for o in said(home) if b(o)>=.5 and o!=word}; f={'likely':lambda t:(0,pool[t]),'keep':lambda t:(len(said(t)&good),pool[t]),'keep+more':lambda t:(len(said(t)&good),len(said(t)),pool[t])}[mode]; return max(ok,key=f)
for src in ('beam','n1','n2'):
    drafts,*_=L.load('fit',src,m); arm={a:{} for a in ('loop','likely','keep','keep+more')}
    for k,v in D.items():
        s,i=k.split('|')
        if s!=src: continue
        b=lambda o,i=i:B(seen[i,o]); arm['loop'][i]=v['text']['loop']
        for a in ('likely','keep','keep+more'): arm[a][i]=pick(drafts[i],v['word'],v['edits'],pools[i]|lp[i],b,a)
    man={i:coco.row(i) for i in drafts}; U={}
    for a,c in arm.items():
        x=ev(drafts|c,drafts,man,m); s=x.sum(0); U[a]=C.utility(x); print(src,a,dict(U=round(float(U[a].mean()),2),removed=[int(s[7]),int(s[8])],added=[int(s[9]),int(s[10])],CIDEr=round(float(x[:,0].mean()),4),kept_words=round(float(np.mean([len(set(c[i].split())&set(drafts[i].split()))/len(set(drafts[i].split())) for i in c])),2)))
    for n,i in enumerate(drafts): diff.setdefault(i,[]).append([U['keep'][n]-U['loop'][n],U['keep'][n]-U['likely'][n]])
v=np.array([np.mean(x,0) for x in diff.values()]); b=np.random.default_rng(415).integers(0,len(v),(3000,len(v))); print('keep - loop, keep - likely',v.mean(0).round(3),np.quantile(v[b].mean(1),[.025,.975],axis=0).round(3).tolist())
