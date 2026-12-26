import sys,json,collections,numpy as np; sys.path[:0]=['explore/flickr/check','explore/learned','.']
import count_things as K, fliceye as F, thing_reader as X, nouns as N
from lcr import cache
cons=json.load(open('data/cache/pipeline/A_B_look4_cons.json')); L=F.read('v2','B'); keep=set(X.held()); Q=json.load(open(X.OUT/'key.json')); A=json.load(open(X.OUT/'labels.json'))
COCO={"dog","cat","horse","cow","sheep","bird","bicycle","motorcycle","skateboard","car","truck","bus","train","surfboard","snowboard","ski","boat","ball","frisbee","bench","chair","couch","bed","table","umbrella","phone","bag"}
def share(i,thing,word,k):
    d=cons[i][k]; own=N.KNOWN[thing]['own']; v=[p for w,p in d.items() if w==word or w in own or w==thing]; return max(v) if v else None
rows=[]
for m,q in enumerate(Q):
    for n,c in enumerate(q['claims']):
        a=A[str(m+1)][chr(65+n)]
        if a in('yes','no') and c['thing'] not in F.PEOPLE: rows.append((c['thing'],c['answer']=='said',a=='no',L[q['id']][c['thing']],share(q['id'],c['thing'],c['word'],'sample'),share(q['id'],c['thing'],c['word'],'beam')))
allc=collections.Counter(a=='said' for i,n,a,*_ in K.claims_of('B') if i in keep and n not in F.PEOPLE); S=collections.Counter(r[1] for r in rows); wt={k:allc[k]/S[k] for k in S}
for name,f in (('outside COCO',lambda t:t not in COCO),('COCO',lambda t:t in COCO)):
    R=[r for r in rows if f(r[0]) and r[4] is not None]; y=np.array([r[2] for r in R]); v=np.array([wt[r[1]] for r in R]); print(name,len(R),'of',sum(f(r[0]) for r in rows),'absent',y.sum())
    def auc(s): d=s[y][:,None]-s[~y][None]; w=v[y][:,None]*v[~y][None]; return round(float((w*((d>0)+.5*(d==0))).sum()/w.sum()),3)
    e=-np.array([r[3] for r in R]); s=-np.array([r[4] for r in R]); b=-np.array([r[5] if r[5] is not None else 0 for r in R]); z=lambda x:(x-x.mean())/x.std(); print('  AUROC eye',auc(e),'own sampled share',auc(s),'beam share',auc(b),'eye+share',auc(z(e)+z(s)))
    for t in (.2,.4,.6): d=-s<=t; print(f'   said in at most {t} of the samples: read {d.sum()}, absent {(d&y).sum()}, weighted precision {(v*(d&y)).sum()/max((v*d).sum(),1e-9):.2f}, recall {(v*(d&y)).sum()/(v*y).sum():.2f}')
