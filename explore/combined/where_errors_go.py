import sys, collections, numpy as np; R='/Users/ibrahimgozlukaya/Projects/cs415 projesi/'; sys.path[:0]=[R+'explore/learned',R+'explore/combined',R+'explore/evidence']
import law, gatekeeper as K
from human_gate import coco_object
from lcr import coco, chair, cache
coco.register(); m=chair.Chair.load(coco.ROOT/"chair_synonyms.txt"); tot=collections.Counter(); ex=collections.defaultdict(list)
for split in ('dev',):
    T,p,rows=law.doubts('beam',m,K.gate(),split); reach={(t['id'],coco_object(rows[t['id']]['draft'],dict(cls=t['cls']),m)):p[j] for j,t in enumerate(T)}; todo=law.C.worst(T,p)
    for i,r in rows.items():
        h=coco.row(i); truth=m.ground_truth(h['objects'],h['captions'])
        for o in set(m.mentions(r['draft'])):
            w=o not in truth; k='person' if o=='person' else 'orange' if o=='orange' else 'checked' if (i,o) in reach else 'off-list'; tot[k,'wrong' if w else 'right']+=1
            if w and k=='checked': tot['caught' if reach[i,o]<.5 else 'missed']+=1; reach[i,o]>=.5 and ex['missed'].append((round(float(reach[i,o]),2),o,r['draft']))
            if w and k=='person': ex['person'].append(r['draft'])
print(dict(tot)); print('missed P:',sorted(x[0] for x in ex['missed'])); [print('  ',x) for x in sorted(ex['missed'])[:30]]; print('person examples:'); [print('  ',x) for x in ex['person'][:12]]
