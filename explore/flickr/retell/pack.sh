#!/usr/bin/env bash
# Mac: explore/flickr/retell/tmp/retell_two_job.tgz = this folder's scripts + the present system's stored files that rt.py reads.
set -euo pipefail
cd "$(dirname "$0")/../../.."; T=$(mktemp -d); O=explore/combined/out; L=data/cache/learned; F=explore/flickr/retell; mkdir -p $T/{$O,$L,$F}
cp $O/sys_cocodev{0,1}{,-git}.json output/reh_exam/$O/sys_validation{,-git}.json $T/$O/; cp $L/tag_cocodev{0,1}.npz output/reh_exam/$L/tag_validation.npz $T/$L/; cp $F/{rt.py,run_rt.sh,test_rt.py} $T/$F/
mkdir -p $T/data/coco $T/explore/{learned,combined,cem,zoom,evidence}; cp data/coco/kinds.json $T/data/coco/
for f in learned/{eye_system,retell_eye,seeing_edits,spelling,universal,claim_features,region_probe,draws,tagger,lexicon,seeing_belief}.* combined/{zoomed,offlist_extract,named,retell,compare}.py cem/per_claim.py zoom/zoom.py evidence/human_gate.py; do [[ $f == *.npz ]] || cp explore/$f $T/explore/$(dirname $f)/; done
.venv/bin/python - $T/$F <<'P'
import json, sys
for s in ("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git", "validation", "validation-git"):
    r = "output/reh_exam/" if s.startswith("validation") else ""; D = json.load(open(f"{r}explore/combined/out/sys_{s}.json"))["doubted"]; json.dump([x for x in json.load(open(f"{r}data/cache/pipeline/A_{s}_lcr4.json")) if x["id"] in D], open(f"{sys.argv[1]}/rows_{s}.json", "w"))
P
COPYFILE_DISABLE=1 tar --no-xattrs -czf $F/tmp/retell_two_job.tgz -C $T .; rm -rf $T; ls -la $F/tmp/retell_two_job.tgz; tar tzf $F/tmp/retell_two_job.tgz | grep -v '/$'
