#!/usr/bin/env bash
# A fresh folder on a machine: release data, uploaded weight parts, fingerprint; then the targets of run_exam.sh.
#   bash colab/run_exam_setup.sh rehearsal law_rehearsal flickr_rehearsal      # or: coco law flickr
cd "$(dirname "$0")/.."; mkdir -p results/logs data/cache/ckpt data/cache/learned/{rival,own}; say() { echo "$(date +%T) [exam setup] $*"; }
say setup; for k in 1 2 3 4; do SETUP_ONLY=1 bash colab/run_retell_s4.sh > results/logs/setup.log 2>&1 && break; say "setup failed, try $k"; tail -n 5 results/logs/setup.log; [[ $k -lt 4 ]] || exit 1; sleep 30; done      # GitHub answers 504 now and then; the downloads resume
join() { local k=0; until cat /content/$1.part-* 2>/dev/null | sha256sum | grep -q ^$2; do (( k++ % 12 )) || say "waiting for $1: $(ls /content/$1.part-* 2>/dev/null | wc -l) parts, $(cat /content/$1.part-* 2>/dev/null | wc -c) bytes, not yet $2"; sleep 5; done; cat /content/$1.part-* > $3; }
say weights; join cemplus 3980d04dc86177fb data/cache/ckpt/retell_ours_cemplus_lcr4_A.pt; join b0plus 42d9406e026a51e5 data/cache/ckpt/retell_b0plus_s4c_lcr4_A.pt; join tagger bbf50a9b943b416b data/cache/learned/tagger.pt; join rival 535c98b9e3322491 data/cache/learned/rival/tagger.pt; join things 21a5ba98feed478a data/cache/learned/own/things.pt; join people 685f94946c6f7163 data/cache/learned/own/people.pt
python -c "import sys,hashlib,json; sys.path[:0]=['explore/learned']; import exam; d=exam.digest(); print('fingerprint',len(d),hashlib.sha256(json.dumps(sorted(d.items())).encode()).hexdigest()[:16])"
for t in "$@"; do bash colab/run_exam.sh $t || { say "FAILED $t"; mkdir -p out; tar -czf out/f.part results/logs && mv out/f.part out/exam_failed.tgz; exit 1; }; done; say ALL DONE
