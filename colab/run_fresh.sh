#!/usr/bin/env bash
# A fresh machine for the remaining runs. Uploaded to /content: exam.part-*, exam_witness.tgz (sealed), v3b.tgz, v2test.tgz, v2d.tgz, placed_dev.tgz.
# Order: development run of the word-by-word chain, its test, objects only (development, test), the test of version two. Everything resumes; no score is printed.
set -uo pipefail
J=/content/job; D=/content/dev/job; say() { echo "$(date +%T) [fresh] $*"; }
if [[ ! -s /content/setup_done ]]; then
  say setup; cat /content/exam.part-* | tar xz -C /content 2>/dev/null; cd $J && mkdir -p results/logs out data/coco/val2014
  for k in 1 2 3 4; do SETUP_ONLY=1 bash colab/run_retell_s4.sh > results/logs/setup.log 2>&1 && break; say "setup failed, try $k"; tail -n 3 results/logs/setup.log | cut -c1-200; [[ $k -lt 4 ]] || exit 1; sleep 30; done
  mkdir -p $D; (tar -c --exclude=./data --exclude=./out --exclude=./output --exclude=./results/logs .) | tar -x -C $D; ln -sfn $J/data $D/data
  for f in exam_witness v3b v3c v2test; do tar xzf /content/$f.tgz -C $([[ $f == exam_witness ]] && echo $J || echo /content) 2>/dev/null; done
  for f in v2d v3b v3c placed_dev; do tar xzf /content/$f.tgz -C /content/dev 2>/dev/null; done; mkdir -p $D/results/logs $D/out
  say images; python - <<'P' || exit 1
import concurrent.futures as c, json, sys, time, urllib.request
sys.path[:0] = ["."]
from lcr import coco
ids = sorted({i for f in ("/content/job", "/content/dev/job") for n, d in json.load(open(f + "/output/witness/chain/items.json")).items() for i in d if i.startswith("coco")})
def get(i):
    f = coco.row(i)["file"]; p = coco.IMAGES / f
    for k in range(5):
        if p.exists(): return
        try: t = p.with_suffix(".part"); t.write_bytes(urllib.request.urlopen("http://images.cocodataset.org/val2014/" + f, timeout=60).read()); t.rename(p)
        except Exception: time.sleep(2 + 3 * k)
    assert p.exists(), f
with c.ThreadPoolExecutor(32) as ex: list(ex.map(get, ids))
print(len(ids), "images")
P
  echo done > /content/setup_done
fi
cd $J && python explore/v3/freeze.py check && python explore/v3/freeze_objects.py check && python explore/v2/exam_v2.py check || exit 1
[[ -s $D/out/v3_chain.tgz ]] || { cd $D && bash colab/run_v3.sh || say "FAILED word by word, development"; }
[[ -s $J/out/v3_test.tgz ]] || { cd $J && bash colab/run_v3_test.sh || say "FAILED word by word, test"; }
[[ -s $D/out/v3_objects_dev.tgz || ! -s $D/out/v3_chain.tgz ]] || { cd $D && bash colab/run_v3_objects.sh v3_objects_dev || say "FAILED objects, development"; }
[[ -s $J/out/v3_objects_test.tgz || ! -s $J/out/v3_test.tgz ]] || { cd $J && bash colab/run_v3_objects.sh v3_objects_test || say "FAILED objects, test"; }
[[ -s $J/out/v2_test.tgz ]] || { cd $J && bash colab/run_v2_test.sh || say "FAILED version two, test"; }
say "ALL DONE"
