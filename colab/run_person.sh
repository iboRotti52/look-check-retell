#!/usr/bin/env bash
# The one-person question with its repair on half B (explore/learned/one_person.py), on a fresh machine: exam package + person_parts.tgz, rival parts in /content.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4; L=data/cache/learned; mkdir -p results/logs out $L/rival explore/combined/out; say() { echo "$(date +%T) [person] $*"; }; F=explore/dalga2/ana/fresh_person.py
say setup; for k in 1 2 3; do SETUP_ONLY=1 bash colab/run_retell_s4.sh > results/logs/setup.log 2>&1 && break; tail -n 5 results/logs/setup.log; [[ $k -lt 3 ]] || { say FAILED setup; exit 1; }; sleep 20; done
say weights; until cat /content/rival.part-* 2>/dev/null | sha256sum | grep -q ^535c98b9e3322491; do sleep 5; done; cat /content/rival.part-* > $L/rival/tagger.pt; tar xzf /content/person_parts.tgz
run() { local n=$1; shift; say $n; "$@" > results/logs/person_$n.log 2>&1 || { say "FAILED $n"; tail -n 14 results/logs/person_$n.log; tar -czf out/f.part results/logs/person_*.log && mv out/f.part out/person_failed.tgz; exit 1; }; }
run sam python -c "import _common; from huggingface_hub import snapshot_download as d; d('facebook/sam-vit-base', allow_patterns=['*.json', '*.safetensors'])"
run prep python $F prep; run ask python explore/learned/one_person.py --stems B B-git --boxes train; run eye python $F eye
tar -czf out/p.part explore/combined/out/person_*.json output/fresh_person/eye.npz results/logs/person_*.log && mv out/p.part out/person.tgz; say DONE
