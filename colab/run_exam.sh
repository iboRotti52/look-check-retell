#!/usr/bin/env bash
# The one final evaluation (explore/learned/exam.py). GPU; every part resumes, a finished score is never repeated.
#   bash colab/run_exam.sh coco      # 5,000 COCO test images: drafts, trained rows, system and controls, score
#   bash colab/run_exam.sh law       # the same images, after coco: drafts of GIT and two sampled ones, gain rule
#   bash colab/run_exam.sh flickr    # Flickr8k test: our drafts and GIT's
#   bash colab/run_exam.sh witness   # after coco and flickr: the plain chain with the ready-made witness on the same drafts; scored on the Mac (explore/learned/exam_witness.py)
#   bash colab/run_exam.sh rehearsal | law_rehearsal | flickr_rehearsal      # the same code on cocodev / Flickr8k validation, already read; no freeze needed
set -euo pipefail
cd "$(dirname "$0")/.."; W=${1:?target}; mkdir -p results/logs out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=2; P=data/cache/pipeline; O=explore/combined/out; L=data/cache/learned; mkdir -p $O
say() { echo "$(date +%T) [exam $W] $*"; }
run() { local l=results/logs/exam_$1.log; shift; "$@" > "$l" 2>&1 || { say "FAILED $l"; tail -n 15 "$l"; exit 1; }; }
for f in $L/tagger.pt $L/rival/tagger.pt $L/own/things.pt $L/own/people.pt data/cache/ckpt/retell_{b0plus_s4c,ours_cemplus}_lcr4_A.pt; do [[ -s $f ]] || { echo "$f is missing" >&2; exit 1; }; done
case $W in *rehearsal) ;; *) [[ -s results/retell_frozen.json ]] || { echo "freeze the method first" >&2; exit 1; }; python -c "import sys; sys.path[:0]=['explore/learned']; import exam; sys.path[:0]=['.']; exam.check_frozen()" ;; esac
J=${JOBS:-$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1) / 10000 ))}; [[ $J -ge 1 ]] || J=1      # about 8 GB per process; the rehearsal had two parts, the test has five: if memory runs out, JOBS=2 and the same command
export -f run say; export W
each() { local tag=$1; shift; printf '%s\n' $S | xargs -P $J -I{} bash -c "set -euo pipefail; run ${tag}_{} $*"; }      # {}: one split
eyes() { for s in $S; do [[ -s $L/tag_$s.npz ]] || run tag_$s python explore/learned/tagger.py apply --split $s; [[ -s $L/rival/tag_$s.npz ]] || run rival_$s python explore/roots/eylem_sayi/rivaleye.py apply --split $s; done; }
pack() { tar -czf out/exam_$W.part $(ls results/lcr_exam_*.json results/lcr_eye_law_test.json explore/learned/eye_law_dev.json $P/lcr_exam_*_captions.json $P/coco_eval_*.json $P/retell_eval_*.json $O/{sys,verb,own}_*.json $O/own_{things,people}/sys_*.json $L/tag_*.npz $L/rival/tag_*.npz $L/own/{things,people}/learned/tag_*.npz $L/own/people/raw/*.npz results/logs/exam_*.log results/logs/coco_*.log 2>/dev/null) $(for s in $S; do ls $P/A_$s*_lcr4.json; done); mv out/exam_$W.part out/exam_$W.tgz; }
case $W in
  coco|rehearsal|law|law_rehearsal) if [[ $W == *rehearsal ]]; then S="cocodev0 cocodev1"; SPLIT=dev; R=--rehearse; F=results/lcr_exam_rehearsal.json; else S="coco0 coco1 coco2 coco3 coco4"; SPLIT=test; R=; F=results/lcr_exam_coco.json; fi ;;
  flickr) S=test; F=results/lcr_exam_flickr_test.json ;;
  flickr_rehearsal) S=validation; F=results/lcr_exam_flickr_validation.json ;;
  witness|witness_rehearsal) R=; [[ $W == *rehearsal ]] && R=--rehearse ;;
  *) echo "unknown target $W" >&2; exit 1 ;;
esac
if [[ $W == witness* ]]; then
  X=explore/learned/witness_system.py; C=output/witness/chain; mkdir -p $C; G=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1) / 36000 )); [[ $G -ge 1 ]] || G=1      # the witness needs 17 GB and room for its batch; three at a time ran out of memory on 80 GB
  parts() { local n=$1 k=$2 p=() ok=1; say "$n, $k at a time"; for ((j = 0; j < k; j++)); do python $X $n --part $j/$k > results/logs/exam_${W}_$n$j.log 2>&1 & p+=($!); done; for q in "${p[@]}"; do wait $q || ok=0; done; [[ $ok == 1 ]] || { say "FAILED $n"; tail -qn 6 results/logs/exam_${W}_$n*.log | cut -c1-300; exit 1; }; }
  run items_$W python explore/learned/exam_witness.py items $R; parts doubt $G; parts write $(( G * 2 )); parts believe $G; parts direct $G
  tar -czf out/exam_$W.part $C/*.json results/logs/exam_${W}_*.log && mv out/exam_$W.part out/exam_$W.tgz; say DONE; exit 0
fi
case $W in
  coco|rehearsal)
    say prep; SPLIT=$SPLIT PREP_ONLY=1 JOBS=$J NAMES="" bash colab/run_coco.sh > results/logs/exam_prep_$W.log 2>&1 || { say FAILED prep; tail -n 15 results/logs/exam_prep_$W.log; exit 1; }
    say "trained rows"; run trained_$W python scripts/55_coco_chair.py trained --split $SPLIT --names b0plus_s4c_lcr4 ours_cemplus_lcr4
    say eyes; eyes; say system; each sys python explore/learned/eye_system.py --stems {}; each verb python explore/learned/verb_system.py --stems {}; each own python explore/learned/one_repair.py --stems {}
    pack; say score; [[ -s $F ]] || run score_$W python explore/learned/exam.py coco $R ;;
  law|law_rehearsal)
    for s in $S; do [[ -s $P/A_${s}_lcr4.json && -s $O/sys_$s.json ]] || { echo "run the coco part first" >&2; exit 1; }; done
    say "GIT drafts"; each git python explore/external/drafts.py --split {}; say "sampled drafts"; each sampled python scripts/59_breakeven.py records --split {}
    say system; each lawsys python explore/learned/eye_system.py --no-rand --stems {}-git {}-n1 {}-n2; each lawverb python explore/learned/verb_system.py --stems {}-git; each lawown python explore/learned/one_repair.py --stems {}-git
    pack; say rule; [[ $W == law && -s results/lcr_eye_law_test.json ]] || run rule python explore/learned/eye_law.py report --split $SPLIT ;;
  flickr|flickr_rehearsal)
    run sam python -c "import _common; from huggingface_hub import snapshot_download as d; d('facebook/sam-vit-base', allow_patterns=['*.json', '*.safetensors'])"
    say features; run features_$S python scripts/02_cache_features.py --splits $S; say records; [[ -s $P/A_${S}_lcr4.json ]] || run records_$S python scripts/53_retell_eval.py records --split $S
    say "trained rows"; for n in b0plus_s4c_lcr4 ours_cemplus_lcr4; do [[ -s $P/retell_eval_${S}_$n.json ]] || run trained_${S}_$n python scripts/53_retell_eval.py trained --split $S --name $n; done
    say eyes; eyes; say "GIT drafts"; run git_$S python explore/external/drafts.py --split $S
    say system; run sys_$S python explore/learned/eye_system.py --stems $S $S-git; run verb_$S python explore/learned/verb_system.py --stems $S $S-git; run own_$S python explore/learned/one_repair.py --stems $S $S-git; say "Flickr8k-only eye"; run own_data_$S python explore/learned/own_data.py --split $S
    pack; say score; [[ -s $F ]] || run score_$S python explore/learned/exam.py flickr --split $S; [[ -s results/lcr_exam_flickr_$S-git.json ]] || run score_$S-git python explore/learned/exam.py flickr --split $S-git ;;
esac
pack; say DONE
