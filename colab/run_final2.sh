#!/usr/bin/env bash
# The one final evaluation of the frozen system (explore/combined/final.py). Needs results/retell_frozen.json. L4; every part resumes.
#   bash colab/run_final2.sh coco | test | validation | git | law | rehearsal | law_rehearsal      (git: another captioner's drafts on Flickr8k test, after `test`;
#   rehearsal: the coco path on cocodev, which was already read; needs no freeze;
#   law: drafts of four error rates on the images of `coco`, after it; law_rehearsal: the same after `rehearsal`)
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p results/logs out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD/scripts
[[ ${1:-} == *rehearsal || -s results/retell_frozen.json ]] || { echo "freeze the method first" >&2; exit 1; }
[[ -s data/cache/learned/model.pt && -s data/cache/learned/tagger.pt && -s data/cache/learned/rival/tagger.pt ]] || { echo "upload the learned Checks first" >&2; exit 1; }
for c in ours_cemplus b0plus_s4c; do [[ -s data/cache/ckpt/retell_${c}_lcr4_A.pt ]] || { echo "upload the $c checkpoint first" >&2; exit 1; }; done
python -c "import sys; sys.path[:0] = ['explore/learned']; import verb_system, eye_law, tagger" > /dev/null 2>&1 || { echo "the new system does not import: a file is missing" >&2; exit 1; }
[[ ${1:-} == *rehearsal ]] || python -c "import sys; sys.path[:0]=['explore/combined']; import final; final.check_frozen(['test'])"
P=data/cache/pipeline; W=${1:?coco, test or validation}; say() { echo "$(date +%T) [final $W] $*"; }
run() { local l=results/logs/final2_$1.log; shift; "$@" > "$l" 2>&1 || { tail -n 15 "$l"; exit 1; }; }
if [[ $W == coco ]]; then S="coco0 coco1 coco2 coco3 coco4"; say prep; SPLIT=test PREP_ONLY=1 JOBS=1 NAMES="" bash colab/run_coco.sh
elif [[ $W == rehearsal ]]; then S="cocodev0 cocodev1"; say prep; SPLIT=dev PREP_ONLY=1 JOBS=1 NAMES="" bash colab/run_coco.sh
elif [[ $W == test || $W == validation ]]; then S=$W
  run test_sam python -c "import _common; from lcr import config; from huggingface_hub import snapshot_download as d; d('facebook/sam-vit-base', allow_patterns=['*.json', '*.safetensors'])"      # SamBoxes reads local files only
  say features; run test_features python scripts/02_cache_features.py --splits $S
  [[ -s $P/A_${S}_lcr4.json ]] || { say records; run test_records python scripts/53_retell_eval.py records --split $S; }
  run test_signals python scripts/21_caption_signals.py --stems A_${S}_lcr4
elif [[ $W == git ]]; then S=test-git; [[ -s $P/A_test_lcr4_cons.json && -s data/cache/learned/tag_test.npz ]] || { echo "run test first" >&2; exit 1; }; say drafts; run git_drafts python explore/external/drafts.py --split test
elif [[ $W == law* ]]; then
  if [[ $W == law ]]; then B="coco0 coco1 coco2 coco3 coco4"; V=test; else B="cocodev0 cocodev1"; V=rehearsal; fi
  for s in $B; do [[ -s $P/A_${s}_lcr4_cons.json && -s explore/combined/out/zoomed_$s.json && -s data/cache/learned/tag_$s.npz ]] || { echo "run the coco part first" >&2; exit 1; }; done
  J=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1) / 10000 )); [[ $J -ge 1 ]] || J=1      # about 8 GB per process
  say "drafts of git, n1, n2, $J at a time"
  one() { local k=$1 s=$2; if [[ $k == git ]]; then python explore/external/drafts.py --split $s; else python scripts/59_breakeven.py records --split $s; fi > results/logs/final2_law_${k}_$s.log 2>&1 || { echo "FAILED $k $s"; tail -n 12 results/logs/final2_law_${k}_$s.log; return 1; }; }
  export -f one; for s in $B; do printf '%s %s\n' git $s sampled $s; done | xargs -P $J -L 1 bash -c 'one $0 $1'
  say "learned Check"; run law_learned python explore/learned/apply.py --stems $(for s in $B; do echo $s-git $s-n1 $s-n2; done)
  say edits; run law_write python explore/combined/law.py write --split $V; run law_retell python explore/combined/retell.py --law $V
  say "seeing Check, $J at a time"; two() { python explore/learned/eye_system.py --no-rand --stems $1-git $1-n1 $1-n2 > results/logs/final2_law_eye_$1.log 2>&1 || { echo "FAILED eye $1"; tail -n 12 results/logs/final2_law_eye_$1.log; return 1; }; }; export -f two; echo $B | xargs -P $J -n 1 bash -c 'two $0'
  E=results/lcr_eye_law_test.json; [[ $W == law ]] || E=explore/learned/eye_law_dev.json; [[ $W == law && -s $E ]] || run law_eye python explore/learned/eye_law.py report --split $([[ $W == law ]] && echo test || echo dev)
  say score; [[ -s results/lcr_law_$V.json ]] || run law_report python explore/combined/law.py report --split $V
  tar -czf out/final_$W.part $E results/lcr_law_$V.json $(for s in $B; do ls explore/combined/out/sys_$s-{git,n1,n2}.json; done) results/logs/final2_law*.log explore/combined/out/law_$V.json explore/combined/out/retell_law_$V.json $(for s in $B; do ls $P/A_${s}-{git,n1,n2}_lcr4{,_capsig,_learned}.json; done); mv out/final_$W.part out/final_$W.tgz; say DONE; exit 0
else echo "unknown target $W" >&2; exit 1; fi
for s in $S; do
  [[ $s == test-git ]] || { say "samples $s"; python -c "import json,os,sys; f=sys.argv[1]; n=len(json.load(open(sys.argv[2]))); os.path.exists(f) and len(json.load(open(f)))<n and os.remove(f)" $P/A_${s}_lcr4_cons.json $P/A_${s}_lcr4.json   # a partial file would change the random stream
    run cons_$s python scripts/32_check_consistency.py --stem A_${s}_lcr4 --samples 50 --bs 8; }      # as the gates were fitted
  [[ -s $P/A_${s}_lcr4_vqaword.json ]] || { say "vqa $s"; run vqa_$s python explore/evidence/t4_vqa_witness.py --stem A_${s}_lcr4; }
done
say "learned Check"; run learned_$W python explore/learned/apply.py --stems $S
say "seeing Check"; for s in $S; do [[ $s == *-git || -s data/cache/learned/tag_$s.npz ]] || run tag_$s python explore/learned/tagger.py apply --split $s; done; run eye_$W python explore/learned/eye_system.py --stems $S
for s in $S; do [[ $s == *-git || -s data/cache/learned/rival/tag_$s.npz ]] || run rival_$s python explore/roots/eylem_sayi/rivaleye.py apply --split $s; done; run verb_$W python explore/learned/verb_system.py --stems $S
say edits; run zoomed_$W python explore/combined/zoomed.py --split $S; run named_$W python explore/combined/named_test.py write --split $S; run retell_$W python explore/combined/retell.py --split $S
# a finished score is never repeated, and the archive is made before the ladder too: a late failure loses nothing
pack() { tar -czf out/final_$W.part $(ls results/lcr_final_*.json results/lcr_ladder_test.json results/lcr_h1b_*.json $P/coco_eval_*_b0plus_s4c_lcr4.json explore/combined/ladder_dev.json explore/combined/out/ladder_*.json explore/combined/out/zoomed_*.json explore/combined/out/named_*.json explore/combined/out/retell_*.json explore/combined/out/{sys,verb}_*.json \
           results/logs/final2_*.log results/logs/coco_*.log $P/lcr_final_*_captions.json 2>/dev/null) $(for s in $S; do ls $P/A_${s}_lcr4*.json; ls data/cache/learned/tag_$s.npz 2>/dev/null; done)
  mv out/final_$W.part out/final_$W.tgz; }
h1b() { say "B0+, H1b"; run b0plus_$1 python scripts/55_coco_chair.py trained --split "$1" --names b0plus_s4c_lcr4; run h1b_$1 python explore/combined/h1b.py --split "$1"; }
score() { [[ -s $1 ]] && { say "$1 exists"; return; }; local tag=$2; shift 2; run "$tag" python explore/combined/final.py "$@"; }
say score
case $W in
  coco)       score results/lcr_final_coco.json score_coco coco; pack; [[ -s results/lcr_ladder_test.json ]] || run ladder_coco python explore/combined/ladder.py --split test; pack; [[ -s results/lcr_h1b_test.json ]] || h1b test ;;
  rehearsal)  score results/lcr_final_rehearsal.json score_rehearsal coco --rehearse; pack; run ladder_dev python explore/combined/ladder.py --split dev; pack; h1b dev ;;
  git)        score results/lcr_final_flickr_test-git.json score_git flickr --split test --drafts git ;;
  *)          score results/lcr_final_flickr_$W.json score_$W flickr --split "$W" ;;
esac
pack; say DONE
