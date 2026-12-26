#!/usr/bin/env bash
# rehearsal of the final path with the learned Check, then the captioners the rule never met; archives are copied to the folder that the cell downloads
cd "$(dirname "$0")/.."; (while sleep 20; do for f in out/*.tgz; do [ -s "$f" ] && ! cmp -s "$f" /content/job/out/$(basename $f) && cp "$f" /content/job/out/x.part && mv /content/job/out/x.part /content/job/out/$(basename $f); done; done) & c=$!
bash colab/run_full_rehearsal.sh; bash colab/run_newcap.sh; sleep 45; kill $c
