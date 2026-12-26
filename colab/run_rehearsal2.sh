#!/usr/bin/env bash
# Second dress rehearsal, after the change to 50 draws: the Flickr8k branch (no score), then the whole coco path on dev.
cd "$(dirname "$0")/.."; bash colab/run_rehearsal_flickr.sh; bash colab/run_final2.sh rehearsal || echo "$(date +%T) REHEARSAL FAILED"; echo "$(date +%T) BOTH REHEARSALS ENDED"
