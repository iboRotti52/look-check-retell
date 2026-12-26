#!/usr/bin/env bash
# One Colab T4, in the job directory where colab/run_retell_s4.sh has already fetched the caches.
set -euo pipefail
cd "$(dirname "$0")/../.."
python explore/decoding/embr.py generate --limit 16 && python explore/decoding/embr.py regenerate --limit 16
python explore/decoding/embr.py select --limit 16 > /dev/null && echo SMOKE OK
time python explore/decoding/embr.py generate
time python explore/decoding/embr.py regenerate
time python explore/decoding/embr.py select
tar -czf embr_out.tgz explore/decoding/out
