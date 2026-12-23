#!/usr/bin/env bash
# pilot_b etiketleme sayfasi (annotate.html + key.json) bu komutlarla uretildi (22 Kasim 2026, Colab T4).
#
# Not: once script 48 (A_B_lcr4.json'i yeniden yazma) denendi, iki kez reddetti:
#   1) s_claim degerlerinde GPU/CPU yuvarlama farki (~1e-6) -> kopyada gecici bir tolerans yamasi denendi;
#   2) gercek bir karar farki: train_0861 "sign" uncertain -> contradicted.
# Bu yuzden 48/39 atlandi ve 07 --allow-unrewritten-s4 ile calistirildi.
# S4 kararlari data-v1'deki resmi dosyadakiyle ayni; yalnizca P6 Look kutulari eski.
# Kalici cozum: yeniden yazilmis A_B_lcr4.json ile bir data-v2 release.
#
# annotate.html Flickr8k goruntuleri icerdigi icin repoya eklenmez (.gitignore).
# key.json etiketleme bitene kadar paylasilmaz (kor etiketleme).
set -euo pipefail

git clone https://github.com/iboRotti52/look-check-retell
cd look-check-retell
# Historical reproduction only. Do not replace the original shared page/key.
git checkout 703e12b84bf5c3ab18a25545bbd8e4cd23c385cf
pip install -q -r requirements.txt

bash scripts/fetch_data.sh          # ~9 GB onbellek (data-v1)
python scripts/00_download.py       # Flickr8k goruntuleri + NLTK

python scripts/07_make_annotation.py --pilot lcr --name pilot_b \
    --n-random 100 --n-s2-keep 0 --n-elsewhere 0 --n-keep 0 --allow-unrewritten-s4
