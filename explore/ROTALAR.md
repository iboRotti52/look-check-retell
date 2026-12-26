# Paralel rotalar ve yönetim kuralları (2026-12-23 akşam, Claude)

Amaç: 26 Aralık Cumartesi sabahına kadar farklı yolları aynı ölçütle yarıştırmak.

| Rota | Soru | Klasör | Çıktı |
|---|---|---|---|
| 0 (ana) | LCR-S: şüpheli ifadeyi çıkar | `lcr/subtract.py` | Colab'da sırada |
| 1 Düzenleyici | Taslağı ve talimatı metin olarak gören, öğrenilmiş düzenleyici kuralı geçer mi? | `explore/training/` | eğitim + dev çıktısı |
| 2 İnsan etiketli güven | Kapı, referans vekili yerine insan nesne etiketiyle kalibre edilirse ne kazanır? | `explore/evidence/` | yeni kapı |
| 3 Look'un rolü | Look'un bölgesi düzeltmede ölçülebilir bir işe yarıyor mu? | `explore/decoding/` | kanıt ya da dürüst "hayır" |
| 4 Hakem | Sistemler gerçekten daha doğru mu, cümleler bozuluyor mu? | `explore/ceilings/` | kör değerlendirme |

## Ortak kurallar
1. **Tek ölçüt:** COCO dev (Karpathy val'den 2.000 görüntü, `cocodev0/1`), insan nesne etiketi, protokoldeki U + CIDEr koşulu + `@rand` eşi.
   Çıktı biçimi: `data/cache/pipeline/coco_eval_<split>_<sistem>.json` = `{"system", "captions", "bundle_id"}`.
2. **Önce yaz, sonra bak:** her rota kendi klasöründe `PLAN.md`'ye yöntemi, ablation'ı ve "neyi görürsek vazgeçeriz"i sonuçtan önce yazar.
3. **Fit ve dev ayrı:** COCO'da uydurma yalnız Karpathy val'in kalan 3.000 görüntüsünde (`cocofit`); dev'de uydurma yok; test kapalı.
4. **GPU'yu yalnız yönetici (ana oturum) çalıştırır.** Rota hazır paket, komut ve süre tahmini verir. Rota başına en çok ~60 dk T4.
5. **Mac:** model yok; rota başına tek CPU süreci, ≤ 1 GB, ~1 dakikalık işler.
6. Ortak kod (`lcr/`, `scripts/`) rotalarca değiştirilmez; gereken yama raporda önerilir. Commit/push yok, uydurma sayı yok.

## Karar noktaları
- **24 Aralık akşam:** dev'de LCR-S'i geçemeyen rota durur; bulgusu rapora ablation ya da olumsuz sonuç olarak girer.
- **25 Aralık akşam:** kazanan(lar) birleştirilir, ikinci tohum.
- **26 Aralık sabah:** yöntem dondurulur (`results/retell_frozen.json`), test bir kez.

**Güncelleme (kullanıcı kararı):** ekipten yeni insan etiketi istenmeyecek; `judge.py human` kullanılmıyor. Kör değerlendirme yapay zekâ hakemle.
