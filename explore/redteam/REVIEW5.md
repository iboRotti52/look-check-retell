# REVIEW5 — LCR-eye'nin bağımsız, kuşkucu incelemesi (2026-12-24 gece)

Yöntem: CHAIR ve U'yu projenin puanlama kodunu içe aktarmadan yeniden yazdım; veri yalnız cocofit/cocodev. Test verisi okunmadı.
Betikler geçici klasörde: `/private/tmp/claude-501/s/657790406388/scratchpad/review5/` (my.py, a1–a9.py, b1.py).
[ölçüldü] = sayıyı kendim hesapladım; [koddan] = okuyarak; [kuşku] = kanıtlanmadı.

## Kısa hüküm
Kazanç gerçek: sayılar bire bir çıkıyor, sızıntı bulmadım, COCO dışı etiketler de aynı yönü gösteriyor.
Ama kazancın sahibi **Check (göz)**. Look'un ve yeniden yazmanın U'ya katkısı ölçülemiyor. Dondurmadan önce iki şey zorunlu: eksik kontrol satırı (havuz) ve yeni yolun provası.

## Dondurmadan önce değişmesi gerekenler
1. **`explore/learned/wide_decide.py` donmuş listede yok, ama `eye_system.py` onsuz açılmıyor.** [ölçüldü] Listede 92 dosya var, hepsi Mac'te mevcut; kullanılan modüllerden listede olmayan tek dosya bu
   (eye_system → seeing_edits → seeing → `from wide_decide import auc_gap, oof`). Dosyayı engelleyince `ModuleNotFoundError`. `check_frozen` eksikliği fark etmez; temiz makinede koşu, test hazırlığından sonra göz adımında düşer.
   `sys_job.tgz` ve `extra_job.tgz` paketlerinde eye_system var, wide_decide yok: makinede eskiden kaldığı için çalışmış olmalı [kuşku]. Çözüm: CODE listesine ekle ya da içe aktarmayı `seeing.main` içine taşı.
2. **Yeni sistemle uçtan uca prova yok.** [ölçüldü] `results/lcr_final_rehearsal.json` yok; Mac'te `out/retell_cocodev*.json` da yok, `check_told` duruyor. `final.eye_rows` tek başına çalışıyor (değişen: 86/86/86/15/59).
   `colab/run_full_rehearsal.sh` tagger.pt'yi beklemiyor; `run_final2.sh` 9. satırda "upload the learned Checks first" deyip çıkar [koddan].
3. **`law` adımı yeni makinede düşer.** [koddan] `pack()` `data/cache/learned/tag_*.npz` dosyalarını arşivlemiyor; `law` yalnız cons ve zoomed dosyalarına bakıyor, tagger'ı koşmuyor; eye_system `tag_coco?.npz` ister. `git` hedefi de `tag_test.npz` ister. Çözüm: tag dosyalarını arşive ve ön denetime ekle.
4. **"Yalnız havuz" kontrolü eklenmeli** (aşağıda, 3b). `eye_system.py` havuzu dosyaya yazmıyor; testten sonra bu satır GPU'suz üretilemez.

## 2. Yeniden hesap: tutuyor [ölçüldü]
| dev | taslak CHAIR_i | bugünkü U / CHAIR_i | LCR-eye U [%95] | çıkan y/d | giren y/d | CHAIR_i |
|---|---|---|---|---|---|---|
| beam | 4,15 | 1,40 / 3,18 | **3,70** [2,50; 4,95] | 70/25 | 0/29 | **1,70** |
| GIT | 3,45 | 1,65 / 2,30 | **3,75** [2,55; 5,00] | 64/22 | 0/33 | 1,37 |
| n1 | 6,71 | 2,85 / 5,08 | 7,55 | 137/41 | 4/59 | 2,13 |
| n2 | 10,37 | 5,35 / 7,24 | 13,65 | 217/43 | 3/102 | 2,59 |
Belgeyle fark yok. Hakemin gördüğü cümlelerde beam 3,65 (tek kelime farkı); raporda tek sayı kullanılmalı: 3,70.
U'nun bileşimi (beam): silmeden 2,25, eklenen doğru nesneden 1,45. Bugünkü sistemde 1,00 ve 0,40.

## 1. Sızıntı: bulunmadı
- [ölçüldü] Fit (3.000) ile dev (2.000) görüntüleri ayrık; hepsi val2014. Eğitim kaydında 78.783 görüntü. [koddan] Eğitim yalnız train2014 bildirimini ve klasörünü okuyor.
- [ölçüldü] Gözün mAP'i: tutulan train2014 0,9385 (rapordan), cocofit 0,937, dev 0,934. Değerlendirme görüntüleri eğitime sızsaydı val daha yüksek olurdu.
- [koddan] `eye_system.py` etiket okumuyor: yalnız taslak metni, göz logitleri, eşanlam listesi, görüntü. Etiketler `eye_law`, `eye_rows`, `final`'da, cümleler yazıldıktan sonra.
- [ölçüldü] İki inanç sabiti yalnız cocofit ışından (4.093 iddia, 154 yanlış). Kendi uydurmam 0,944 / 0,193, dosyada 0,914 / 0,220; dev'de 0–2 şüphe değişiyor, önemsiz.
  Ama `seeing_belief.json`'u **üreten betik yok** (yalnız okuyanlar var): "her sayı bir betikten" kuralına aykırı.
- [ölçüldü] Dev'de inanç toplamı / gerçek yanlış: 105/103, 99/99, 171/178, 241/250. Kalibrasyon iyi.
- [kuşku] Yakın kopyalar: COCO'nun train/val bölmesi aynı fotoğrafçının ardışık karelerini ayırmıyor; train2014 görüntüleri burada yok, ölçemedim. Tutulan train2014 aynı etkiyi taşır. SigLIP 2'nin web verisinde COCO görüntüsü bulunabilir (etiketsiz). Raporda birer cümle yeter.
- Test yolunda etiket okuyan bir şey görmedim.

## 3. Adil kıyas
**a) Kazanç nereden geliyor?** [ölçüldü; gözün düzeltmeleri kelime türüne göre ayrıldı]
| U farkı | aynı kelimelerde daha iyi göz | daha çok kelime (kişi + liste dışı) | ikinci denetim | toplam |
|---|---|---|---|---|
| beam | 0,70 | 1,10 | 0,50 | 2,30 |
| beam+GIT ort. | 0,92 [0,40; 1,50] | 0,90 [0,40; 1,42] | 0,38 [0,15; 0,65] | 2,20 [1,42; 3,05] |
| dört kaynak ort. | 1,00 [0,59; 1,45] | **2,81** [2,19; 3,49] | 0,54 [0,25; 0,85] | 4,35 [3,52; 5,20] |
Yani "1,40 → 3,70" kıyasının yarısı kapsam farkı. Yalnız listeli kelimelerde beam U 1,40 → 2,10 (ikinci denetimle 2,30), CHAIR_i 3,18 → 2,93. Bu satır raporda olmalı.
Savunma: eski kapı liste dışına genişletildiğinde dev'de kazanmamıştı (offlist_retell: −0,10 / −0,30); kapsamı kârlı yapan da göz.

**b) En utandırıcı bulgu: Look ve yeniden yazma olmadan da aynı sonuç.** [ölçüldü] Aynı şüphe, aynı göz; ama tek adım: altyazıcının 50 cümlesinden, bütün nesnelerine inanılan en olası olanı.
| | beam | GIT | n1 | n2 | ortalama (sistem − havuz) |
|---|---|---|---|---|---|
| LCR-eye | 3,70 | 3,75 | 7,55 | 13,65 | |
| yalnız havuz | 3,60 | 3,40 | 7,75 | **14,65** | **−0,19 [−0,54; 0,15]**; beam+GIT +0,23 [−0,03; 0,48] |
Beam'de 87 düzeltmenin yalnız 29'u yakından yeniden yazmadan geliyor, 9'u kesmeden, 49'u zaten havuzdan (49'u da benim yeniden hesabımla bire bir). `eye_rows.json` da aynı yönde: beam'de "başka yer" 3,75, Look 3,70.
Rapor "Look + Retell kazandırıyor" **diyemez**; "öğrenilmiş doğrulayıcı + tutarlı yeniden seçim kazandırıyor" diyebilir. Havuz cümlelerinin dil kalitesini ölçmedim.

**c) Döngüsellik.** Göz, ölçütün etiket uzayında (80 nesne, kutu ∪ cümle) eğitildi; okur bunu söyler. Karşı kanıt güçlü [ölçüldü, LVIS + Visual Genome, dev]:
| "nesne var" diyen bağımsız etiket | COCO'ya göre doğru söz | yanlış ve gözün çıkardığı | yanlış ama gözün tuttuğu |
|---|---|---|---|
| beam | %65 (1697/2605) | **%1 (1/70)** | %18 (6/33) |
| n2 | %64 | %5 (9/193) | %25 (14/57) |
Göz COCO'nun eksik etiketlerini ezberlemiyor: çıkardıkları gerçekten yok, tuttuklarının bir kısmı gerçekten var. LVIS aynı görüntülerde ama ayrı etiketleme.
Karşı uyarı: Flickr8k insan pilotunda (38 iddia) göz 8/12 yakaladı; eski kapıdan üstün değil. COCO dışı kazanç gösterilmedi.
**Önerilen cümle:** "The verifier is trained on human object labels of COCO train2014, i.e. on the same 80-class label space that CHAIR scores; the gains are therefore in-domain gains of a supervised verifier, not evidence of open-vocabulary grounding. About half of the gain over our earlier system comes from judging words that system could not judge."

## 4. Kazanç kuralı
- Çift sayım yok [koddan + ölçüldü]: görüntü başına tek düzeltme; a ve b görüntünün bütün net etkisi; beam'in kendi sabitleri cocofit'i geri veriyor. Sabitler yalnız cocofit'ten.
- **"4/4" neredeyse kendiliğinden** [ölçüldü, dev]:
| tahmin | kapsama | ort. hata |
|---|---|---|
| kural | 4/4 | 0,69 |
| etiketsiz | 4/4 | 0,83 |
| **cocofit U'sunu aynen kopyala** | **4/4** | **0,59** |
| düzeltme sayısı × 1,08 | 4/4 | 0,97 |
| kuralın %75'i | 3/4 (ölçüt yine "tuttu" der: 1,55 < 1,72) | 1,55 |
| sabit (beam) | 2/4 | 3,44 |
  Aynı altyazıcı, aynı örnekleme: fit ile dev neredeyse aynı dağılım. Rakip olarak seçilen "sabit" zayıf. Gerçek sınav newcap (hiç görülmemiş altyazıcılar).
- Etiketsiz aralık, tahminin aynı görüntülerden geldiğini saymıyor. Eşli bootstrap'ta beam farkı [−1,86; −0,03]: 0'ı **dışlıyor**, okuma 3/4 olur.
- Öneri: testte "kaynağın cocofit U'sunu kopyala" rakibini şimdiden yaz; "4/4" başlık yapılmasın.

## 5. Final koşusu: kalan notlar
- [koddan] Sessiz geri düşme: Look kutusu bulunamazsa (`box=None`) ve metinler boşsa göz satırları uyarısız sonraki basamağa geçer. Dev'de 1/87 beam, 0/77 GIT [ölçüldü]. `final.complete` yalnız eski satırları denetliyor; göz satırları için de sayı basılmalı.
- [koddan] `lcr_final_coco.json`'daki üst düzey `claims / doubted / doubted_wrong` alanları **LCR-stack** kapısına ait, birincil sisteme değil. Rapora yanlış geçmeye çok açık.
- [koddan] `h1b.py`'deki `reach_the_gate` da eski kapıyı sayar.
- [koddan] İkincil bir satırın eksik metni (`complete`, `check_told`) birincilin puanını da durdurur; gürültülü ve yeniden koşulabilir, veri yanmaz.
- [koddan] `save_json` atomik değil: yarım `eye_*.json` "bitti" sayılır, sonra JSON hatası verir (gürültülü). `google/siglip2-so400m-patch16-512` sürümü sabitlenmemiş, özetlere girmiyor.
- [koddan] Puanlama çökerse önce cümleler, sonra sonuç yazılıyor; yeniden koşu engellenmiyor. Sorun yok.
- [koddan] Dev'de ölçülen "eğitilmiş Retell döngüde" satırı (+0,35 / +0,55) `eye_rows`'ta yok; H2 için gerekiyorsa şimdi eklenmeli.

## 6. Kör hakem
- Harf dağılımı dengeli: döngü A/B/C/D 91/85/15/1; harfe göre ortalama puan 3,61/3,56/3,51/3,29 [ölçüldü]. Aynı cümle bir kez basılıyor. Örnekleme iki yönü de alıyor (yalnız eskinin düzelttiği 39 görüntü var; orada döngü 18/11/10).
- 126/21'in 97/5'i eski sistemin **hiç dokunmadığı** taslaklardan; eskinin de düzelttiği 70'te 29/16/25 [ölçüldü]. Rapor ikisini ayrı vermeli.
- Yalnız COCO'ya göre **doğru** nesnelerin çıktığı 36 cümlede hakem yine düzeltmeyi seçiyor: 24 iyi / 3 kötü / 9 eşit (fit 12/1/1) [ölçüldü]. Bir kısmı haklı (kaykay → snowboard), bir kısmı kısa ve genel cümleye eğilim olabilir [kuşku]. Mutlak puan farkı abartılı olabilir; "olmayan nesne" sayısı daha güvenli.
- 192 görüntü yaklaşık 3 dakikada etiketlenmiş (dosya saatleri 22:28 → 22:31); hızlı bakış [ölçüldü].
- 192 satır 162 ayrı görüntü; aralıklar bağımsız sayıyor, biraz dar. Örneklemi seçen betik (tohum 2024/2025) depoda yok. Oranlar yalnız değişen cümleler için.
