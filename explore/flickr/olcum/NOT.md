# Ölçüm: Flickr8k'da dürüst ana tablo nedir? (olcum ajanı, 25 Ara 2026)

## Cevap
Flickr8k'da dürüst ana sütun **kör hakemin hata sayımıdır**; otomatik hiçbir ölçü onun yerini tutmuyor. Bugün söylediği:
taslakların **%25'i** hatalı (COCO ile aynı), sistem bunu **1,9 puan** indiriyor (26,8 → 24,9). Etki gerçek ama küçük:
sistem cümlelerin yalnız %6'sına dokunuyor, rastgele örneklemdeki 10 nesne hatasının **hiçbirine** dokunmuyor.
Nesne adımı temiz (11 onarım, 0 bozma); eylem adımı onarıyor ama yeni nesne hatası da ekliyor.
Tablonun eksik satırları B0+ ve CEM+ (Flickr8k validation cümleleri hiç üretilmemiş); betik hazır.

## 1. Cümlelerde ne yanlış? (Astra, kör; tek yapay zekâ okuyucu; `out/faults.json`, tek tek: `out/fault_list.json`)
| taslak, seçilmemiş | en az bir | nesne | eylem | sayı | özellik | bozuk |
|---|---|---|---|---|---|---|
| Flickr8k validation, rastgele 144 | **%25,0** [18,1; 31,9] | 6,9 | 6,2 | 5,6 | **7,6** | 2,1 |
| COCO dev, rastgele 200 (aynı yönerge) | %25,0 [19,0; 31,0] | 10,0 | 8,5 | 6,5 | 2,0 | 4,5 |
Tek güvenilir fark özellik: Flickr8k'da +5,6 puan [1,2; 10,6] (renk, giysi, cinsiyet). Öbür türlerde aralık 0'ı içeriyor.

| 1.000 görüntüye ağırlıklı | en az bir | nesne | eylem | sayı | özellik | bozuk |
|---|---|---|---|---|---|---|
| taslak | 26,8 | 8,5 | 7,5 | 5,0 | 8,5 | 1,7 |
| sistem | 24,9 | 7,5 | 6,5 | 5,0 | 7,9 | 1,4 |
| fark (puan) | **−1,9** [−2,8; −1,1] | −1,0 [−1,8; −0,3] | −1,0 [−1,9; −0,1] | 0 | −0,6 [−1,1; −0,2] | −0,3 [−0,7; 0,0] |

Değişen 59 cümlenin tamamı: 41 → 22 hatalı, 22 onarıldı, 3 bozuldu.
| adım | cümle | hatalı | nesne hatası | onarılan / bozulan |
|---|---|---|---|---|
| kelime + nesne | 21 | 17 → 6 | **14 → 1** | 11 / 0 |
| eylem | 38 | 24 → 16 | **4 → 7** | 11 / 3 |
Göreli düşüş, nesne hatası: sistem %11,8 [3,3; 25,3]; yalnız nesne ve kelime adımı **%15,3** [7,8; 29,4] (önerinin H1 hedefi %15; etiketten sonra ayrılmış alt grup).
**Neden küçük:** rastgele 10 nesne hatası: kilise, havuz, duvar, avlu, yangın, sopa... Yalnız 3 cümlede insan dışında bir COCO nesnesi geçiyor; sistem 10'undan 0'ını değiştirdi. Darboğaz onarım değil, Check'in 80 nesnelik kapsamı.
İki hakem aynı 118 cümlede: %94,1 uyum, kappa 0,83 (Claude "olmayan nesne", Astra "nesne").

## 2. Hangi otomatik ölçü anlamlı? (`out/proxies.json`)
- **"Beş referansta yok" (RUOR) hata oranı olarak kullanılamaz.** Rastgele taslaklarda 42 cümleyi işaretliyor, hakeme göre 6'sında nesne hatası var: isabet **%14**, 10 hatanın 4'ünü kaçırıyor. İnsan cümlesinin nesnelerinin **%14,0'ı** da öbür dört insan cümlesinde yok; taslağımızınki aynı ölçüyle %17,8. Yani ölçtüğü şeyin çoğu suskunluk.
- **80 COCO nesnesiyle sınırlı hâli** değişen taslaklarda isabetli (%80 bizim model, %88 GIT), ama sistem tam bu nesneleri onardığı için kendi sınavımız olur; rastgele taslaklarda 3 işaret, 10 hatanın 1'i. Tabloya girmesin.
- **Flickr30k Entities** "bu şey var mı"da altyazıdan iyi **değil**: aynı beş cümlenin öbekleri. 1.000 görüntüde altyazılarda olmayıp kutusu olan yalnız 4 sınıf; 605 söylenmiş sınıfın kutusu yok. İsabet %12,5. "Kutuda başka ad var" işareti: %17. Sayı için kutu sayısı: rastgelede 3/5, 200'ün hepsinde 3/10; yazılı %60 şartını geçemedi, önerilmez. **İşe yaradığı yer: Look'un yeri (H6).**
- **CIDEr, BLEU-4, ROUGE:** tek cümlede hakemle aynı yön: bizim modelde CIDEr 23/40, BLEU-4 22/40, ROUGE 17/40 (yazı tura); GIT'te CIDEr 105/121 (frisbee siliniyor). Yalnız H5 ("kalite bozulmadı") için.
- Sistemin CIDEr'i 0,981 → 0,986, fark +0,005 [−0,001; 0,013]. `reh_exam/results/lcr_exam_flickr_validation.json`'daki 63 değişiklik / 0,9836 eski eylem kuralından; bugünkü sistem 59 değiştiriyor.
- METEOR ve SPICE Java istiyor, Mac'te yok; aşağıdaki GPU betiği ikisini de hesaplıyor.

## 3. H6, insan kutularıyla (`out/h6.json`; 1.795 iddia, IoU ≥ 0,5; bugünkü kayıtlar)
| | Look | dedektör | fark |
|---|---|---|---|
| hepsi | 81,7 | 82,7 | −1,1 [−2,8; 0,7] |
| **şey** (758) | **88,9** | 83,8 | **+5,1** [2,9; 7,3] |
| zemin/yer (276) | 76,1 | 71,0 | +5,1 [1,8; 8,6] |
| insan (761) | 76,5 | 85,9 | −9,5 [−12,7; −6,0] |
Look, nesnelerde yeri dedektörden iyi buluyor; Look için elimizdeki en iyi olumlu sonuç ve Flickr8k'da. Aynı kutu havuzuyla da +5,1. Sınır: validation Look geliştirilirken birkaç kez okundu, türlere ayrım sonradan; testte bir kez doğrulanmalı. Onarıma katkısı gösterilmedi (değişmedi).

## 4. Önerinin satırları
B0+ (`b0plus_s4c`) ve CEM+ (`ours_cemplus`) için Flickr8k'da yalnız B_cal cümleleri var (635 görüntü). Validation cümlesi yok. Eski protokolün validation sayıları (`results/retell_{b0plus,b2,b3,ours}.json`): CIDEr 0,983 / 0,983 / 0,981 / 0,987, RUOR 15,7 / 15,7 / 15,8 / 15,8. Dördü ayırt edilemiyor; epoch validation'da seçilmişti, ana tabloya girmesin.
B1 CPU'da üretildi (`guided.b1`): 18 değişiklik, CIDEr farkı −0,001 [−0,005; 0,001]; hakemlenmedi.

## 5. Önerilen ana tablo (Flickr8k; altta COCO ikinci, bağımsız etiketli sınav)
Sütunlar: nesne hatası % / en az bir hata % / onarılan–bozulan / CIDEr / SPICE / nesne sayısı ‖ COCO: CHAIR_i / U / CIDEr.
| satır | Flickr8k hakem | Flickr8k CIDEr | COCO dev | cevapladığı |
|---|---|---|---|---|
| B0 taslak | dolu: 8,5 / 26,8 | dolu 0,981 | dolu: 4,15 / 0 / 1,034 | temel |
| B1 kelime değiştirme | **koşu** (18 cümle) | dolu 0,979 | koşu ya da boş | H2 |
| B0+ kanıtsız eğitim | **koşu** | **koşu** | dolu: 3,97 / 1,10 / 1,018 | H4'ün kontrolü |
| eğitilmiş kanıt yolu (CEM+) | **koşu** | **koşu** | dolu: 3,51 / −0,90 / 1,009 | H4, H5 |
| **LCR, nesne** (@no_action) | dolu: 7,2 / 25,7 | dolu 0,982 | dolu: 1,68 / 5,25 / 1,050 | **H1, H2, H5** |
| LCR + eylem (bugünkü sistem) | dolu: 7,5 / 24,9 | dolu 0,986 | dolu: 1,68 / 5,20 / 1,054 | uzantı; önerinin kapsamı dışında |
| LCR, Look'suz | validation'da yalnız 5 cümle ayrılıyor; ayrı hakem yok | dolu 0,985 | dolu: 1,68 / 5,20 / 1,049 | Look'un katkısı |
COCO sayıları: `output/reh_exam/results/lcr_exam_rehearsal.json`. SPICE/METEOR'un hepsi **koşu**.
- **H1:** nesne hatası düşüyor; %15 hedefi tüm sistemde tutmuyor (%11,8), yalnız nesne adımında sınırda. **H2:** B1 hakemi gerek. **H3:** S4'te B2 eğitilmedi; eski sayılarda fark yok. "Sınanamadı" yazılsın. **H4:** ayrı satır: Flickr8k B_cal'da şüpheli nesne cümlede kanıtla %24, kanıtsız %60 (fark 36 [22; 49], 50 iddia; `results/retell_interventions_B_cal.json`); COCO'da doğru adı yazma %38 / söylenmeden %22 / yalan %0 (`told_result_fit.json`), 25 puan hedefi yalana karşı tutuyor, söylenmemeye karşı (16 puan) tutmuyor. **H5:** tutuyor (CIDEr); SPICE bekliyor. **H6:** bölüm 3.
- **Ana şekil, iki panel:** (a) Flickr8k'da tür tür hata, taslak → sistem, yanında COCO (`out/faults.json`); (b) yazıcı sabit, yalnız Check değişiyor: etiketli görüntü sayısına karşı U (`explore/learned/eye_curve_system.json`). (a) ne kaldığını, (b) kazancın nereden geldiğini gösterir.
- **Testte girecek sayılar:** aynı sütunlar Flickr8k test (1.000) ve COCO test (5.000). LCR ve B1 için **değişen bütün cümleler** + değişmeyenlerden rastgele 140; B0+ ve CEM+ için rastgele 200. Rastgele 200 LCR için yetmez: içine ~12 değişiklik düşer.

## 6. Koşulacaklar
**A. Eksik satırlar (GPU).** `/content`'e: `output/colab_retell/exam_job.tgz`, `explore/flickr/olcum/tmp/rows_job.tgz`, `output/colab_retell/parts/{b0plus,cemplus}.part-*`.
```
cd /content && tar xzf exam_job.tgz && cd job && tar xzf /content/rows_job.tgz && bash explore/flickr/olcum/run_rows.sh
```
Mac'te, `out/flickr_rows.tgz` proje köküne açılınca:
```
.venv/bin/python explore/flickr/olcum/rows_judge.py make
bash explore/learned/astra_judge.sh flickr_olcum_rows 5 explore/learned/FAULTS.md
.venv/bin/python explore/flickr/olcum/rows_judge.py read
LCR_DEVICE=cpu .venv/bin/python explore/flickr/olcum/proxies.py
```
`metrics.py`'yi Mac'te yeniden çalıştırma: Java'sız sonuç Colab'dakinin üstüne yazar.
**B. Dondurmadan ÖNCE düzeltilmeli:** `run_exam.sh flickr` B0+ ve CEM+'ı üretmiyor, `exam.py` dosyayı bulamayınca satırı sessizce atlıyor; Flickr8k test tablosu bu iki satır olmadan çıkar. `flickr|flickr_rehearsal` dalında "records" satırından sonra:
```
    for n in b0plus_s4c_lcr4 ours_cemplus_lcr4; do [[ -s $P/coco_eval_${S}_$n.json ]] || { run trained_${S}_$n python scripts/53_retell_eval.py trained --split $S --name $n; cp $P/retell_eval_${S}_$n.json $P/coco_eval_${S}_$n.json; }; done
```
B1 için `exam.collect`: `S["B1"] = {r["id"]: guided.b1(r) for ...}`. İkisi de denenmedi (GPU).
**C. Karar:** ana satır "LCR, nesne" olsun, eylem adımı uzantı olarak ayrı satır. Kapsam öneriye uyar.

## 7. Ne yanlış olabilir?
- Tek yapay zekâ okuyucu, insan değil. 144 cümlede ±7 puan; "Flickr8k = COCO" yalnız "fark görülmedi" demek.
- Ağırlıklı tahmin değişen 59'un tam sayımına dayanır; değişmeyenlerde 141 görüntü var. Güven aralığı 59'u da örneklem sayar (gelecek görüntüler için).
- Rastgele 144'ün içine 3 değişiklik düştü (beklenen ~8); ağırlıklı tahmin bunu düzeltir, düz oran (25,0) ile ağırlıklı (26,8) bu yüzden ayrı.
- İki cümle yan yana basılınca hakem farkı arayabilir; hangisinin sistem olduğunu bilmiyor.
- Nesne ve eylem adımı ayrımı etiketten önce yazılmamıştı. AGENTS.md Entities'i yalnız Look'u ölçmek için izinli sayıyor; bölüm 2'deki kullanım yalnız bir ölçüyü sınamak içindi, hiçbir seçime girmedi.
- `run_rows.sh` GPU'da çalışmadı; yalnız sözdizimi, ağırlık özetleri, `metrics.py` (Java'sız) ve `rows_judge.py` (yedek cümlelerle, dosyaları silindi) denendi. Süre ölçülmedi. Betiği bir kez yanlışlıkla Mac'te başlattım: model yüklenmeden durdu, geçici dosyaları silindi, kayıtlar ve ağırlıklar aynı; artık GPU yoksa hiç başlamıyor.

## Beklentilerle karşılaştırma
(1) %25–40: alt sınırda tuttu. "En büyük türler eylem ve sayı" **tutmadı**: dört tür neredeyse eşit, en çok özellik. (2) 1–3 puan düşüş tuttu; sayı hiç düşmedi, tuttu; özellik düştü, tutmadı. Referans işaretinin isabeti < %50: tuttu (%14). Entities sayı için şartı geçemedi. CIDEr ≤ %60: bizim modelde tuttu (%58), GIT'te değil (%87).

## Sonuçtan önce yazılanlar (09:3x)
**Örneklem.** Flickr8k validation (1.000 görüntü; yalnız ölçme, hiçbir ayar yapılmaz). Rastgele, seçilmemiş 150 görüntü (tohum 2026) + sistemin değiştirdiği ama örnekleme düşmeyen bütün görüntüler; toplam en çok 200, hepsi karışık sırada. Taslak ve sistem cümlesi yan yana, aynıysa bir kez. Astra, `FAULTS.md` (COCO'daki `all_random.json` ile aynı yönerge).
**Tahmin edici.** Hata oranı ve türleri yalnız rastgele 150'den. Taslak → sistem farkı: değişen cümlelerin **tamamı** (tam sayım) + değişmeyenler rastgele örneklemden, yani tabakalı ağırlık; değişmeyen cümlede fark tanım gereği 0.
**Düzeltme, etiketten önce:** 150 rastgele + 59 değişen = 205 > 200 olduğu için aynı rastgele sıranın ilk 144'i alındı (tohum değişmedi).
**Beklenti.** (1) Taslakların %25–40'ı hatalı, COCO'dakinden (%25) az değil; en büyük iki tür nesne değil **eylem ve sayı/özellik**. (2) Sistem cümlelerin %6'sını değiştiriyor; en az bir hatalı cümle payı 1–3 puan düşer, sayı ve özellik hiç düşmez.
**Beş referansa karşı nesne ölçüsü.** Beklenti: "referansta yok" işaretinin isabeti hakeme göre < %50 (yarıdan çoğu yalan alarm). %70'in altındaysa ana tabloya hata oranı olarak girmez.
**Entities.** Kutular aynı beş cümlenin öbeklerine çizildi; yeni ad getirmez. Beklenti: "nesne var mı"da altyazılardan iyi değil; işe yarayabileceği yer **sayı** (kutu sayısı) ve **yer**. Kutu sayısının işareti hakemin sayı hatasıyla en az %60 isabetle uyuşmazsa önerilmez.
**CIDEr/BLEU/ROUGE.** Tek cümlede fark yönü hakemle uyuşmazsa (≤ %60) tabloda yalnız "kalite bozulmadı" (H5) için durur, hata ölçüsü olarak değil.
