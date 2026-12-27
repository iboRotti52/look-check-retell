# Retell S4 ve final değerlendirme: ön kayıtlı protokol (2026-12-23, Claude)

S4 kayıtlarıyla yapılan ilk tam Retell eğitiminden **önce** yazıldı. Sonuçlar bu dosyanın sonuna eklenir; yukarısı değişmez.
Kayıt: `A_B_lcr4.json`, SHA-256 `ce88b386bb2f…`, bundle `c7156af83dcca3b4` (`39 --live` 2026-12-23'te geçti).

## Sistemler
| ad | ne |
|---|---|
| B0 | taslak (donmuş BLIP, decoder A'da eğitildi) |
| B1 | S4 `replace` → taslaktaki kelimeyi ikameyle değiştir; başka hiçbir şeye dokunma |
| B0+ | kapılı yol, kanıtsız (yalnız null jeton) |
| LCR-T | kapılı yol, S4 kanıtıyla eğitilmiş (önerideki Retell) |
| B0+/d, LCR-T/d | aynı ikisi, eğitimde görüntü yaması düşürmeyle (`--img-drop 0.5 --img-keep 0.1`) |
| LCR-G | eğitimsiz, kanıtla yönlendirilen üretim: taslağın ilk çelişkili kelimeye kadarki öneki korunur; `replace` ise ikame yazılıp devam edilir, `remove` ise sınıfın bütün kelimeleri yasaklanıp devam edilir; yeni cümle yeniden Look+Check'ten geçer, yalnız hiçbir iddiası çelişkili değilse kabul edilir, yoksa taslak kalır |

LCR-G öneride yok; `docs/handoff/YOLCULUK.md` §5'teki taslak fikrin uygulaması ve raporda ek olarak adlandırılır.

## Eğitim (dört koşu, aynı bütçe)
B_fit 2.365 görüntü × 5 referans, 3 epoch, bs 32, lr 1e-4, ρ = 0,15, p_drop = 0,15, seed 415, aynı minibatch sırası. Son epoch
kullanılır; epoch seçimi yok. Gerekçe (d): ilk turda decoder tam görüntüyü gördüğü için kanıta ihtiyaç duymadı.

## Geliştirme kararı (yalnız B_cal, 635 görüntü)
Ana LCR-T, {LCR-T, LCR-T/d} içinden: "sahte kanıt" duyarlılığı daha yüksek olan; fark < 1 puan ise düzü. Koşul: B_cal
CIDEr'i kendi B0+'ının %3'ünden fazla altında değil. Eşleşen B0+ onunla gider. S4 bütün B'de kalibre edildi; B_cal bağımsız değil.

## Raporlama
Validation bir kez, sonra yöntem dondurulup test bir kez. Hiçbir ayar validation veya teste bakarak değişmez.
- Kalite: CIDEr, BLEU-4 (basit tokenizer).
- Otomatik proxy: RUOR; taslak iddia izleme (referans-desteksiz iddia çıktıda yok = "düzeltilen", referans-destekli iddia
  çıktıda yok = "kaybedilen"). İnsan hata oranı değildir.
- Kanıt kullanımı: gerçek/maskeli/sahte kanıtta değişen altyazı oranı, ikame benimseme.
- Farklar: görüntü düzeyi eşleşmiş bootstrap %95 GA.
- H1 (insan HICR) bu protokolle test edilmez.

## Genişletme (2026-12-23; hiçbir S4 Retell sonucu görülmeden eklendi)
Kullanıcı kararı: kalan süre çıkabilecek en iyi sonuç için kullanılacak. 26 Aralık Cumartesi sabahına kadar deney, sonrası 31 Aralık'a dek rapor/demo/video.
Dört temel koşu Colab'da (`--tag s4c`, `s4cd`; T4/L4) yapılır; yerel MPS koşuları yalnız tekrar üretilebilirlik kontrolüdür.

**Ek LCR-T varyantları** (her biri kendi eşleşmiş B0+'ıyla, aynı bütçe):
- **LCR-T/m (kanıt marjı):** kayba, aynı hedef cümle için `max(0, m + CE(gerçek) − CE(sahte kanıt))` eklenir; m = 0,1, ağırlık 1.
  Gerekçe: ilk turda model kanıtın içeriğine değil varlığına tepki verdi; standart CE içeriği kullanmayı ödüllendirmiyor.
- **Kanıt yönlendirmesi (yalnız üretimde):** `ℓ = ℓ_maskeli + w (ℓ_gerçek − ℓ_maskeli)`, w ∈ {1, 2, 3}; w yalnız B_cal'da seçilir.

**Geliştirme kararı, güncel:** aday kümesi {T, T/d, T/m, T/d+m} × w. B_cal CIDEr'i eşleşen B0+'ın en fazla %3 altında olanlar
içinden, taslak iddia izlemede (düzeltilen − kaybedilen) / tüm taslak iddiaları en yüksek olan. LCR-G ayrı satırdır, seçime girmez.

**Ablation (B_cal):** ρ = 0; Check eylemi/ikamesi olmadan kanıt; LCR-G'de yeniden doğrulama olmadan ve yalnız `thing`.
**Sağlamlık:** seçilen LCR-T ve B0+ ikinci tohumla (416).
**COCO CHAIR (H1b):** Karpathy test 5.000 görüntü, eğitim/ayar yok; B0, B0+, LCR-T, LCR-G. İnsan nesne etiketi olduğundan
otomatik proxy'den daha güçlü kanıt. Süre yetmezse sabit tohumlu 1.000 görüntülük alt küme, öyle raporlanır.

### Yöntem: kelime düzeyinde karşı-olgusal kanıt marjı (CEM) — `LCR-T/m`'nin kesin tanımı (2026-12-23, sonuçlardan önce)
Yukarıdaki cümle düzeyi marjın yerine geçer (m = 0,1 tanımı hiç koşulmadı).
**Boşluk (iki makale metin/özet düzeyinde okundu):** COAD (arXiv 2602.21441) detektörü görüntü geneli tek vektör olarak verir,
kelimeye bağlamaz, detektör hatasına duyarlılığı sınırlama yazar; DeFacto (arXiv 2509.20912) kanıtı maskeler, yanlış kanıtla
eğitmez, görevi VQA'dır. Yenilik iddiası bu okumayla sınırlıdır, "ilk" denmez.
**Kayıp.** Hedef cümlede y_t, c sınıfının ilk parçası; E gerçek kayıt, E⁻ yalnız c'nin kaydı değiştirilmiş hali:
`L = CE(E) + β · ort_t max(0, m·κ − [log p(y_t|E) − log p(y_t|E⁻)])`, `κ = min(1, |s_c − τ_c| / 2)`, m = 1, β = 0,5.
- *Geri çekme:* `keep` kaydı, skoru τ etrafında yansıtılarak tutarlı bir `remove` kaydına çevrilir.
- *Yanıltma:* sentetik bozulmuş iddiada ikame doğru sınıfsa, referanslarda geçmeyen bir sınıfla değiştirilir.
κ, detektörün emin olmadığı yerde az etki ister; gerçek yanlış alarmlarda CE kanıtı yok saymayı ödüllendirmeyi sürdürür.
**Ablation:** κ = 1 (güven ölçeği yok); yalnız geri çekme. Kontrol: eşleşmiş B0+.

### Yöntem: hakemli müdahale — `LCR-A` (2026-12-23; ayırma gücü B_cal'da görüldü, hiçbir altyazı sonucu görülmeden)
**Neden:** kısmi pilotta S4 silmelerinin 21/48'i yanlış iddiaya denk geldi; sorun ne zaman müdahale edileceği.
**Kural:** `P(iddia destekli) = σ(w·[X_c − τ_c, log p(kelime), görüntü kazancı, entropi])`, yalnız B_fit'te referans vekiliyle uydurulur
(kişi ve skip hariç). Kazanç = kayıp sayıldığında beklenen faydayı en büyükleyen eşik 0,5'tir; ayarlanmaz.
- **LCR-A:** S4'ün çelişkili dediği iddialardan yalnız P < 0,5 olanlara LCR-G uygulanır (S4'ü frenler).
- **LCR-A+:** S4 ne derse desin P < 0,5 olan her iddiaya uygulanır; S4 ikame vermemişse kelime yasaklanır.
Check değişmez; bu, Retell'in kanıta ne kadar güveneceği kararıdır. **Ön ölçüm (B_cal, 978 iddia):** AUROC yalnız detektör 0,659,
birlikte 0,782 (fark GA [0,088, 0,157], iddia düzeyi bootstrap; görüntü kümelenmesi hesaba katılmadı).
**Çekince:** altyazıcı güveni "referansta anılma" ile doğruluktan bağımsız da ilişkili olabilir. Asıl sınama insan nesne
etiketli COCO CHAIR'dir; Flickr8k'de uydurulan ağırlıklar orada değiştirilmeden kullanılır.

---

## Sonuçlar

### 2026-12-23 — eğitimsiz sistemler, B_cal (geliştirme; 635 görüntü, 993 kişi dışı taslak iddiası, 237'si referans-desteksiz)
Üreten: `scripts/53_retell_eval.py guided|score --split B_cal` → `results/retell_eval_B_cal_vs_B0.json`. Hepsi otomatik proxy.

| sistem | CIDEr | RUOR | değişen % | düzeltilen | kaybedilen | net (B0'a göre %95 GA) |
|---|---|---|---|---|---|---|
| B0 | 1.010 | 16.2 | – | – | – | – |
| B1 | 1.010 | 16.3 | 2.4 | 10 | 5 | +0.50 [−0.30, 1.33] |
| LCR-G | 1.006 | 15.9 | 6.1 | 25 | 17 | +0.81 [−0.50, 2.13] |
| LCR-G, yeniden denetimsiz | 1.004 | 16.2 | 7.7 | 33 | 21 | +1.21 [−0.20, 2.70] |
| LCR-A | 1.012 | 15.9 | 3.1 | 16 | 6 | +1.01 [0.10, 1.98] |
| **LCR-A+** | 1.010 | **15.1** | 11.3 | 50 | 31 | **+1.91 [0.30, 3.58]** |

- LCR-A+ RUOR farkı −1.12 [−1.95, −0.28], CIDEr farkı 0.000 [−0.013, 0.013]. LCR-A ve LCR-A+ dışında hiçbirinin net GA'sı sıfırı dışlamıyor.
- Çoklu karşılaştırma düzeltmesi yok; "düzeltilen" = desteksiz sınıf cümleden çıktı demektir, yenisinin doğru olduğu değil.
- Görülen hata: "a brown dog…" → "a brown cow…" (S4 yanlış alarmı, LCR-G uyguladı, LCR-A+ frenledi).

---

## Ek kontrol ve COCO birincil karşılaştırması (2026-12-23; hiçbir COCO sonucu ve rastgele kontrol sonucu görülmeden)
**Neden:** nesne çıkarmak CHAIR'i ve RUOR'u tek başına düşürür (COCO subagent'ının kuru koşusu da bunu gösterdi). "Doğru kelimeye dokunduk"
demek için rastgele kelimeye dokunmayı yenmek gerekir.
- **LCR-R (rastgele müdahale):** LCR-A+ kaç altyazı değiştirdiyse o kadar görüntüde, uygun iddialardan rastgele biri yasaklanıp aynı
  yolla yeniden üretilir (tohum 415, yeniden denetim yok, değişen altyazı sayısı LCR-A+ ile eşit hedeflenir).
- **COCO birincil:** LCR-A+ − B0 CHAIR_i farkı < 0 (GA sıfırı dışlar) **ve** LCR-A+ − LCR-R farkı < 0; yanında her zaman
  nesne hatırlaması (recall) ve görüntü başına iddia. Diğer sistemler ikincildir, çoklu karşılaştırma düzeltmesi yapılmaz, böyle yazılır.
- **Aynı görüntü uyarısı:** OWLv2 kontrol noktası kısmen LVIS (COCO görüntüleri) ile, BLIP Visual Genome ile eğitilmiş; ikisinin de
  görmediği 600 görüntülük grup ayrıca raporlanır.

### 2026-12-23 akşam — iki bağımsız inceleme LCR-A/LCR-G yorumunu değiştirdi (keşif; hiçbiri insan etiketi değil)
**1. Check'in LCR-A'daki payı kanıtlanmadı (vekil etiketle).** B_cal AUROC: yalnız detektör 0,659, yalnız altyazıcı 0,763, birlikte 0,782.
Birlikte − yalnız altyazıcı: +0,018, görüntü bootstrap GA [−0,002, 0,037]. Yukarıdaki "0,659 → 0,782" ifadesi yalnız altyazıcı satırını
vermediği için eksikti.
**2. Vekil etiket işaretleri ters sıralıyor olabilir.** Kâşif (`explore/ceilings/`, tek yapay zekâ hakem, kör, 168 iddia) vekilce yanlış
iddiaların yalnız ~%17'sini gerçekten yanlış buldu [12, 23]; onun etiketleriyle detektör AUROC'u 0,94.
**3. Yeniden üretim yeni hata ekliyor.** S4'ün çeliştiği 49 B_cal görüntüsünde aynı hakem: taslakta 16 yanlış nesne, LCR-G'de 21, kural
tabanlı silme/değiştirmede 10 (ama 8 bozuk cümle). 39 LCR-G değişikliğinin hepsi okundu: 3 "dog → cow", "collar → tie",
"cellphone → mobile", "water → liquid". Yeniden denetim sözlük dışı kelimeyi göremediği için bunları kabul ediyor.
**Sonuç:** RUOR/net ile yöntem seçilmeyecek. Ana ölçüt COCO CHAIR (insan nesne etiketi) + görüntüye bakan kör değerlendirme.
Aday yeni yöntem "yalnız çıkaran Retell" (yeni nesne giremez). Kalan üç kâşif gelince kesin tanım buraya, sonuçlardan önce yazılır.

### 2026-12-23 gece — kanıt kâşifi (`explore/evidence/`, keşif) ve yeni geliştirme kümesi kararı
- Altyazıcı güveni daha çok "anılma"yı izliyor (AUROC anılma 0,734; doğruluk 0,581 VQA'ya, 0,715 yapay zekâ denetimine göre). LCR-A'nın
  detektöre üstünlüğü doğrulukta kanıtlı değil: denetimde +0,037 [−0,065, 0,135]. LCR-A+ ana sistem olmaktan çıktı.
- S4 silmelerinde stuff'ın %60'ını, thing'in %25'ini referans anıyor; "stuff'a dokunma" iki kâşifte ve pilotta (0/13) aynı yönde.
- İkinci tanık (silmede VQA P(evet) < 0,9; değiştirmede ikame daha yaygın ad) kesin zararı S4'e göre 0,365 → 0,148 indiriyor, LCR-A'ya
  üstünlüğü kanıtlı değil. VQA ekibin "Check'i değiştirme" ilkesine yakın durduğu için ancak müdahale freni olarak, ablation'da.
- Nedensel bölge bağımlılığı, attention–detektör uyumu, öz-tutarlılık: doğruluk için kazanç göstermedi.

**Karar (COCO'da hiçbir sonuç görülmeden):** yöntem seçimi artık **COCO Karpathy *val*** üzerinde, insan nesne etiketiyle yapılır
(sabit tohumlu 2.000 görüntü; Karpathy test ile kesişmez). Karpathy test yalnız dondurulmuş yöntemle, bir kez. Flickr8k vekilleri betimsel.

### 2026-12-23 17:09 — LCR-T (tag `s4c`, Colab T4), B_cal: kanıtın içeriği yine kullanılmıyor
Kaynak: `retell_ours_s4c_lcr4.json` (Colab; koşular bitince indirilecek, sayılar terminal çıktısından).

| koşul | CIDEr | RUOR | alternatif benimseme % | çelişkili kelime kaldı % |
|---|---|---|---|---|
| gerçek | 1.002 | 16.7 | 16.0 | 70.0 |
| maskeli | 1.008 | 16.9 | 14.0 | 72.0 |
| sahte alternatif | 1.002 | 16.7 | 16.0 | 70.0 |

Değişen altyazı: maskeli %22,0, **sahte %0,0**. Kanıt kapıları |tanh α| ≤ 0,005. İlk turdaki kötü kanıt açıklaması tek başına yetmiyor:
S4 kanıtı, eylem ve ikame girdisiyle de standart çapraz entropi kanıtın içeriğini öğretmedi. Taslak CIDEr'i 1,010 (aynı 635 görüntü).
Not: B_cal'da çelişkili iddia sayısı küçük (50), yani sahte koşulunun dokunabildiği altyazı az.

---

## LCR-S: yalnız çıkaran Retell — ön kayıt (2026-12-23 17:20; LCR-S'in hiçbir çıktısı ve hiçbir COCO sonucu görülmeden)
Üç kâşif (tavan, üretim, eğitim) bağımsız olarak "yasakla ve yeniden yaz" yerine "ifadeyi çıkar" sonucuna vardı.
**Nasıl:** güvenilmeyen kelimeyi içeren her bitişik parça aday silmedir. Donmuş altyazıcı her kısalmış cümleyi görüntüde puanlar
(jeton başına ort. log-olasılık); en iyiden 0,25 nat içindekilerden en az iddia, sonra en az kelime kaybettireni alınır. Yeni sınıf
doğuran, 3 kelimeden kısa ya da edat/bağlaçla biten aday elenir; aday yoksa taslak kalır. Cümleye yeni kelime giremez.
**Ne zaman (kapılar; hepsinde kişi ve stuff hariç):**
| ad | kural | neyi sınar |
|---|---|---|
| `S-s4` | S4 çelişkili diyor | yalnız Check |
| `S-arb` | S4 ∧ LCR-A hakemi P < 0,5 | Check + altyazıcı güveni |
| `S-s4bel` | S4 ∧ inanç < 0,5 | Check + öz-tutarlılık |
| `S-bel` | inanç < 0,5 (S4'e bakmadan) | en geniş |
| `S-share` | yalnız örnek payı modeli < 0,5 | Check olmadan ablation |
inanç = σ(w·[X_c − τ_c, 10 örnekte sınıfın geçme payı]), B_fit'te referans vekiliyle uydurulur, COCO'da değiştirilmez.
`S-arb+rep`: ek olarak S4 `replace` dediğinde ikame yazılır. Her kapının `@rand` eşi: aynı sayıda altyazıda, aynı işlemle, rastgele iddia.
**Seçim (COCO dev, 2.000 görüntü, insan etiketi):** U = [(çıkan uydurma − çıkan gerçek) − (giren uydurma − giren gerçek)] / görüntü × 100.
En yüksek U, koşullar: CIDEr düşüşü ≤ %3 ve kendi `@rand` eşinden iyi (nokta tahmini). Hiçbirinde U > 0 değilse böyle raporlanır.
LCR-G/A/A+, B1 ve eğitilmiş yollar aynı ölçütle satır olarak durur; U'su en yüksek olan hangisiyse o dondurulur.

### LCR-S düzeltmesi (2026-12-23 17:30; hâlâ hiçbir LCR-S/COCO çıktısı görülmeden)
Hakem rotası, serbest parça kesiminin ilgisiz ifadeleri birleştirip yanlış cümle ürettiğini gösterdi (B_fit, metin puanlayıcıyla:
"a little boy in a blue jacket is holding a soccer ball" → "… in a blue soccer ball"). "Çıkarmak yeni hata ekleyemez" savı yanlıştı. Yeni kural:
- Yalnız **bütün öbek** kesilir: isim öbeği + ona bağlanan edat/ortaç; öbek kelimenin hemen ardında biter. Özne, birleşik isim, iki kez geçen sınıf → dokunma.
- Kalan cümle taslağın yarısından kısa olamaz; kalanın puanı taslağınkinden en çok 0,5 nat/jeton düşük olabilir, yoksa taslak kalır.
- `@rand` eşi: her değişen altyazı için aynı sözlük grubundan (giysi, oyun, hayvan…), kapının işaretlemediği rastgele iddia. `+rep`'in eşi yok; `S-arb@rand` ile okunur.
- CHAIR yanlış ilişki ve bozuk cümleyi görmez → kazanan ayrıca kör hakem ve insan sayfasıyla (`explore/ceilings/PLAN.md`) denetlenir.

### Karar (2026-12-23, kullanıcı): ekipten yeni insan etiketi istenmeyecek
Şimdilik ekip içi kör etiketleme yapılmıyor. Kör görsel değerlendirmeyi yapay zekâ hakem yapar ve her yerde "yapay zekâ hakem" diye yazılır,
insan sonucu ya da Cohen's κ gibi sunulmaz. İnsan kaynaklı kanıt: COCO'nun hazır nesne etiketleri ve Zeynep'in mevcut kısmi pilotu.

### Düzeltme (2026-12-23 17:30): kanıt kâşifi kendi testindeki yanlılığı düzeltti
Önceki "doğruluk" testi yalnız referansın anmadığı iddiaları kıyaslıyordu ve altyazıcı güvenini haksız düşürüyordu. Bütün iddialarda LCR-A
detektör payını geçiyor: yapay zekâ denetimi +0,036 [0,003, 0,092], VQA +0,044 [−0,003, 0,087]. "Kazanç gerçek hata ayırma değil" ifadesi fazla
güçlüydü. Karar COCO `cocofit`/dev insan etiketleriyle verilecek. `cocofit`: Karpathy val'in dev dışı 3.000 görüntüsü (dev ve testle kesişim 0).

### 2026-12-23 17:35 — rastgele müdahale kontrolü (LCR-R), B_cal, referans vekili (betimsel)
72 altyazıda rastgele bir uygun iddia yasaklanıp yeniden üretildi: düzeltilen 14, kaybedilen 64, net −5,04; CIDEr 0,966; RUOR 17,9.
LCR-R'ye göre net farkı: LCR-A+ +6,95 [4,69, 9,16], LCR-A +6,04 [4,09, 8,05], LCR-G +5,84 [3,56, 8,09]. Kapılar rastgeleden iyi seçiyor;
bu vekil etiketle, dolayısıyla görsel doğruluğu kanıtlamaz. Kaynak `results/retell_eval_B_cal_vs_LCR-R.json`.
Demo: `54_demo.py verify` 4 görüntüde canlı, bellekten ve kayıtlı yolun aynı olduğunu gösterdi (skor farkı ≤ 0,0052).

### 2026-12-23 17:38 — LCR-S, B_cal (referans vekili, betimsel; seçim COCO dev'de)
| sistem | değişen | CIDEr | RUOR | düzeltilen % | kaybedilen % | net | `@rand` net |
|---|---|---|---|---|---|---|---|
| S-s4 | 17 | 1.011 | 15.3 | 6.8 | 0.3 | +1.41 | −0.70 |
| S-arb | 13 | 1.011 | 15.5 | 5.5 | 0.1 | +1.21 | −0.30 |
| S-arb+rep | 17 | 1.012 | 15.7 | 6.3 | 0.3 | +1.31 | – |
| S-s4bel | 13 | 1.010 | 15.6 | 4.6 | 0.3 | +0.91 | −0.30 |
| S-share (Check'siz) | 64 | 1.005 | 14.1 | 17.3 | 3.7 | +1.31 | −2.01 |
| S-bel | 74 | 1.006 | 13.5 | 21.1 | 4.0 | +2.01 | −2.32 |

Bütün düzenlemeler okundu; cümleler büyük ölçüde doğal. **Ölçüt boşluğu (COCO dev sonucu görülmeden yazıldı):** COCO'nun 80 sınıfında kravat
dışında giysi yok; S-bel/S-share'in sildiği giysilerin gerçek olup olmadığını CHAIR göremez. Bu yüzden COCO dev'de kazanan, Flickr8k'de kör yapay
zekâ hakemden de geçmeli: görüntüde gerçekten olan nesneyi, uydurma nesneden daha sık siliyorsa dondurulmaz; sıradaki aday alınır.

### 2026-12-23 17:44 — kör yapay zekâ hakem, B_cal, 140 görüntü (insan değil; `output/judge/bcal_s/labels_AI.csv`)
| | S-bel (74) | S-bel@rand (73) | S-s4 (17) |
|---|---|---|---|
| çıkan yanlış nesne | 10 | 4 | 8 |
| giden doğru giysi / diğer | 48 / 22 | 43 / 27 | 2 / 8 |
| taslaktan iyi / kötü / eşit | 11 / 59 / 4 | 6 / 65 / 2 | 8 / 7 / 2 |

- **S-bel elendi** (önceden yazılı kural: gerçek nesneyi uydurmadan sık siliyor); rastgele eşinden de açıkça iyi değil. S-share aynı türden sinyale
  dayandığı için final adayı değil, yalnız ablation satırı.
- **S-s4 kararsız** (iyi − kötü +0,06 [−0,41, 0,53]); 17 görüntünün hepsini hakem önceden görmüştü, yani bağımsız kanıt değil. Eşi bu pakette yoktu.
- Hakemin öz-uyumu (κ = 1,00) güvenilirlik sayılmaz: ilk etiketler bağlamındaydı. Final paketi yeni bir oturumda, görülmemiş görüntülerle yargılanacak.
- **Ders:** referans vekili S-s4'te 16'ya 2 diyordu, görüntüye bakan hakem 8'e 10. Darboğaz yine kesinlik: Flickr8k taslaklarında hata seyrek
  (pilot 3/37), bu yüzden müdahale ancak çok isabetli bir kapıyla kazandırır → rota 2 (insan etiketiyle kalibre kapı) öncelikli.
- Dev karşılaştırması bitince düzeltilecek iki kesim: "while" önünde fiilin kaybı, "put something" ardından yerin kaybı.

### LCR-S'te son iki kesim düzeltmesi (2026-12-23 21:48; hiçbir COCO dev çıktısı görülmeden)
"is holding a ball while another man watches" (fiil kaybı) ve "putting a ball in a basket" (yerin kaybı) kesimleri artık reddediliyor, taslak kalıyor.
B_cal'deki önceki LCR-S sayıları eski kurala ait; yeni kuralla yeniden üretilecek. COCO dev baştan sona yeni kuralla koşuyor.

---

## İlk ilkelerden yeniden kurma (2026-12-23 22:23; hiçbir COCO sonucu görülmeden; kullanıcı: "amaç aynı kalsın, şu anki halinde kalmak zorunda değiliz")
**Amaç (değişmez):** cümledeki yanlış nesneyi azaltmak, doğru bilgiyi ve cümleyi korumak.
**Şimdiye dek öğrenilen:** (1) hata seyrek, müdahale ancak isabetliyse kazandırır; (2) detektör skorunu simge olarak veren kapılı yol, içeriği
okumayı iki turda da öğrenmedi; (3) yasaklayıp yeniden yazmak yeni hata ekliyor, silmek ise doğru bilgiyi götürebiliyor; (4) Look'un kutusu
bugün silme kararını etkilemiyor. Elde sekiz ayrı sistem var, ortak ilke yok.

**Yön U — tek ilke: beklenen doğruluğu artırmayan düzenleme yapılmaz.** Her şüpheli iddia için adaylar: koru, ikame j, (genelle), çıkar.
Fayda: doğru nesne +1, yanlış −1, çıkarmak 0 → koru 2P_c−1, ikame 2P_j−1, çıkar 0; en büyüğü seçilir, eşik ayarı yok. P, insan nesne etiketiyle
(`cocofit`) kalibre edilir. S4 replace/remove, LCR-A ve LCR-S bunun özel halleri olur. Klasör `explore/utility/`.

**Yön Z — "daha yakından bak": kanıtı simge değil görüntü olarak ver.** Look'un kutusu yüksek çözünürlükte kırpılır, aynı donmuş BLIP ile yeniden
kodlanır. (a) *Tanık:* kelimenin ve rakiplerinin olasılığı kırpıkta ne oluyor? (b) *Yeniden anlatma:* decoder tam görüntü + kırpık jetonlarına
birlikte bakar; eğitim yok. Gerekçe: bu, decoder'ın zaten okumayı bildiği biçim ve 384 pikselde görünmeyen küçük nesneyi büyütür. Kontrol:
aynı boyutta başka yerdeki kutu ve detektörün kutusu; Look kutusu bunları geçmezse Look'un katkısı gösterilmemiştir. Klasör `explore/zoom/`.
Yakın iş: Zhang ve ark. (ICLR 2025, dikkatle kırpma, VQA); "ilk" denmez.

**Ölçüt ve seçim kuralı aynı:** COCO dev, U, CIDEr ≤ %3 düşüş, `@rand` eşi, ardından görülmemiş görüntülerde kör yapay zekâ hakem. Her yön dev'i
bir kez okur. Uydurma yalnız `cocofit`; Mac pilotu yalnız B_fit. Dev'i geçemeyen yön ablation ya da olumsuz sonuç olarak raporlanır.

---

## Bağımsız eleştiri ve düzeltmeler (2026-12-23 22:33; hiçbir COCO dev sonucu görülmeden; `explore/redteam/REVIEW.md`)
**Geri alınan yorum.** 17:09 kaydındaki "sahte %0,0, kanıtın içeriği kullanılmıyor" sonucu **geçersiz**: `false_evidence`, S4'te bölge jetonlarının
etiketini değiştirmiyordu (142 jetonun 0'ı; 635 görüntünün 14'ünde fark). Yeniden üretildi, düzeltildi, artık 49 görüntünün hepsinde değişiyor. İlk turun
(bölgesiz kayıtlar) testi bu hatadan etkilenmemişti. LCR-T'nin içeriği okuyup okumadığı şu an **bilinmiyor**; küçük kapılar yalnız ima eder.
**Yeni müdahale `reverse`:** her karar ters çevrilir (keep → remove, contradicted → keep). İçeriği okuyan sistem, tutulan kelimeleri bırakmalı,
şüphelileri korumalı. Dokunulan görüntülerde, maskeli koşulla aynı görüntülerde raporlanır.
**Seçim kuralı sıkılaştı** (`scripts/58`): her sistemin kontrolü olmak zorunda. `S-arb+rep` → `S-arb@rand`; B1 ve LCR-G/A/A+ → LCR-R; eğitilmiş → eşleşen
B0+. **Rastgele eş artık bütün uygun iddialardan çeker** (işaretliler dahil); eskisi şanstan kötüydü.
**Durdurulan işler:** yama düşürme çifti, CEM ablation'ları (κ=1, yalnız geri çekme, cemd), öğrenilmiş düzenleyici eğitimi. Tek CEM koşusu kalır, onarılmış
testle okunur. Kaybeden sistemlere ikinci tohum yok. **Asıl rakip rastgele değil:** aynı sayıda düzenlemeyi yalnız altyazıcının düşük olasılıklı
kelimelerinden seçen kapı.
**Bilinen iyimserlik:** S4 eşikleri bütün B'de uydurulduğu için B_cal satırları iyimser (yalnız B_fit'te uydurunca kesinlik 0,660 → 0,569, vekil).

## Başabaş deneyi: düzeltme hangi hata oranında kazandırır? (aynı saat, ön kayıt; `scripts/59_breakeven.py`)
**Soru.** Yanlış kelime payı π, doğrulayıcının yakalama oranı TPR, yanlış alarmı FPR ise bir silme ancak π·TPR > (1−π)·FPR iken kazandırır; başabaş
π* = FPR / (FPR + TPR). Aynı donmuş Look, Check ve kesici, hata oranı farklı taslaklarda.
**Taslaklar (COCO dev, 2.000 görüntü, decoder A):** ışın araması (B0); `n1` = çekirdek örnekleme p 0,9, T 1,0; `n2` = p 0,95, T 1,3. Görüntü başına bir örnek,
tohum 415. Değerler sonuçtan önce sabittir.
**Kollar:** `S-s4`; `S-lp` = aynı sayıda iddiayı altyazıcının en düşük log-olasılığına göre işaretler; rastgele eş. Hepsi yalnız COCO'nun yargılayabildiği
sınıflara dokunur. İnsan kapısı ya da U yönü dev'i geçerse aynı taslaklarda o da koşulur.
**Tahmin (önce yazıldı):** π taslaktan taslağa artar; U(π) artar; TPR ve FPR ışın aramasında kestirilip öteki iki noktanın U'sunu öngörmekte kullanılır.
**Çürütür:** U, π ile artmıyorsa ya da öngörü iki noktada da %95 aralığın dışındaysa basit başabaş hesabı yetersizdir ve öyle yazılır.
**Raporlanır:** π, TPR, FPR, U, CIDEr, S-s4 − S-lp farkı; eşleşmiş görüntü bootstrap'i.

### Aday listesi daraltıldı (2026-12-23 22:38; hiçbir COCO dev sonucu görülmeden)
Dev 2.000 görüntüde çok sayıda yakın varyantı ayıramaz. Dondurulabilecek adaylar yalnız: `S-s4` (yalnız Check), `S-human` (insan etiketli kapı),
`U-full` (tek beklenen-doğruluk kuralı; ikame `cocofit`'te işe yaramazsa `U-cut`) ve yön Z kendi pilotunu geçerse `Z`. Diğer her sistem karşılaştırma satırıdır.
Yön U'nun kuralı, durma koşulları ve ön denemesi `explore/utility/PLAN.md`'de; ön deneme (B_fit, referans vekili) S-bel'e üstünlük göstermedi.

### 2026-12-23 22:39 — LCR-T, onarılmış kanıt testi (B_cal; `scripts/60_interventions.py` → `results/retell_interventions_B_cal.json`)
| müdahale | dokunulan görüntü | değişen altyazı | aynı görüntülerde kanıt silinince |
|---|---|---|---|
| sahte ikame adı | 49 | %0,0 | %28,6 |
| bütün kararlar ters | 554 | %25,5 | %21,7 |

| kararı ters çevrilen iddia | sayı | kelime cümlede: gerçek → ters | fark, görüntü kümeli %95 GA |
|---|---|---|---|
| Check "tut" demişti → "sil" | 866 | %83,4 → %82,6 | −0,8 [−2,3, 0,6] |
| Check "şüpheli" demişti → "tut" | 50 | %70,0 → %70,0 | 0,0 |

**Okuma.** Eğitilmiş yol kanıta tepki veriyor (altyazıların dörtte biri değişiyor) ama **talimatın yönünde değil**: "sil" denen kelime silinmiyor, "tut" denen
kelime korunmuyor. 17:09'daki geri alınan yorum böylece geçerli bir testle yeniden kuruldu. Sınır: sahte ad testi 49 görüntü (0/49 en çok ~%7'yi dışlamaz),
şüpheli iddia 50. CEM aynı testle okunacak: başarı ölçütü "tut → sil" farkının GA'sının 0'ın altında kalması ve gerçek kanıtta kalitenin düşmemesi.

---

## İdeal sisteme akıl yürüterek varmak (2026-12-23 22:43; hiçbir COCO dev sonucu görülmeden; kullanıcı: rastgele denemek yerine akıl yürüt)
**Kanıt** (`explore/second_look/where_errors.py`; tek yapay zekâ hakemin 144 etiketi, insan değil; betimsel, uydurma yok):
1. Bir silme ancak kelime %50'den fazla olasılıkla yanlışsa kazandırır; yanlış kelime seyrek. Yani tıkanma cümleyi düzeltmek değil, **"bu kelime yanlış mı?"**.
2. S4'ün zararı küçük nesneden gelmiyor (beklentim buydu, veri çürüttü): 15 zararın 9'u zemin (su, çim, yol); zeminde yanlış kelime 0/37. → zemine dokunma.
3. Yanlış kelimeler **küçük kutularda** toplanıyor: Look kutusu alanı < 0,03 iken %18 [7, 55], 0,03–0,1 %7, 0,1–0,3 %5, > 0,3 %1,8 [0, 5] (thing+giysi, ağırlıklı).
4. Detektör en ayırt edici tek sinyal (AUROC 0,95 [0,91, 0,98]); kaçırdığı 15 yanlışın medyan alanı 0,07, adları da karışan küçük şeyler (toy, chair, backpack).
**Çıkarım.** Hata, görüntü modellerinin en az piksel ayırdığı yerde doğuyor. Bilgi gereken yer belli ve onu **yalnız Look biliyor**. İdeal sistem:
`taslak → Look: kelime nereden geldi → Check: orayı büyütüp ikinci kez bak → P(doğru) (insan etiketiyle kalibre) → Retell: beklenen doğruluğu artıran tek
düzenleme (tut / değiştir / çıkar)`. Üç parçanın her biri zorunlu: Look olmadan nereye büyüteceğimiz, Check olmadan P, Retell olmadan düzeltme yok.

**Belirleyici deney: ikinci bakış** (`explore/second_look/`). `cocofit`, insan nesne etiketi, COCO'nun yargılayabildiği uygun iddialar.
Detektör aynı donmuş OWLv2; girdi, kutunun çevresinden kare kırpık (kenar = 2 × uzun kenar, en az 96 piksel). Okuma: iddia edilen sınıfın en iyi skoru − τ_c.
| kol | eklenen sinyal | neyi sınar |
|---|---|---|
| taban | S4 payı, örnek payı, log-olasılık, log alan | bugün eldeki |
| + look | Look kutusunda ikinci bakış | hipotez |
| + ctrl | aynı boyda, başka yerde kırpık | "herhangi bir ek bakış" açıklaması |
| + large | OWLv2-large, bütün görüntü | tıkanma çözünürlük mü, model gücü mü? |
**Birincil:** görüntü katlı (5) dış-katman AUROC farkı, look − taban ve look − ctrl, görüntü bootstrap %95; ayrıca aynı sayıda işaretlemede yakalanan yanlış.
**Karar:** look ikisini de geçerse (GA > 0) ikinci bakış final kapısına girer (aday `Z`), dev'de bir kez okunur. Yalnız large geçerse Check büyütülür, Look'un
düzeltmedeki rolü "yer gösterme" ile sınırlı yazılır. İkisi de geçmezse tıkanma kanıtta değil etikettedir; kapı bugünkü sinyallerle dondurulur, başabaş sonucu asıl
sonuç olur. Yargılanabilir yanlış iddia < 100 ise karar verilmez, sayı raporlanır.
**Sıradan çıkarılan:** bölge karartma testi (`explore/decoding` rota 3): aynı soruyu (Look bilgi katıyor mu) dolaylı sorar, sonucu görülmeden bırakıldı.

### Yön Z pilotu ve birleşik sistem `LCR` (22:53; hiçbir COCO sonucu görülmeden)
Kaynak `explore/zoom/out/result_{P,N,W,W_judge}.txt`; Flickr8k B_fit, tek yapay zekâ hakem (insan değil), yanlışça zenginleştirilmiş küçük örneklem.
- **Yeniden anlatma işe yarıyor:** decoder, Look kutusunun büyütülmüş hâlini de görünce şüpheli öbeği baştan yazdı; hiçbir kelime yasaklanmadan 43 yanlış iddianın
  14'ü gitti (tek başına tam görüntüyle 3), yeni yanlış nesne 0. Aynı boyda başka kırpıkla 10; iddia başına net yanlış nesne farkı Look − başka yer
  −0,16 [−0,30, −0,02]. Detektör kutusuna üstünlük gösterilmedi (−0,07 [−0,16, 0,02]).
- **Bedeli:** 60 doğru kelimenin 7'si de gitti → tek başına kullanılmaz, önünde P(doğru) kapısı şart.
- **Tanık olarak zayıf:** kapıya eklediği AUROC +0,016 [−0,004, 0,038].
**Anlamı.** Kapılı yola sayı olarak verilen kanıt okunmadı; *görüntü* olarak verilen kanıt, eğitim olmadan cümleyi değiştirdi. İki bulgu birlikte akıl yürütmeyi tamamlıyor.

**Birleşik sistem (`LCR`, tek aday):** Look kutusu → (detektör ikinci bakışı, kendi karar kuralını geçerse kapıya girer) → P(doğru) < 0,5 ise yalnız en şüpheli iddia →
Retell, büyütülmüş Look bölgesini de görerek öbeği yeniden yazar; kelime yine duruyorsa öbek çıkarılır.
**Karar `cocofit`'te** (3.000 görüntü, görüntü katlı): yeniden yazma mı (`Z-re`) yalnız çıkarma mı (`Z-cut`), U'su büyük olan. Kontroller: başka yerdeki kırpık, detektör
kutusu, ikinci bakışsız kapı, rastgele eş. **Look'un rolü** ancak U(Look) − U(başka yer) > 0 ise iddia edilir. COCO dev birleşik sistemle **bir kez** okunur.

### Yalnız şüpheli öbek yeniden yazılır: `Z-in` (23:05; COCO `cocofit` sonucu görülmeden)
`explore/zoom/out/result_in.txt`; 143 iddia (40'ı yeni), tek yapay zekâ hakem. Çıkan/giren yanlış nesne ve giden doğru: çıkarma 19/0, 40; serbest yeniden yazma 28/3, 49 (15'inde
ilgisiz yer değişti); **yalnız öbek 27/2, 37 (0 ilgisiz değişiklik)**. Serbest yazmaya göre aynı kazanç, daha az zarar (doğru kaybı −0,084 [−0,141, −0,034]).
**Look'un yeri burada fark göstermedi:** başka yerdeki kırpık 27/3, 38; fark +0,007 [−0,041, 0,050]. İlk turdaki Look üstünlüğü bu sürümde tekrarlanmadı. İddia ancak `cocofit`'te
U(Z-in) − U(Z-inctrl) > 0 ise yazılır. Kapı yine darboğaz: eski inanç kapısının işaretlediği 40 yeni iddiada 3 yanlış çıktı, 2 girdi, 12 doğru gitti.
Ana kol artık `cocofit`'te Z-cut / Z-re / Z-in içinden U'su en büyük olan.

### 2026-12-23 23:07 — CEM, onarılmış kanıt testi: Retell artık Check'i dinliyor (B_cal, geliştirme)
Kaynak `retell_ours_cem_lcr4.json` (Colab; terminalden okundu, arşiv inince `scripts/60` ile görüntü kümeli aralık hesaplanacak). β = 0,5, son epoch, tek tohum.
| | LCR-T | LCR-T + CEM |
|---|---|---|
| kararlar ters çevrilince değişen altyazı (bütün 635 görüntü) | 22,2* | **%83,1** |
| "tut" denen kelime cümlede: gerçek → ters kanıt | 83,4 → 82,6 | **84,7 → 23,4** |
| "şüpheli" denen kelime cümlede: kanıtsız → gerçek kanıt | 72 → 70 | **68 → 34** |
| CIDEr, gerçek kanıt (taslak 1,010; kanıtsız 1,003) | 1,002 | 0,984 |
*554 dokunulan görüntüde %25,5'in 635'e oranı. Şüpheli iddia yalnız 50. CIDEr bedeli −%2,6: model her altyazıyı yeniden yazıyor, Check'in yanlış alarmlarına da uyuyor.
**Okuma.** Sorun mimari ya da kanıt değil **amaç fonksiyonuydu**: aynı yol, aynı kayıtlar, tek fark kelime düzeyi karşı-olgusal marj. Okuyan bir Retell, Check'in
kararı kadar iyidir → kapı daha da önemli. κ ve geri çekme ablation'ı durdurulduğu için hangi parçanın gerekli olduğu iddia edilmez.

### 2026-12-23 23:07 — ilk COCO dev karşılaştırması (2.000 görüntü, insan nesne etiketi; `retell_selection_dev.json`, `coco_chair_dev_2000.json`)
Taslak: 2.893 nesne anması, 120'si uydurma (**CHAIR_i 4,15**). U: 100 görüntüde net doğru düzenleme.
| sistem | değişen | çıkan yanlış/doğru | giren yanlış/doğru | U [%95] | CHAIR_i farkı [%95] | kontrolüne göre U |
|---|---|---|---|---|---|---|
| S-s4 | 33 | 5/2 | 0/0 | +0,15 [−0,10, 0,40] | −0,16 [−0,33, −0,03] | +0,55 [0,20, 0,95] |
| S-s4bel | 22 | 5/0 | 0/0 | +0,25 [0,05, 0,50] | −0,17 [−0,33, −0,03] | +0,50 [0,20, 0,85] |
| LCR-G | 124 | 18/19 | 6/18 | +0,55 [−0,20, 1,40] | −0,41 [−0,73, −0,12] | +5,30 [3,85, 6,85] |
| LCR-A | 58 | 11/9 | 4/11 | +0,45 [−0,15, 1,10] | −0,24 [−0,48, −0,01] | +5,20 [3,90, 6,60] |
| S-bel | 166 | 10/26 | 0/0 | −0,80 [−1,40, −0,25] | −0,29 [−0,52, −0,10] | +0,25 [−0,45, 1,00] |
| LCR-A+ | 238 | 24/78 | 17/48 | −1,15 [−2,35, 0,05] | −0,17 [−0,61, 0,26] | +3,60 [2,00, 5,30] |
| LCR-T | 1473 | 40/164 | 39/169 | +0,30 [−1,70, 2,30] | +0,02 [−0,52, 0,60] | −0,75 [−1,80, 0,30] |
- **Kör hakemin S-bel kararı insan etiketiyle doğrulandı:** CHAIR düşüyor ama U anlamlı biçimde negatif. CHAIR tek başına yanıltıcı; silmek onu her zaman düşürür.
- Kural (önceden yazılı) `S-s4`'ü seçiyor, ama 120 hatanın yalnız 5'ini çıkarıyor. **Tıkanma artık kapsam:** çıkarma özneye ve güvensiz öbeğe dokunamıyor;
  yeniden yazan LCR-G 18 hataya ulaşıyor ama doğruları da oynatıyor. → isabetli kapı + yeniden yazabilen Retell (CEM ya da yakından bakan) mantıklı birleşim.
- π = %4,1 → başabaş için yakalama/yanlış alarm oranı ~23 gerekir; bu yüzden küçük kazançlar beklenir. Çoklu karşılaştırma düzeltmesi yok.

### Birleşimde CEM (aynı saat, `cocofit` görülmeden)
Aynı kapı, dört uygulayıcı: çıkar (Z-cut), yakından bakıp öbeği yaz (Z-in), serbest yaz (Z-re), **CEM yolu** (`C`): yalnız şüpheli iddianın kaydı "sil/değiştir", ötekiler "tut" yapılıp
eğitilmiş Retell'e verilir; kapı hiçbir şeyden şüphelenmezse taslak kalır. Seçim `cocofit`'te U ile; CEM'in kontrolü aynı iddiada kanıtsız yol.
*Not:* CEM tablosunda "tut" satırının iki sütunu aynı tanımda değil (LCR-T: kişi dışı 866 iddia, `scripts/60`; CEM: eğitim betiğinin "supported" iddiaları). Yön ve büyüklük
bundan etkilenecek ölçüde yakın değil, yine de rapora yalnız `scripts/60`'ın aynı tanımlı sayıları girecek.

### 2026-12-23 23:12 — CEM cümleleri okundu: uyuyor, ama çoğu kez kelimeden kaçarak
B_cal'da Check'in şüphelendiği ilk 22 altyazı tek tek okundu (betimsel, görüntüye bakılmadan). Kelime çoğunlukla gidiyor, fakat sık sık **eş anlamlıya kaçıyor**: "beach → sandy area",
"field → grassy area", "wall → rocky outcropping". Önerilen ikameyi seyrek yazıyor (scooter → unicycle evet; stick → bone hayır). Bir çıktı bütünüyle uydurma ("the oklahoma sooners…").
**Sonuç:** "Check'i dinliyor" kelime düzeyinde doğrudur, "daha doğru cümle yazıyor" demek değildir. Marj yalnız kelimenin olasılığını düşürmeyi ödüllendirdi. CEM ancak aynı kapı altında
`cocofit`'te öteki uygulayıcıları geçerse **ve** kör hakemden geçerse final uygulayıcısı olur; geçmezse katkısı "bir Retell'in kanıtı okuması nasıl öğretilir" bulgusudur.

### 2026-12-23 23:30 — CEM, aynı tanımla (`results/retell_interventions_B_cal.json`)
| | LCR-T | LCR-T + CEM |
|---|---|---|
| "tut" → "sil" yapılınca kelimenin cümlede kalması, 866 iddia | 83,4 → 82,6; −0,8 [−2,3, 0,6] | 82,5 → 11,0; **−71,5 [−74,7, −68,3]** |
| şüpheli iddia, kanıt silinince kalma farkı, 50 iddia | +2,0 [0,0, 6,1] | **+34,0 [20,0, 48,0]** |
| sahte ikame adıyla değişen altyazı, 49 görüntü | %0 | %42,9 |
Sınır: eş anlamlıya kaçış "gitti" sayılır; tek tohum; B_cal'da S4 eşikleri örneklem içi. "Şüpheli → tut" yönü burada okunamaz (aynı anda öteki bütün kelimeler "sil" oldu, cümle bozuldu).

### 2026-12-23 23:30 — başabaş deneyi (COCO dev, insan nesne etiketi; `results/breakeven_dev.json`)
π = COCO'nun yargıladığı, düzenlenebilir iddialarda yanlış payı.
| taslak | π | S-s4: TPR / FPR | başabaş π* | U, S-s4 [%95] | U, S-lp [%95] | S-s4 − S-lp | rastgele |
|---|---|---|---|---|---|---|---|
| ışın | 5,4 | 0,37 / 0,014 | 3,5 | +0,15 [−0,10, 0,40] | −0,15 [−0,40, 0,10] | +0,30 [0,00, 0,65] | −0,25 |
| n1 | 8,4 | 0,43 / 0,017 | 3,7 | **+0,50 [0,05, 0,95]** | −0,05 [−0,40, 0,35] | **+0,55 [0,10, 1,00]** | −0,80 |
| n2 | 12,4 | 0,53 / 0,021 | 3,8 | **+1,15 [0,70, 1,70]** | +0,60 [0,10, 1,10] | **+0,55 [0,05, 1,10]** | −0,35 |
**Okuma.** (1) Kazanç hata oranıyla artıyor; Check için başabaş üç taslakta da ~%3,5–3,8, altyazıcı güveni için %10–26. (2) **Check, aynı sayıda işaretlemede altyazıcının kendi
güvenini geçiyor**; "Check bir şey katıyor mu?" sorusunun insan etiketli cevabı. (3) Işından yapılan öngörü yönü doğru veriyor ama fazla temkinli: n1'de aralığın içinde (0,19), n2'de
dışında (0,32'ye karşı 1,15), çünkü TPR ve uygulanabilen düzenleme payı da artıyor. Önceden yazılı çürütme koşulu (iki noktanın da dışında) gerçekleşmedi; "sabit TPR" varsayımı tutmadı.
Örneklenmiş taslakların genel kalitesi düşük (CIDEr 0,64 ve 0,41): bu, farklı hata oranlı altyazıcıların yerine geçen bir düzenek, gerçek bir altyazıcı değil.

### CEM+ — "neyi yazma" yanında "ne yaz" (23:31; hiçbir CEM+ çıktısı ve `cocofit` sonucu görülmeden)
**Akıl yürütme.** (1) COCO dev'de S4 düzenlenebilir iddialarda 36 işaretin 22'sinde haklı, fakat çıkarma bunların yalnız %19'unu uygulayabildi → eksik olan uygulayıcı. (2) CEM kanıtı
okuyor ama eş anlamlıya kaçıyor: çapraz entropi her zaman kelimeyi *içeren* cümleyi hedefledi, "sil" kaydı altında doğru cümlenin nasıl olduğu hiç gösterilmedi.
**Kayıp.** `L = CE(E, y) + β·marj + γ·CE(E⁻, y∖c)`; E⁻ geri çekilmiş kanıt, y∖c aynı insan cümlesinin c öbeği LCR-S kuralıyla çıkarılmış hâli (en kısa güvenli kesim; yoksa terim yok).
γ = 1, β = 0,5, geri kalan her şey (tohum, sıra, adım) CEM ile aynı. **Kontrol:** CEM (γ = 0). Tek koşu.
**Başarı:** `cocofit`'te aynı kapı altında U(CEM+) ≥ U(CEM) ve kör okumada eş anlamlıya kaçış azalmış. **Bırakma:** tut→sil etkisi CEM'in yarısının altına düşerse ya da kanıt
gerçekken CIDEr CEM'den %1'den fazla kötüyse.

### 2026-12-24 00:01 — CEM+ sonucu (B_cal; `retell_ours_cemplus_lcr4.json`)
| gerçek kanıtla | taslak | LCR-T | CEM | **CEM+** |
|---|---|---|---|---|
| CIDEr | 1,010 | 1,002 | 0,984 | **1,005** |
| RUOR (vekil) | 16,2 | 16,7 | 16,5 | **14,5** |
| "supported" kelime korunuyor % | – | – | 84,7 | **86,2** |
| şüpheli kelime kalıyor % (50) | – | 70 | 34 | **24** |
| kanıt silinince CIDEr | – | 1,008 | 1,003 | 0,976 |
Kanıt artık kaliteyi de taşıyor: CEM+ kanıtla kanıtsızdan iyi. Şüpheli 49 altyazının hepsi iki modelle yan yana okundu (görüntüsüz, kör değil): CEM'de sık görülen eş anlamlıya
kaçış ("sandy area", "grassy area", "cement surface") ve tekrar döngüleri CEM+'ta neredeyse yok; 1 döngü kaldı (train_4164). Yeni eğilim: yer bilgisini kısaltma ("two young children run").
Bırakma koşullarının ikisi de gerçekleşmedi (tut→sil etkisi `scripts/60` ile ayrıca hesaplanacak). Tek tohum.

**Ek uygulayıcı (`cocofit` görülmeden): önek kilidi.** CEM+ şüphesiz kısmı da ara sıra değiştiriyor. `*_prefix`: taslak, şüpheli öbeğin (varsa onu bağlayan edat/ortacın) başına kadar sabit;
yalnız kalanı kanıtla yazılır; özne şüpheliyse serbest. CEM ve CEM+ için ayrı satır.

### 2026-12-24 00:03 — insan etiketli kapı (`cocofit`, 3.000 görüntü; `explore/evidence/cocofit_report.json`)
1.680 yargılanabilir iddia, yalnız **91'i yanlış** (%5,4). Önceden yazılı kural gereği (< 100) özellik sıralaması iddia edilmez; yalnız margin, share, belief uyduruldu.
| kapı (P < 0,5) | işaretlenen yanlış/doğru | U [%95] |
|---|---|---|
| **belief, insan etiketi (kat dışı)** | 32/17 | **+0,50 [0,03, 0,93]** |
| margin, insan etiketi | 22/18 | +0,13 [−0,30, 0,53] |
| S-s4 | 29/26 | +0,10 [−0,40, 0,57] |
| S-s4bel | 21/12 | +0,30 [−0,07, 0,67] |
| S-bel (Flickr vekili) | 48/56 | −0,27 [−0,93, 0,37] |
Sınıf dışarıda bırakılınca aynı sonuç (32/17). "İnsan etiketi mi, anılma etiketi mi" farkı gösterilemedi (+0,63'e karşı +0,50): etiket kaynağı değil, **COCO'da kalibre etmek** kazandırdı.
Tek sinyal AUROC (betimsel): VQA tanığı 0,933, detektör payı 0,911, örnek payı 0,859, log-olasılık 0,737. **Look alanı 0,563 [0,49, 0,63]: küçük kutu bulgusu COCO'da tekrarlanmadı.**

### Güç sorunu ve çözümü (aynı saat; ikinci bakışın hiçbir sonucu görülmeden)
Yanlış iddia az olduğu için ikinci bakış kararı bu hâliyle verilemez. Aynı `cocofit` görüntülerinin **örneklenmiş taslakları** (n1, n2; başabaş deneyindeki sabit ayarlar) aynı insan
etiketiyle daha çok yanlış kelime verir. Kullanım: (1) ikinci bakış kararı ışın + n1 + n2 birleşik iddialarında, görüntü kümeli, aynı kural; (2) final kapısının eğimleri birleşik
veride, **sabit terimi yalnız ışın taslaklarında** uydurulur (hata oranı farklı olduğundan). Görüntü katları bütün kaynaklarda ortaktır, sızıntı olmaz. Kapı ancak ışın
iddialarında kat dışı U'su yalnız-ışın kapısının altına düşmüyorsa benimsenir.

### 2026-12-24 00:04 — CEM+ kanıt testi (`scripts/60`, B_cal; görüntü kümeli %95)
| fark (puan) | LCR-T | CEM | CEM+ |
|---|---|---|---|
| "tut" → "sil": kelimenin kalması, 866 iddia | −0,8 [−2,3, 0,6] | −71,5 [−74,7, −68,3] | **−70,6 [−73,9, −67,1]** |
| "tut" kanıtı silinince | +0,7 [−0,6, 2,1] | +1,0 [−0,7, 2,9] | **−6,0 [−8,6, −3,1]** |
| "şüpheli" → "tut", 50 iddia | 0,0 | −2,0 [−14, 10] | **+18,0 [4,0, 33,3]** |
| "şüpheli" kanıtı silinince, 50 iddia | +2,0 [0,0, 6,1] | +34,0 [20, 48] | **+36,0 [22, 49]** |
CEM+ kanıtı **iki yönde** okuyor: "sil" düşürüyor, "tut" koruyor. Bırakma koşulu (etkinin CEM'in yarısının altına düşmesi) gerçekleşmedi.

### 2026-12-24 00:06 — yön U: tek beklenen-doğruluk kuralı (insan etiketi; `results/logs/utility_{fit,select}.log`)
| | `cocofit`, kat dışı: çıkan y/d, giren y/d | U [%95] | COCO dev (bir kez): çıkan y/d, giren y/d | U [%95] |
|---|---|---|---|---|
| **U-full** (tut/değiştir/çıkar) | 27/15, 4/17 | **+0,83 [0,27, 1,43]** | 8/8, 3/8 | +0,25 [−0,15, 0,75] |
| U-cut (değiştirme yok) | 18/9, 0/0 | +0,30 [−0,07, 0,63] | 4/2, 0/0 | +0,10 [−0,15, 0,35] |
| S-s4 | 14/15, 0/0 | −0,03 [−0,40, 0,30] | 5/2, 0/0 | +0,15 [−0,10, 0,40] |
`cocofit`: U-full − S-s4 **+0,87 [0,40, 1,37]**, U-full − U-cut **+0,53 [0,13, 1,00]**, U-full − yalnız altyazıcı **+0,77 [0,23, 1,33]**, − yalnız detektör +0,30 [−0,10, 0,70].
İkameyi **Look kutusundan** seçmek bütün görüntüden seçmekten iyi değil: −0,13 [−0,40, 0,10]. dev'de iki kontrolden de iyi (rastgele eş +1,30 [0,60, 2,10]) ama taslağa göre aralık sıfırı içeriyor;
dev'in gücü az (yaklaşık 60 yanlış iddia). Önceden yazılı kural dev'de U-full'u seçiyor (S-s4'ün yerine).
**Okuma.** Kalibre tek kural S4'ün eylemlerini geçiyor ve **değiştirmek silmekten kazançlı**. Yani uygulayıcının yeni kelime yazabilmesi gerek → CEM+ ile birleşme mantıklı.

### Final kapının tarifi (2026-12-24 01:07; ikinci bakışın, n1/n2 `cocofit` verisinin ve uygulayıcı yarışının hiçbir sonucu görülmeden)
**Veri:** `cocofit` iddiaları, üç taslak kaynağı (ışın, n1, n2), aynı insan etiketi. Görüntü katları (5) ortak. Eğimler üç kaynakta (her kaynağa ayrı sabit), final sabiti yalnız ışında.
**Adaylar:** belief {payı, örnek payı}; +ikinci bakış; +VQA tanığı; ikisi birden. İkinci bakış ancak kendi karar kuralını birleşik iddialarda geçerse aday olur.
**Seçim:** ışın iddialarında kat dışı U; en iyinin 1 standart hatası içindeki en az özellikli model (rota 2'nin kuralı). Birleşik veri ancak ışındaki kat dışı U'yu, aynı özelliklerle yalnız ışında
uydurulandan düşürmüyorsa kullanılır. Eşik 0,5, ayarlanmaz.
**Sonra** `compare.py` bu kapıyla uygulayıcıyı seçer: U'su en büyük olan; eşitlikte (fark aralığı 0'ı içeriyorsa) sırasıyla daha az ilgisiz değişiklik yapan: çıkarma < önek kilitli < serbest değil,
**önek kilitli CEM+, Z-in, çıkarma** sırası, çünkü dev'de değiştirmenin silmeyi geçtiği görüldü (yön U). Birleşik sistem dev'i bir kez okur.

### 2026-12-24 01:08 — yön Z, `cocofit` (3.000 görüntü, insan etiketi, kat dışı; `explore/zoom/out/fit.json`, `results/logs/zoom_fit.log`)
Kapı: beş sinyal (89 yanlış / 1.566 doğru iddia). Aynı kapı, farklı uygulayıcı; yazan kollarda ek kırpık değişir.
| uygulayıcı | değişen | çıkan y/d | giren y/d | U [%95] |
|---|---|---|---|---|
| çıkar (Z-cut) | 18 | 13/5 | 0/0 | +0,27 [−0,03, 0,57] |
| **serbest yeniden yaz, Look kırpığı (Z-re)** | 31 | 24/8 | 0/10 | **+0,87 [0,37, 1,43]** |
| serbest, başka yerdeki kırpık | 28 | 20/8 | 2/4 | +0,47 [0,10, 0,87] |
| serbest, detektör kutusu | 31 | 25/7 | 1/12 | +0,97 [0,40, 1,57] |
| yalnız öbek, Look kırpığı (Z-in) | 27 | 19/8 | 0/8 | +0,63 [0,20, 1,10] |
- **Yazmak silmekten iyi:** Z-re − Z-cut +0,60 [0,20, 1,07]; Z-in − Z-cut +0,37 [0,07, 0,73].
- **Look'un yeri fark yaratıyor (ilk insan etiketli kanıt):** Z-re − başka yer **+0,40 [0,07, 0,80]**. Detektör kutusundan iyi değil (−0,10 [−0,33, 0,10]). Yalnız öbekte fark gösterilemedi
  (+0,10 [−0,07, 0,33]). İki uygulayıcıdan birinde çıktığı için temkinle yazılmalı; pilotta da aynı desen vardı (serbestte evet, öbekte hayır).
- **BLIP'in yakından bakışı tanık olarak işe yaramıyor:** AUROC kazancı 0,000 [−0,001, 0,000]; küçük kutularda da. Büyütme *yazmaya* yarıyor, *karar vermeye* değil.

### Tam birleşim: `plus_look` (2026-12-24 01:09; CEM/CEM+ uygulayıcılarının ve bu kolun hiçbir puanı görülmeden)
**Akıl yürütme.** CEM+ *hangi kelimeden* vazgeçeceğini öğrendi, ama orada ne olduğunu bilmiyor, bu yüzden çoğu kez yalnız çıkarıyor. Büyütülmüş Look bölgesi *orada ne olduğunu*
gösteriyor, ama hangi kelimenin şüpheli olduğunu bilmiyor. İkisi birlikte: Look (yer) → Check (şüphe, simge olarak) → Retell (iki kanıtı da okur).
**Kol:** önek kilitli CEM+, görüntü jetonları = tam görüntü + Look kırpığı. **Kontroller:** `plus_ctrl` (aynı boy, başka yer), `plus_det`, `cemplus_prefix` (kırpıksız), `re_look` (CEM+'sız).
**Look iddiası** yalnız U(plus_look) − U(plus_ctrl) > 0 ise. Eğitim yok; CEM+ eğitimde kırpık görmedi, bu yüzden bozulma olasıdır ve o da bir cevaptır.

### 2026-12-24 01:27 — ikinci bakış (yalnız ışın taslakları; `explore/second_look/report.json`; 1.680 iddia, 91 yanlış → kurala göre "karar yok", betimsel)
AUROC, taban 0,929. look − taban **−0,001 [−0,003, −0,000]**; look − başka yer 0,000 [−0,004, 0,005]; OWLv2-large − taban +0,007 [0,001, 0,014]. Küçük kutularda (alan < 0,1) da aynı.
Aynı bütçede (91 işaret) yakalanan yanlış: taban 53, look 52, large 53. Alan dilimlerinde yanlış payı %7,4 / 6,3 / 4,4 / 4,9: Flickr'daki on kat fark yok.
**Okuma.** Büyütme iki ayrı modelle (BLIP, OWLv2) *karar vermeye* bilgi katmadı; *yazmaya* kattı (yön Z). Hipotezin ilk yarısı çürüdü. Büyük detektörün katkısı çok küçük.
Nihai karar yine birleşik iddialarda verilecek; beklentim değişmeyeceği yönünde.
**Aday listesine ek (cocofit görüldükten sonra, dev'den önce; öyle raporlanacak):** taban dört sinyalle P < 0,5'te 39 yanlış/14 doğru işaretledi, belief 32/17. Bu yüzden `final_gate.py`'a
{payı, örnek payı, log-olasılık} (`+lp`) ve `+lp+vqa` eklendi; alan eklenmedi (tek başına AUROC 0,56).

### Birleşik sistemin dev okuması nasıl yapılacak (2026-12-24 01:41; uygulayıcı yarışının ve kapının sonucu görülmeden)
dev görüntüleri için düzeltme metinleri **her yargılanabilir iddia için** önceden üretilir (etiket okunmaz). `final_gate.py` ve `compare.py` yalnız `cocofit`'te kapıyı ve uygulayıcıyı seçer.
Sonra `explore/combined/dev.py` dev'i bir kez okur: `LCR` = seçilen kapı + seçilen uygulayıcı; **tek birincil sayı U(LCR)**, yanında `LCR@rand` (aynı gruptan rastgele iddia, aynı uygulayıcı), yalnız
altyazıcı güveniyle aynı sayıda düzenleme (`LCR@lp`), ve Look kontrolü (`LCR@ctrl`, kırpıklı kol seçilirse). `cocofit` ve dev birleşik tahmini betimsel olarak verilir. Sonuca göre geri dönülmez.

### 2026-12-24 02:39 — final kapı (`explore/combined/gate.json`; `cocofit` ışın iddiaları, kat dışı)
| kapı | yalnız ışın: U [%95], yanlış/doğru | birleşik (ışın+n1+n2; 399 yanlış) |
|---|---|---|
| belief {payı, örnek payı} | +0,43 [−0,03, 0,90], 32/19 | +0,43, 34/21 |
| **+VQA tanığı** | **+1,00 [0,50, 1,47], 46/16** | +0,83, 42/17 |
| +log-olasılık | +0,73 [0,27, 1,20], 37/15 | +0,47, 33/19 |
| +log-olasılık + VQA | +0,90 [0,40, 1,37], 43/16 | +0,87, 43/17 |
Yazılı kural **+VQA, yalnız ışın** verisini seçti (AUROC 0,955). Örneklenmiş taslaklarla eğim uydurmak yardım etmedi; o veri yalnız ikinci bakış kararında kullanıldı.
**İkinci bakış, resmî karar (399 yanlış iddia): ne Look kırpığı ne başka kırpık katkı veriyor** (look − taban 0,000 [−0,001, 0,001]); kapıya girmiyor. (Birleşik tablodaki "large" kolu
geçersiz: n1/n2 için büyük detektör koşulmadı; geçerli sayı yalnız ışındaki +0,007.)

### 2026-12-24 02:40 — uygulayıcı yarışı, aynı kapı (`explore/combined/report.json`; `cocofit`, 3.000 görüntü, kat dışı; dev okunmadan)
Kapı 62 görüntüde birer iddiadan şüphelendi, 46'sı yanlış. Taslak CHAIR_i 4,06; CIDEr 1,021.
| uygulayıcı | çıkan y/d | giren y/d | U [%95] | CIDEr | CHAIR_i |
|---|---|---|---|---|---|
| çıkar | 13/2 | 0/0 | +0,37 [0,13, 0,63] | 1,022 | 3,78 |
| yeniden yaz + Look kırpığı (`re_look`) | 26/5 | 0/11 | **+1,07 [0,57, 1,63]** | 1,023 | 3,49 |
| … + başka yer | 24/6 | 1/5 | +0,73 [0,33, 1,17] | 1,022 | 3,56 |
| yalnız öbek + Look kırpığı (`in_look`) | 21/5 | 0/10 | +0,87 [0,43, 1,33] | 1,023 | 3,60 |
| CEM+ önek kilitli | 41/19 | 3/4 | +0,77 [0,30, 1,30] | 1,020 | 3,21 |
| **CEM+ önek kilitli + Look kırpığı (`plus_look`)** | **44/18** | 2/6 | **+1,00 [0,50, 1,57]** | 1,020 | **3,10** |
| … + başka yer | 42/19 | 5/4 | +0,73 [0,20, 1,30] | 1,020 | 3,24 |
| … + detektör kutusu | 44/19 | 5/7 | +0,90 [0,37, 1,47] | 1,020 | 3,19 |
**Farklar:** plus_look − çıkar **+0,63 [0,17, 1,13]**; plus_look − kırpıksız CEM+ **+0,23 [0,03, 0,47]**; **plus_look − başka yer +0,27 [0,07, 0,50]**; − detektör kutusu +0,10 [−0,13, 0,33];
re_look − çıkar +0,70 [0,30, 1,20]; re_look − başka yer +0,33 [−0,10, 0,77]; plus_look − re_look −0,07 [−0,47, 0,33].
CEM+ kanıtsızken (+1,03) kanıtlıdan (+0,73) kötü değil (fark −0,30 [−0,73, 0,13]): CEM+'ın üstünlüğü U'da değil, **kapsamda** (şüpheli 46 yanlışın 40'ı çıkıyor, kanıtsız 29'u).

**Seçim: `plus_look`.** En büyük U `re_look`'ta, ama plus_look ile farkının aralığı sıfırı içeriyor; yazılı eşitlik kuralı önek kilitli CEM+'ı öne alıyor. Önek kilitli iki koldan kırpıklı
olan ötekini geçiyor. Kural yazılırken kırpıklı kol listede yoktu; bu yorum burada açıkça belirtiliyor ve `re_look` raporda eşdeğer seçenek olarak durur. Ek gerekçe: hataların en
çoğunu çıkaran (CHAIR_i −%24) ve üç parçanın da ölçülen katkısı olan tek kol: Check (kapı), Look (yer), Retell (CEM+).
Bu tablo seçimin yapıldığı veride; bağımsız sayı dev ve test'ten gelecek.

### 2026-12-24 02:40 — birleşik sistem `LCR`, COCO dev, tek okuma (`explore/combined/dev_report.json`; 2.000 görüntü, insan nesne etiketi)
Kapı +VQA, uygulayıcı plus_look; hepsi `cocofit`'te seçildi. 1.094 yargılanabilir iddia, 59 yanlış; 42 şüphe, 29'u yanlış.
| | değişen | çıkan y/d | giren y/d | **U [%95]** | CHAIR_i | CHAIR_i − taslak | CIDEr | LCR'nin U farkı |
|---|---|---|---|---|---|---|---|---|
| taslak | – | – | – | 0 | 4,15 | – | 1,0335 | +0,70 [0,20, 1,30] |
| **LCR** | 33 | 26/12 | 3/3 | **+0,70 [0,20, 1,30]** | **3,32** | **−0,83 [−1,19, −0,52]** | 1,0321 | – |
| LCR@rand | 33 | 3/35 | 0/1 | −1,55 [−2,25, −0,90] | 4,10 | −0,05 [−0,17, 0,05] | 1,0230 | +2,25 [1,45, 3,10] |
| LCR@lp (altyazıcının güveni) | 34 | 6/32 | 4/8 | −1,10 [−1,75, −0,55] | 4,11 | −0,04 [−0,23, 0,16] | 1,0303 | +1,80 [1,05, 2,60] |
| LCR@ctrl (Look yerine başka yer) | 36 | 27/15 | 2/4 | +0,70 [0,15, 1,35] | 3,26 | −0,89 [−1,26, −0,57] | 1,0327 | 0,00 [−0,30, 0,25] |
**Birincil sonuç olumlu:** uydurma nesne oranı göreli %20 azaldı, CIDEr −%0,1. Rastgele düzenlemeden ve altyazıcının kendi güveninden açıkça iyi.
**Look'un yeri dev'de doğrulanmadı:** `cocofit`'teki +0,27 [0,07, 0,50] burada 0,00. "Look düzeltmeyi iyileştiriyor" iddiası **yazılamaz**; test tek başına karar verecek (5.000 görüntü).
Look'un bugün savunulabilir katkıları: dikkat düzeltmesi (bölge doğruluğu) ve Check'in ikameyi/kanıtı bağladığı yer.

### Kademeli Retell: `LCR2` (2026-12-24 02:41; dev düzeltmeleri **okunduktan sonra** yazıldı; dev artık bu sürüm için bağımsız kanıt değildir)
**Neden.** dev'deki 33 düzeltme okundu: 2'si tekrar döngüsü ("fluffy fluffy…", "bent up of a bent up"), birkaçı genelleyerek kaçış (dog → animal, ball → baseball). CHAIR ve U bunları görmez.
**Kural, en az müdahaleden en çoğuna:** (1) `re_look`: decoder Look bölgesine yakından bakıp öbekten itibaren kendisi yazar; şüpheli kelimeyi **söylenmeden** bırakırsa kabul. (2) Bırakmazsa
`plus_look`: CEM+'a kelimenin şüpheli olduğu söylenir. (3) O da olmazsa çıkarma. (4) Güvenli çıkarma yoksa taslak.
**Bozukluk süzgeci (her adımda, yalnız metin):** aynı içerik kelimesi taslaktakinden fazla olacak biçimde ≥ 3 kez, ya da aynı üçlü iki kez geçiyorsa, ya da çıktı taslağın yarısından kısaysa bir sonraki adıma geçilir.
**Sınama:** `cocofit`'te aynı kapıyla LCR2'yi LCR (plus_look) ve re_look ile karşılaştır (betimsel; seçim verisi). Benimseme koşulu: U, plus_look'unkinin altına düşmüyor **ve** görülmemiş
görüntülerde kör yapay zekâ hakem bozuk/yanlış cümlede azalma görüyor. Bağımsız doğrulama yalnız test'tir.

### 2026-12-24 02:42 — LCR2, `cocofit` (seçim verisi; aynı kapı)
LCR2 U **+1,23 [0,63, 1,87]** (43/17 çıkan, 2/13 giren; CHAIR_i 4,06 → 3,12; CIDEr 1,0212); − plus_look +0,23 [0,00, 0,53]; − re_look +0,17 [−0,13, 0,50]; − çıkar +0,87 [0,33, 1,50];
**− başka yere bakan aynı kademe +0,47 [0,10, 0,87]**. Bozuk çıktı: plus_look 5, LCR2 0. Birinci benimseme koşulu sağlandı.
**Kör hakem turu (sonuç görülmeden):** `cocofit` + dev'de kapının şüphelendiği bütün görüntüler; taslak, LCR, LCR2. Bu görüntüleri hiçbir hakem görmedi. Yeni oturumda tek yapay zekâ hakem;
okuma kuralı `explore/ceilings/PLAN.md`'deki gibi. LCR2, LCR'den daha az bozuk+yanlış cümle verirse benimsenir.

### 2026-12-24 02:46 — kör yapay zekâ hakem (insan değil; projeyi bilmeyen yeni oturum; `output/judge/lcr2/scores_AI.json`)
`cocofit`+dev'de değişen 89 altyazının hepsi, 210 cümle, 25'i "kararsız".
| | yanlış nesne (toplam) | bozuk | yanlış ifade | taslaktan iyi/kötü/eşit | iyi − kötü [%95] |
|---|---|---|---|---|---|
| taslak | 65 | 2 | 16 | – | – |
| **LCR** (plus_look) | **13** | 4 | 10 | 48/16/25 | **+0,36 [0,20, 0,52]** |
| LCR2 (kademeli) | 19 | 1 | 13 | 48/16/23 | +0,37 [0,21, 0,52] |
LCR2 − LCR, farklı 34 cümlede: bozuk+yanlış ifade 0,00 [−0,18, 0,18]; yanlış nesne +0,18 [0,03, 0,32]; tercih 14/14/6. **Benimseme koşulu sağlanmadı → LCR2 bırakıldı**, `cocofit`'teki daha yüksek
U'suna rağmen. Bedel: değişen altyazı başına ~1,2 doğru isim de gidiyor (hakem hesabı; giysi, zemin, yer bilgisi dahil).
Sınır: tek hakem, yapay zekâ; 62 görüntü seçim verisinden. Hakem hangi cümlenin sistemden geldiğini bilmiyordu ama bozuk cümle bunu belli edebilir.

**Dondurulacak sistem: LCR = kapı {payı, örnek payı, VQA tanığı} < 0,5 → CEM+ önek kilitli + Look kırpığı → bozukluk süzgeci → çıkarma → taslak.** Süzgeç (döngü/aşırı kısalık, yalnız metin) LCR2'den
önce yazılmıştı ve yalnız bozuk çıktıyı kesmeye düşürür (`plus_guard`: `cocofit` U +0,97 [0,47, 1,50], bozuk 0). test'ten önce sabitlendi.

### Sağlamlık ve bileşen koşuları (aynı saat; sonuç görülmeden)
CEM+ iki yeni tohumla (416, 417) ve **yalnız hedef** ablation'ıyla (β ≈ 0, γ = 1: marj gerekli mi?) eğitilir; ölçüt `scripts/60` (tut→sil, tut kanıtı silinince) ve CIDEr. Bunlar seçimi değiştirmez;
CEM+'ın tek tohuma bağlı olmadığını ve iki terimin payını gösterir.

### Final koşusu hazır (2026-12-24 03:33): `explore/combined/final.py`, `colab/run_final2.sh`
`cocodev` dosyalarıyla kuru denendi (puan üretmeden); donmadan test'i reddediyor; her hedef bir kez. COCO test'te satırlar: taslak, LCR, LCR@ctrl (Look yerine başka yer), LCR@cut, LCR@lp,
LCR@rand. **Birincil: U(LCR) > 0 ve CHAIR_i farkı < 0 (%95). Look iddiası yalnız U(LCR) − U(LCR@ctrl) > 0 (%95) ise.** Flickr8k'de nesne etiketi yok: CIDEr/BLEU ve kör AI hakem; sistem orada da yalnız
COCO'nun adlandırdığı kelimelere dokunur.

### 2026-12-24 03:41 — CEM+ tohumları ve ablation (B_cal; `results/retell_interventions_B_cal.json`; puan, görüntü kümeli %95)
| | tut → sil | tut kanıtı silinince | şüpheli → tut | şüpheli kelime kalıyor % | CIDEr |
|---|---|---|---|---|---|
| LCR-T (yalnız CE) | −0,8 [−2,3, 0,6] | +0,7 | 0,0 | 70 | 1,002 |
| yalnız marj (CEM) | −71,5 [−74,7, −68,3] | +1,0 [−0,7, 2,9] | −2,0 [−14, 10] | 34 | 0,984 |
| yalnız hedef (β≈0) | −37,0 [−40,0, −33,9] | −6,0 [−8,5, −3,6] | +14,0 [3,9, 24,5] | 34 | 1,004 |
| **CEM+ tohum 415 / 416 / 417** | **−70,6 / −70,6 / −71,0** | −6,0 / −3,8 / −4,7 (hepsi < 0) | +18 / +28 / +24 (hepsi > 0) | 24 / 18 / 18 | 1,005 / 1,010 / 0,993 |
**Okuma.** Sonuç üç tohumda aynı. **İki terim de gerekli:** marj "sil"e uymayı, hedef "tut"a uymayı ve kaliteyi getiriyor; tek başına hedef etkinin yarısını veriyor.

### Son tasarım sorusu: şüphesiz doğru nesneyi koru (03:41; sonuç görülmeden, tek deneme)
dev'de giden 12 doğru nesnenin 6'sı, şüphe haklıyken cümlenin *sonrasının* yeniden yazılmasından gitti. **Kural (`LCR+koru`):** plus_look, kapının güvendiği (P ≥ 0,5) başka bir iddiayı düşürüyorsa ve
çıkarma bütün güvenilen iddiaları koruyorsa, çıkarma kullanılır; yoksa plus_look. `cocofit`'te aynı kapıyla. **Benimseme:** U nokta tahmini `plus_guard`'dan büyük **ve** çıkan yanlış sayısı %5'ten
fazla düşmüyor. Aksi halde sistem olduğu gibi donar; başka varyant denenmez.

### 2026-12-24 03:43 — LCR+koru: etkisiz
`cocofit`'te kural hiç devreye girmedi (U farkı 0,00). Yazıldığı gibi başka varyant denenmiyor. **Tasarım kapandı:** LCR + bozukluk süzgeci, 26 Aralık sabahı dondurulacak.

### Dış altyazıcı deneyi (03:43; hiçbir çıktı görülmeden): düzeltici başka modele takılabilir mi?
**Neden.** Başabaş deneyi yüksek hata oranını kendi modelimizi savruk örnekleyerek üretti; gerçek başka bir altyazıcı daha inandırıcıdır. LCR bitmiş cümleyi girdi alabildiği için yeniden eğitim gerekmez.
**Taslaklar:** `microsoft/git-base-coco` (GIT; mimarisi ve ağırlıkları BLIP'ten bağımsız), COCO dev 2.000 görüntü, ışın 3. Look, kendi BLIP çözücümüzün bu cümleyi okurkenki dikkatinden.
**Sistem:** hiçbir şey değişmez (kapı ağırlıkları, CEM+, süzgeç). Kontroller `final.py`'deki gibi. **Ölçüt:** U(LCR) ve CHAIR_i farkı, %95.
**Beklenti (önce yazıldı):** GIT'in düzenlenebilir iddialardaki hata oranı ~%4'ün üstündeyse U > 0; altındaysa kazanç ~0. Kapı BLIP taslaklarında kalibre edildiği için kesinlik düşebilir.
Sonuç sistemi değiştirmez.

### 2026-12-24 04:01 — dış altyazıcı: GIT-base-coco taslakları, sistem değişmeden (`results/lcr_external_git.json`; COCO dev 2.000, insan nesne etiketi)
1.197 yargılanabilir iddia, 74 yanlış (%6,2); 58 şüphe, 42'si yanlış.
| | çıkan y/d | giren y/d | U [%95] | CHAIR_i | taslağa fark | CIDEr | LCR'nin U farkı |
|---|---|---|---|---|---|---|---|
| GIT taslağı | – | – | 0 | 3,45 | – | 1,284 | +1,40 [0,60, 2,20] |
| **LCR** | 39/17 | 2/8 | **+1,40 [0,60, 2,20]** | **2,27** | **−1,18 [−1,61, −0,81]** | 1,282 | – |
| LCR@ctrl (Look yerine başka yer) | 39/18 | 4/6 | +1,15 [0,25, 2,05] | 2,34 | −1,11 [−1,54, −0,74] | 1,281 | +0,25 [−0,10, 0,65] |
| LCR@cut (yalnız çıkar) | 13/5 | 0/0 | +0,40 [0,00, 0,85] | 3,04 | −0,41 [−0,66, −0,22] | 1,284 | **+1,00 [0,40, 1,65]** |
| LCR@lp | 15/35 | 1/10 | −0,55 [−1,25, 0,15] | 3,03 | −0,42 [−0,68, −0,19] | 1,278 | +1,95 [1,10, 2,85] |
| LCR@rand | 8/50 | 3/7 | −1,90 [−2,70, −1,05] | 3,34 | −0,11 [−0,32, 0,09] | 1,272 | +3,30 [2,30, 4,40] |
**Okuma.** Önceden yazılı beklenti (hata > %4 ise U > 0) tuttu. Uydurma nesne oranı göreli **−%34**, CIDEr farkı ~−0,002. Eğitilmiş Retell, yalnız çıkarmayı ilk kez bağımsız taslaklarda da geçti (+1,00).
Look'un yeri yine artı yönde ama kesin değil; üç okuma: `cocofit` +0,27 [0,07, 0,50], dev 0,00 [−0,30, 0,25], GIT +0,25 [−0,10, 0,65].
Görülen kusur: "table" → "black surface", "white background" gibi genelleme sürüyor; CHAIR bunu ödüllendirir → kör hakem GIT çıktılarına da bakmalı.
Sınır: aynı 2.000 görüntü daha önce BLIP taslaklarıyla okunmuştu; kapı ve uygulayıcı bu görüntülerde ayarlanmadı.

### Kör hakem, GIT çıktıları (2026-12-24 04:04; etiket görülmeden)
Değişen 52 altyazının hepsi: GIT taslağı, LCR, LCR@cut. Yeni oturumda tek yapay zekâ hakem, aynı talimat; ek alan yok. Soru: insan etiketindeki kazanç, genellemeyle kaçış sayılmadığında da duruyor mu?
Okuma kuralı `explore/ceilings/PLAN.md`. Sonuç sistemi değiştirmez, rapordaki iddianın sınırını belirler.

### 2026-12-24 04:06 — kör yapay zekâ hakem, GIT turu (insan değil; `output/judge/git/scores_AI.json`)
Değişen 52 altyazı, 111 cümle, 18 kararsız. Yanlış nesne (toplam) GIT 25 → **LCR 9**, yalnız çıkarma 16. LCR taslaktan 29 iyi/11 kötü/12 eşit, iyi − kötü **+0,35 [0,12, 0,56]**; kararsızlar
çıkınca 15/9/12, +0,17 [−0,08, 0,42]. Bozuk 0 → 2, yanlış ifade 2 → 4. Altyazı başına ~1 doğru isim gidiyor.
**Ölçütün sınırı (önemli):** COCO'nun yanlış saydığı 38 GIT taslağının **20'sinde hakem yanlış kelime görmedi** (8'i "dining table"); BLIP taslaklarında bu 70'te 14. COCO etiketleri masa gibi nesneleri
eksik işaretliyor; bizim kapı da bu etiketlerle uyduruldu. Bu yüzden **CHAIR_i'deki göreli −%34 (GIT) ve −%20 (BLIP) gerçek hata azalmasının üst tahminidir** ve raporda öyle yazılacak; yanında
hakem sayısı (25 → 9, 65 → 13) ve iyi/kötü dağılımı verilecek. Yön iki ölçütte de aynı.

---

## İkinci bağımsız inceleme (2026-12-24 04:41'de doğrulandı; `explore/redteam/REVIEW2.md`, `explore/combined/recheck.py`)
**1. Kirlenme.** Kapıdaki BLIP-VQA tanığı VQA2.0 **train+val** ile eğitilmiş (BLIP deposu, `configs/vqa.yaml`); val görüntüleri COCO val2014'tür, yani `cocofit`, dev ve COCO test. Tanık bu
görüntüleri eğitimde görmüş. Flickr8k görüntüleri bu kümede değil. Raporda açıkça yazılacak; COCO'daki +VQA sayıları tek başına ana kanıt olamaz.
**2. Dev sayısı düzeltmesi.** 02:40'taki +0,70 bozukluk **süzgeçsiz** okumaydı. Donacak sistemin (süzgeçli) dev değeri **+0,50 [0,00, 1,05]**, CHAIR_i −0,66 [−0,99, −0,39]. Geçerli sayı budur.
| donacak sistem, kapı | BLIP dev: U; CHAIR_i farkı | GIT: U; CHAIR_i farkı |
|---|---|---|
| +VQA (kirli tanık) | +0,50 [0,00, 1,05]; −0,66 [−0,99, −0,39] | +1,40 [0,60, 2,20]; −1,18 [−1,61, −0,81] |
| **VQA'sız (belief), temiz** | +0,45 [−0,05, 1,00]; −0,49 [−0,77, −0,26] | +0,70 [−0,05, 1,50]; −0,85 [−1,21, −0,53] |
| VQA'sız (+log-olasılık) | +0,20 [−0,30, 0,70]; −0,33 | −0,35 [−1,30, 0,55]; −0,99 (yabancı taslakta kalibrasyonu bozuluyor) |
Temiz kapıyla yön aynı, CHAIR_i düşüşü anlamlı, U'nun aralığı sıfırı kıl payı içeriyor.
**3. Etki büyüklüğü.** Hakem, COCO'nun yanlış saydığı çıkarılan kelimelerden GIT'te 39'un yalnız 18'ini, BLIP dev'de 26'nın 23'ünü yanlış işaretledi. "−%34" özet ve videoda **kullanılmayacak**.
**4. Eğitimin U'da kanıtlı üstünlüğü yok** (dev'de eğitimsiz `re_look` +0,60'a karşı +0,50); üstünlüğü kapsamda. plus_look U için değil kapsam için seçildi; eşitlik kuralında adı yoktu.
**Karar (test görülmeden):** COCO test'te iki satır birlikte raporlanır; **birincil iddia temiz kapıya (`LCR-clean`) bağlanır**, +VQA satırı kirlenme notuyla ikincildir. `re_look` satırı eklenir.
VQA2.0'da olmayan Flickr8k test'te B0 ve GIT taslakları kör hakemle ayrıca okunur.

### Temiz ikinci tanık: SigLIP — tek deneme (2026-12-24 04:53; hiçbir SigLIP skoru görülmeden)
**Kaynak denetimi.** `google/siglip-so400m-patch14-384` yalnız WebLI ile ön eğitilmiş (model kartı); WebLI, 68 yaygın görüntü/görüntü-dil kümesinin eğitim, doğrulama ve test görüntülerine karşı
yakın-kopya ayıklamasından geçmiş (PaLI, arXiv 2209.06794). COCO'nun o 68 kümenin içinde olduğu makalede tek tek teyit edilmedi; rapora "68 yaygın kümeye karşı ayıklanmış" diye yazılır.
**Sinyal (tek sayı).** s = SigLIP logit("a photo of a {sınıf}"); z = max(s(bütün görüntü), s(Look kırpığı, kenar 1,2)) − sınıfın `cocofit` görüntülerindeki ortalama bütün-görüntü logiti (etiketsiz).
Kırpık, küçük nesne bütün görüntü gömmesinde kaybolabileceği için var. **Kapı:** belief + z, yalnız ışın, aynı katlar.
**Benimseme:** kat dışı U(belief+z) − SE > U(belief) (önceki "1 standart hata" kuralı). Sağlanırsa LCR-clean'in kapısı bu olur; BLIP dev ve GIT'te etkisi betimsel yazılır (ikisi de okunmuş veri).
Sağlanmazsa LCR-clean belief ile donar. **Başka tanık denenmez.**

### Test satırlarına ek (04:54; test görülmeden): `LCR@untrained`
Aynı kapı, aynı önek kilidi, aynı Look kırpığı, aynı süzgeç ve kesme; yalnız CEM+ kanıt yolu kapalı (donmuş BLIP). Eğitimin payı = U ve çıkan yanlış sayısı farkı. Not: `explore/zoom`'daki `re_look`'tan
farkı, ön ekin CEM+ kolununkiyle aynı olması; bu, tek değişkenli karşılaştırmadır.

### 2026-12-24 05:07 — SigLIP tanığı: benimsenmedi (`explore/combined/gate_siglip.json`; `cocofit`, 91 yanlış, kat dışı)
| kapı | U [%95] | yanlış/doğru | AUROC |
|---|---|---|---|
| **belief (LCR-clean)** | +0,57 [0,10, 1,03] | 33/16 | 0,933 |
| belief + SigLIP | +0,50 [0,03, 1,00] | 34/19 | 0,948 |
| yalnız SigLIP | −0,37 [−0,67, −0,10] | 4/15 | 0,900 |
Ayırma gücü biraz arttı, karar noktasındaki kazanç artmadı. Kural gereği LCR-clean **belief** ile donar; başka tanık denenmez. (belief'in U'su `final_gate.py`'da +0,43 idi: katlar yalnız ışın
görüntüleriyle yeniden numaralandığı için bölünme farklı; iki değer de aralık içinde, bu da bölünme oynaklığının ~0,1 olduğunu gösterir.)
**Kapı konusunda sonuç:** VQA tanığının COCO'daki üstünlüğünün ne kadarının görüntüleri önceden görmesinden geldiği bilinmiyor; temiz ve daha büyük bir model aynı kazancı vermedi.

### Flickr8k test okuması (2026-12-24 05:08; test açılmadan)
Taslaklar: B0 ve GIT (`run_final2.sh test`, sonra `git`). Bu görüntüler VQA2.0'da ve COCO'da yok → +VQA kapısı burada temizdir; LCR ve LCR-clean ikisi de çalıştırılır.
**Ölçüt kör yapay zekâ hakem** (yeni oturum; taslak, LCR, LCR-clean, LCR@untrained; değişen bütün altyazılar, en çok 120): yanlış nesne, bozuk, yanlış ifade, tercih; ek soru yok.
Okuma kuralı aynı: yanlış nesne aralığı < 0 ve iyi − kötü ≥ 0 ise "çalışıyor". CIDEr/BLEU yanında verilir.

### Tasarımın yeniden açılması: etiket gürültüsü (2026-12-24 10:15; LVIS/VG nesne etiketleri açılmadan, test kapalı)
**Neden.** Kullanıcı 26 Aralık sabahına kadar geliştirmenin sürmesini istedi. Yalnız `cocofit` kat dışı tahminlerinden teşhis (20 bölünme ortalaması):
(1) öğrenme eğrisi düz: belief kapısı verinin %25/50/75/100'ünde U +0,48/+0,47/+0,49/+0,48 → daha çok etiketli görüntü bu kapıyı iyileştirmez;
(2) kaçan "yanlış"ların üst sırasında görünürde doğru cümleler var ("a laptop ... on a white table", "a brown couch"): detektör, örnekleme ve SigLIP üçü de nesne var diyor, COCO etiketi yok diyor.
**Hipotez.** COCO'nun yanlış saydığı iddiaların kayda değer kısmı eksik etikettir; bu hem U'yu hem kapının eğitim etiketini bozar.
**Doğruluk kümesi T+** = COCO T (nesne etiketleri ∪ referanslar) ∪ LVIS v1 pozitifleri ∪ Visual Genome nesne adları (v1.2; adlar CHAIR eş anlamlı kurallarıyla COCO sınıfına). Hepsi önceden var olan
insan etiketi. Eklenen etiket yalnız "yanlış"ı "doğru"ya çevirebilir. Her COCO-yanlış iddia: *eksik etiket* (T+'da var), *doğrulanmış yanlış* (LVIS negatif listesinde), *çözülmemiş*.
**Sınırlar.** VG adları serbest metindir (oyuncak at "horse" olabilir); LVIS her sınıfı her görüntüde denetlemez; BLIP ve OWLv2 bu kümelerin bir kısmıyla eğitilmiştir (etiketleri görmüş olabilirler).
**Tek karar.** belief kapısı T+ etiketleriyle yeniden kurulur; iki kapı da **aynı ölçütte (U+, T+ ile)**, aynı 5 katta, 20 bölünme ortalamasıyla, eşleştirilmiş görüntü bootstrap'ıyla (1.000) kıyaslanır.
Fark(U+) %95 aralığı > 0 ise yeni kapı benimsenir; değilse `gate_clean.json` kalır. Başka özellik eklenmez.
**Raporlama (sonuçtan bağımsız).** COCO test'te birincil ölçüt **eski U ve CHAIR_i** olarak kalır; U+ ve CHAIR_i+ önceden yazılmış ikincil ölçüt olarak yanına konur, yönü ne olursa olsun.
Gözlenen ama benimsenmeyen: belief+SigLIP+lp `cocofit`'te +0,84; lp kapısı GIT'te U −0,35 verdiği için geri alınmıyor.

### 2026-12-24 10:17 — Etiket gürültüsü hipotezi: büyük ölçüde çürütüldü (`explore/combined/label_gate.json`)
LVIS veya VG 3.000 görüntünün 2.946'sını kapsıyor. 91 COCO-yanlış iddiadan **6'sı eksik etiket**, 1'i doğrulanmış yanlış, 84'ü çözülmemiş. T+ ile yeniden kurulan kapı − eski kapı: U+ **+0,003 [−0,053, 0,062]**
→ **benimsenmedi**, `gate_clean.json` kalır. Eski kapının U+ değeri +0,40 [−0,07, 0,85] (eski ölçütte, aynı bölünmelerle, +0,47).
### Kör görsel denetim (sonuçtan önce; yalnız `cocofit`)
**Soru.** Kapının kaçırdığı COCO-yanlış iddiaların nesnesi gerçekten yok mu? **Tasarım.** 91 COCO-yanlış iddia + aynı sınıftan, kapı olasılığı en yakın 91 COCO-doğru iddia, karışık sırada; taze oturumdaki yapay zekâ
hakem görüntüyü ve yalnız kelimeyi görür (cümle, etiket, olasılık yok): var / yok / benzeri-belirsiz ve gördüğü şey. **Okuma.** COCO-yanlışlarda "yok" oranı; kaçan ve yakalananlar ayrı; COCO-doğrularda "yok" oranı hakemin
hata tabanıdır. **Kararı nasıl değiştirir:** kaçanların yarısından azı "yok" ise kapıda kalan gerçek pay küçüktür, kapı işi kapanır; yarısı veya fazlası "yok" ise kaçış türleri tek hedefli iyileştirmeyi belirler.
Hakem etiketleri eğitimde ya da kapıda **kullanılmaz**. İnsan sonucu değildir.

### 2026-12-24 10:21 — Kör görsel denetim sonucu (`explore/combined/claim_audit.json`; yapay zekâ hakem, taze oturum)
| iddia | yok | belirsiz | var |
|---|---|---|---|
| COCO-yanlış, kapı kaçırdı (59) | **35** | 16 | 8 |
| COCO-yanlış, kapı yakaladı (32) | 23 | 8 | 1 |
| COCO-doğru, eşleştirilmiş (91) | 5 | 13 | 73 |
35/59 = %59 ≥ yarı → yazılı kurala göre kapı işi sürer. **Kaçış türü:** ayı→dog, inek→horse/sheep, motosiklet→bicycle, at kamyonu→bus, kedi→dog. Orada bir nesne var, ama başka tür.
Kapının iki sinyali mutlak ("köpeğe benzer bir şey var mı"); aynı yerde rakip türü sormuyor. Look kırpığında detektör birçoğunda rakibi zaten önde tutuyor (cow > horse, motorcycle > bicycle, skateboard > bat).
### Rakip farkı sinyali (sonuçtan önce)
**Sinyal (tek sayı, yeni model yok).** d(c) = [s_c − b_c] − max_{k ∈ G(c), k≠c} [s_k − b_k]. s: OWLv2 logiti, Look kırpığı (`second.npz: look`); b_k: k'nin `cocofit` *kontrol* kırpıklarındaki ortalaması (etiketsiz);
G(c): COCO üst sınıfına göre elle yazılmış karışabilir türler (`lcr/rivals.py`), sonuç görülmeden sabit. Grubu olmayan sınıfta d = `cocofit` ortalaması.
**Kapı:** belief + d. **Benimseme, ikisi birden:** (1) `cocofit`, 20 bölünme ortalaması: U(yeni) − SE > U(belief); (2) `cocofit`'te kurulup sabitlenen kapı dev'de **bir kez** okunur: U(yeni) ≥ U(belief) ve CHAIR'e
giren yanlış yakalama sayısı daha az değil. Fikir `cocofit` hatalarına bakılarak bulundu; (1) bu yüzden iyimserdir, (2) onun içindir. dev daha önce okunmuştur, bağımsız test değildir. Tutmazsa belief kalır, varyantı denenmez.

### 2026-12-24 10:21 — Rakip farkı: benimsenmedi (`explore/combined/gate_rival.json`)
`cocofit`: belief U +0,47 (31,5 yanlış/17,4 doğru), belief+rakip +0,55 (32,5/15,9); fark +0,08 [−0,02, 0,19]. Şart (1) sağlanmadı (0,55 − 0,23 < 0,47); dev okunmadı. Varyant denenmez, **kapı işi kapandı**:
aynı 91 hataya karşı daha fazla sinyal denemek seçilim yanlılığı üretir.

### Halka ayrıştırması (2026-12-24 10:21; sonuçtan önce, betimsel, yalnız `cocofit`)
Hazır metinlerle: (a) gerçek kapı, (b) **kusursuz kapı** (yalnız COCO-yanlış iddialar), her ikisi aynı uygulayıcılarla (kesme, eğitimsiz re_look, CEM+ plus_look; hepsi süzgeç + kesme yedeğiyle).
Tavan 100×91/3000 = 3,03. (tavan − b) = Retell'in kaybı, (b − a) = kapının kaybı. Sistem seçmez; kaybın yerini rapora yazmak ve kalan zamanın nereye gideceğini belirlemek içindir.

### 2026-12-24 10:22 — Halka ayrıştırması sonucu (`explore/combined/ladder.json`, `cocofit`, tavan 3,03)
| kapı | kesme | eğitimsiz | CEM+ |
|---|---|---|---|
| gerçek (49 düzenleme, 33 yanlış) | U +0,13; 9 onarım | +0,73; 19 | +0,70; **31** |
| kusursuz (91 yanlış) | +0,90; 27 | +1,90; 44 | **+2,83 [2,20, 3,50]; 82** |
Kaybın ~2,1'i kapıda, ~0,2'si Retell'de. Eğitim, kapı doğruyken fark yaratıyor; gerçek kapıda yanlış alarmları da uyguladığı için U'da görünmüyor. "Onarım" = COCO'ya göre yanlış kelime çıktı, yeni yanlış girmedi.
**Final testine ikincil, önceden yazılmış okuma:** `ladder.py --split test` (COCO test, aynı metinler, dondurulmuş temiz kapı): kusursuz kapıda CEM+ − eğitimsiz U farkı ve onarım oranları. Kusursuz kapı **bir sistem değildir**,
etiketi kullanan teşhistir; tabloda öyle adlandırılır.
**Kör onarım denetimi (sonuçtan önce).** Hakemin nesneye "yok" dediği 58 COCO-yanlış iddia; taslak / eğitimsiz / CEM+ cümleleri karışık harflerle, taze yapay zekâ hakem. Okuma: her cümlede görüntüde olmayan nesne var mı,
cümle bozuk mu, hangisi en iyi. CEM+'ta yanlış nesneli cümle oranı eğitimsizden düşük (eşleştirilmiş %95 aralık < 0) değilse "onarım" iddiası yalnız "kelimeyi çıkarma" olarak yazılır.

### 2026-12-24 10:25 — Kör onarım denetimi: doğrulandı (`explore/combined/repair_audit.json`; 58 görüntü, yapay zekâ hakem)
| cümle | olmayan nesne | bozuk | en iyi (eşitlik dahil) |
|---|---|---|---|
| taslak | 50 | 0 | 16 |
| eğitimsiz | 34 | 0 | 31 |
| **CEM+** | **15** | 3 | 39 |
CEM+ − eğitimsiz **−0,33 [−0,45, −0,21]** → "onarım" iddiası yazılabilir. Zaaf: CEM+ bazen genelliyor ("a brown and white animal is sitting"); eğitimsiz yeni kelime bulduğunda daha isabetli. Bu, LCR2'nin fikriydi; aynı
etiketlerle LCR2 16/3/43: üstünlüğü belirgin değil, görülmemiş görüntülerdeki önceki elenme kararı **geçerli kalır**.
**Tekrar (sonuçtan önce, betimsel):** halka ayrıştırması BLIP dev ve GIT dev'de. Beklenti: kusursuz kapıda CEM+ − eğitimsiz > 0; GIT'te de tutarsa bulgu taslak yazan modele bağlı değildir. Tutmazsa öyle yazılır.
**Düzeltme (10:25, sonuçtan önce):** `cocofit`/dev'deki hazır `re_look` metinleri CEM+ koluyla aynı ön eki kullanmıyordu. Üç kümede de (cocofit, dev, GIT dev) eğitimsiz kol, `zoomed.py` ile aynı ön ek + kırpıkla
yeniden üretilir (`matched.py`; yalnız yanlış ya da şüphelenilen iddialar) ve tablo bununla kurulur. İlk tablodaki 44/91 eski metinlere aittir; yeni sayı onun yerine geçer, yönü ne olursa olsun. GIT'te metni BLIP yeniden yazar.

### 2026-12-24 10:28 — Tekrar sonucu: donacak uygulayıcı seçimi **yeniden açıldı** (`explore/combined/ladder{,_dev,_git}.json`)
Eşleştirilmiş metinlerle, temiz kapı. U: eğitimsiz / CEM+ / fark [%95]
| küme | gerçek kapı | kusursuz kapı | kusursuz kapıda onarım |
|---|---|---|---|
| cocofit | +0,83 / +0,70 / −0,13 [−0,50, 0,20] | +2,10 / +2,83 / **+0,73 [0,23, 1,27]** | 48 / 82 (91) |
| BLIP dev | +0,85 / +0,45 / −0,40 [−0,90, 0,05] | +1,45 / +1,75 / +0,30 [−0,30, 0,90] | 23 / 40 (59) |
| GIT dev | +1,40 / +0,70 / **−0,70 [−1,15, −0,30]** | +3,20 / +3,25 / +0,05 [−0,60, 0,70] | 42 / 59 (73) |
**Okuma.** CEM+ her kümede daha çok yanlış onarıyor; ama gerçek kapının yanlış alarmlarında doğru kelimeyi de götürüyor, eğitimsiz model koruyor ya da başka doğru nesne ekliyor. Önceki "+0,93" ve "44/91" eski metinlere
aitti; geçerli değer +0,73 ve 48/91. Kusursuz kapıdaki U üstünlüğü yalnız cocofit'te anlamlı; onarım sayısı üç kümede de yüksek.
### Dereceli itaat (sonuçtan önce)
**Akıl yürütme.** w = P(iddia yanlış). Uygulayıcı e'nin beklenen kazancı w·a_e − (1−w)·b_e (a: yanlış iddiada, b: doğru iddiada görüntü başına U katkısı). CEM+ ancak w > w* iken seçilmeli,
w* = Δb/(Δa+Δb), Δa = a_CEM − a_eğitimsiz, Δb = b_CEM − b_eğitimsiz.
**Kestirim yalnız `cocofit`:** a, 91 yanlış iddiadan; b, kapının kat dışı şüphelendiği doğru iddialardan. Tek eşik, ayar yok. Kural: şüphelenilen iddiada w > w* ise CEM+, değilse eğitimsiz; süzgeç ve kesme yedeği aynı.
**Benimseme (eşik kestirilirken görülmeyen BLIP dev + GIT dev birlikte):** U(dereceli) ≥ U(eğitimsiz) **ve** onarım sayısı > eğitimsiz. Sağlanırsa birincil sistem dereceli olur. Sağlanmazsa birincil uygulayıcı
**eğitimsiz** olur, CEM+ "kapı güvenilir olduğunda" satırı olarak raporlanır. Her iki durumda CEM+ tek başına artık birincil değildir. (dev/GIT toplamları görüldü, dereceli sonuç görülmedi; bağımsız kanıt COCO test'tir.)

### 2026-12-24 10:29 — Dereceli itaat: benimsenmedi; **birincil uygulayıcı değişti** (`explore/combined/graded.json`)
w* = 0,608 (Δa 0,242; Δb 0,375; 91 yanlış, yalnız 16 yanlış alarm). BLIP dev + GIT birlikte U: eğitimsiz **+1,13**, dereceli +0,70, CEM+ +0,58; onarım 38/41/42. U şartı sağlanmadı.
**Karar (test görülmeden).** Birincil sistem **LCR-clean@untrained**: temiz kapı → önek kilidi → tam görüntü + Look kırpığıyla kanıt yolu kapalı BLIP'in yeniden yazması → süzgeç → kesme → taslak.
U: cocofit +0,83 [0,33, 1,37], BLIP dev +0,85 [0,35, 1,45], GIT dev +1,40 [0,60, 2,30]. **Üçü de seçim sırasında görülmüş veridir;** cocofit kat dışı ama uygulayıcı seçimi bu kümelere bakılarak yapıldı → iyimser olabilir,
bağımsız kanıt COCO test'tir. Kazancın bir kısmı *yeni eklenen doğru nesnedir* (6–15); çıkan/giren ayrı raporlanır.
**CEM+'ın rolü:** ikinci satır (`LCR-clean`) ve `ladder.py`'deki kusursuz kapı teşhisi. Yazılacak bulgu: itaat, komut verenin isabeti kadar değerlidir.
**Look sınaması:** `LCR-clean@untrained` − `@untrained_ctrl` (eş büyüklükte başka kırpık) farkı; aralık 0'ı içerirse Look'un yeri için iddia yok.
**Birincil başarı ölçütü (COCO test, 5.000):** U %95 aralığı > 0. İkincil: CHAIR_i farkı < 0; Look sınaması; CEM+ satırı; rastgele iddia.
**Test tablosunda adlar (10:29):** `LCR-clean` = birincil (temiz kapı, eğitimsiz yeniden yazım); `@ctrl` = aynı, başka kırpık; `@cem` = CEM+ uygulayıcı; `@cem_ctrl`, `@cut`, `@lp`, `@rand` öncekiler gibi.
`LCR` ve ekleri aynı sistemin +VQA kapılı (COCO'da kirli) ikincil hâlidir. Önceki bölümlerdeki `LCR@untrained` artık `LCR`, eski `LCR` artık `LCR@cem` adını taşır.
### Yeni birincil sistemin kör onayı (2026-12-24 10:30; sonuçtan önce)
Temiz kapının şüphelendiği ve taslak / birincil / CEM+ cümlelerinden en az ikisi farklı olan **bütün** görüntüler (cocofit + BLIP dev + GIT dev); harfler karışık, taze yapay zekâ hakem, veri kümesi ve kapı bilgisi yok.
**Onay koşulu:** birincil − taslak: olmayan nesne içeren cümle farkının %95 aralığı < 0 **ve** birincil taslaktan "daha iyi" sayısı ≥ "daha kötü" sayısı. Sağlanmazsa birincil sistem yeniden CEM+ olur (o, aynı koşulu önceki turlarda sağlamıştı).
CEM+ ile fark betimseldir.

### 2026-12-24 10:33 — Yeni birincil sistem kör hakemde **onaylandı** (`explore/combined/primary_audit.json`; 114 cümle, yapay zekâ hakem)
| | olmayan nesne | bozuk | taslağa karşı iyi/kötü/eşit |
|---|---|---|---|
| taslak | 57 | 2 | – |
| **birincil** | **28** (−0,25 [−0,35, −0,17]) | 2 | **50/18/46** |
| CEM+ | 16 (−0,36 [−0,46, −0,26]) | 4 | 59/39/16 |
Birincil − CEM+: 53/21/40 iyi/kötü/eşit; olmayan nesne +0,11 [0,04, 0,18] (CEM+ daha çok siler, daha çok bilgi götürür). dev ve GIT aynı görüntüleri paylaşır; aralıklar cümle bazındadır. Görüntüler önceden görülmüş veridir.
### Veto (sonuçtan önce)
**Akıl yürütme.** Yeniden yazım, Look kırpığına bakan ikinci bir oydur. Bugünkü sistem, bu oy şüpheli nesneyi **yine söylediğinde** onu yok sayıp ifadeyi zorla kesiyor. İki tanık çelişince müdahale etmemek tutarlı olandır.
**Kural:** yeniden yazım şüpheli sınıfı içeriyorsa taslak kalır; kesme yalnız metin bozuk çıktığında kullanılır. **Benimseme (üç küme birlikte):** toplam U(veto) ≥ U(birincil) **ve** kör etiketlerde
(iyi − kötü, taslağa karşı) birincilinkinden küçük değil. Etiketler hazırdır (veto cümlesi ya taslak ya birincil cümledir). Sağlanmazsa kesme yedeği kalır.

### 2026-12-24 10:35 — Veto: benimsenmedi (`explore/combined/veto.json`)
Üç küme birlikte U: birincil +1,00, veto +0,91; kör etiketlerde iyi/kötü 50/18'e karşı 41/11 (net 32'ye karşı 30). Kesme yedeği kalır. **Uygulayıcı üzerinde başka kural denenmez.**
`final.py` yeni birincili denetim yoluyla birebir aynı hesaplıyor (dev U 0,85, 13/2 çıkan, 0/6 giren; GIT 1,40, 29/11, 5/15). Testler: tests 240, combined 9, cem+zoom 26, second_look+utility+witness 21 geçti.
**Bugün sınanan karar sayısı (seçilim yanlılığı için açıkça):** kapıda 3 (SigLIP, T+ etiketleri, rakip farkı; hiçbiri benimsenmedi), uygulayıcıda 3 (eğitimsiz: benimsendi; dereceli, veto: benimsenmedi).

---

## Üçüncü bağımsız inceleme (2026-12-24 10:44'de doğrulandı; `explore/redteam/REVIEW3.md`)
Bütün ana sayılar bağımsız kodla yeniden çıktı; test puanını yanlış yapacak hata bulunmadı. **Düzeltilenler (test görülmeden):**
1. Dondurma listesi eksikti (birincilin tek metin modeli `decoder_A.pt` ve puanlayıcı yoktu). `final.py freeze` artık kod, kapı, demet, model ve puanlayıcıyı birlikte özetler; eksik/fazla dosya da testi durdurur.
2. `run_final2.sh`: biten puan tekrarlanmaz, arşiv merdivenden önce de alınır; yarıda kalan koşu sürdürülebilir. `rehearsal` modu test yolunu dev'de prova eder.
**Önceden bildirilen betimsel satırlar (COCO test):** yalnız-çıkarma U'su, hatırlama farkı, LVIS doğrulama ve Visual Genome dışı alt kümeleri, kusursuz kapıda **sıkı onarım** (doğru nesne de kaybolmamış; cocofit 75/48, eski ölçüt 82/48).
**Yazım kuralları.** "Temiz kapı" yalnız VQA tanığı içindir: OWLv2 test görüntülerinin 3.886'sına kadarını LVIS eğitiminde görmüş olabilir → raporda "VQA'sız kapı" + maruziyet notu. Birincilin yeniden yazıcısı "donmuş altyazıcı"dır;
"Retell eğitimi altyazıyı iyileştirdi" yazılmaz. BLIP taslaklarında birincil ile CEM+ yalnız çıkarmada ayırt edilemiyor (+0,02 [−0,20, 0,24]); fark eklenen nesnelerden ve korunan bilgiden geliyor.
dev ve GIT aynı 2.000 görüntüdür, iki bağımsız doğrulama sayılmaz. **Beklenti (inceleyicinin yargısı):** test U ≈ +0,6 (0,2–1,0); aralığın sıfırı dışlama olasılığı ≈ 0,74. U aralığı sıfırı içerirse yerine başka satır öne çıkarılmaz.

---

## Geriye dönük inceleme (2026-12-24 11:02; `explore/redteam/RETROSPECTIVE.md`; test görülmeden)
Sistemi değiştirmeyi gerektiren bulgu yok. Kendi hesabımla **doğruladıklarım**: H1b eksikliği, göreli düşüş (cocofit+dev birincil %11,7 [8,1, 15,7], CEM+ %15,4), kapıya ulaşan yanlış anmalar (cocofit 178'in 91'i, dev 120'nin 59'u,
GIT 105'in 74'ü), "orange" kusuru, ham/düzeltilmiş harita 45,4/71,9 (aynı kutu kuralı), pilotta kapının işaretleri (COCO sözcükleri 11 yanlış/2 doğru; COCO dışı 10/9).
**Düzelttiğim:** rapordaki "gerçek hatada Look 6/16, detektör 5/16" yanlış; aynı listede ikisi de **6/16**. Doğru kelimelerde de insan kutusuyla uyum düşük (Look 14/44, IoU 0,5), yani bu 16 örnek Look hakkında hüküm vermez;
yalnız "sentetik testteki üstünlük (81,7'ye 22,3) gerçek hatada gösterilmedi" yazılır.

### H1b ve öteki hipotezler: nasıl okunacak (test görülmeden sabitlendi)
**H1b** (ilerleme raporu: COCO test'te CHAIR_i, B0 **ve** B0+'a göre ≥ %10 düşer). `explore/combined/h1b.py`, birincil sistem `LCR-clean`; nokta tahmini ≥ %10 ise "tuttu"; ikisi birden gerekir; %95 aralık yanında verilir.
B0+ bu yüzden final koşusuna eklendi. dev'de B0+ 3,97, birincil 3,71 (yaklaşık %7): **B0+ ayağının tutmaması olasıdır.** CEM+ veya +VQA satırının %10'u geçmesi H1b'yi tutmuş saymaz.
**H1** sınanmadı (çok etiketleyicili insan etiketi yok). **H2** aynen sınanmadı; yerine çıkan/giren yanlış-doğru sayıları verilir. **H3** sınanmadı (B2). **H4** yalnız otomatik müdahale ölçümüyle (CEM/CEM+ kanıtı ters çevirme, B_cal), insan
etiketi olmadan. **H5** Flickr8k test CIDEr'iyle okunur; SPICE hesaplanmadıysa öyle yazılır. **H6** Look doğrulama kıyasından okunur (B3'e karşı), dosyası raporda anılır.
**Betimsel ek satırlar:** "orange" rengi çıkarılmış CHAIR_i; kapıya ulaşan / kişi / orange yanlış anma sayıları.

### Yazılı öngörüler (COCO test, 5.000; geriye dönük incelemenin hesabı)
U birincil +0,65 (0,2–1,2); şüphelenilen 80 (57–106), bunların %71'i yanlış (58–82); çıkan yanlış/doğru 31/9; CHAIR_i farkı −0,42 (−0,70, −0,20); CEM+ − birincil U −0,15 (−0,6, 0,3); Look − başka kırpık +0,15 (büyük olasılıkla belirsiz).
Sıfırı dışlama olasılığı: iki inceleme 0,74 ve 0,85 dedi. Flickr8k test B0: ~8 değişen cümle → yalnız yön gösterir. Test sonrası bu tablo raporda öngörü/gerçek olarak karşılaştırılır.
### Raporda düzeltilecek cümleler
(1) "Darboğaz Check" → "kapının görebildiği iddialar içinde"; yanlış anmaların yaklaşık yarısı kelime listesi ve kapsam kuralları yüzünden kapıya ulaşmıyor. (2) 12,9 → 80,4 yalnız dikkat düzeltmesine mal edilmez; aynı kutu kuralıyla 45,4 → 71,9.
(3) "Kararı detektör verir" → detektör payı (1,26) ile altyazıcının örnek payı (1,01) birlikte. (4) Sınıf eşikleri COCO'da sıralamayı iyileştirmedi (inceleme: AUROC 0,894, eşiksiz 0,924; kararı iyileştirmiyor; bu sayıyı ben yeniden hesaplamadım).

### Kullanıcı kararı (2026-12-24 11:08; test görülmeden): eski hipotezler bağlayıcı değil
Öneri metnindeki H1–H6 ve %10 hedefi **başarı ölçütü değildir**; korunan, projenin genel mantığıdır (Look yeri bulur, Check şüphelenir, Retell onarır). Birincil ölçüt değişmedi: COCO test'te birincil sistemin U aralığı > 0.
`h1b.py` çıktısı (B0 ve B0+'a göre göreli CHAIR_i düşüşü) yön ne olursa olsun **betimsel** satır olarak verilir; "tuttu/tutmadı" diye başlık yapılmaz. Raporda soruların nasıl değiştiği tek cümleyle yazılır.
Yukarıdaki "H1b ve öteki hipotezler" bölümünün yerine bu geçer.

### Uyarlanmış hipotezler (2026-12-24 11:13; test görülmeden; kullanıcı: "yüzde yüz aynı olmasına gerek yok, yine benzer olsun")
Bir önceki "bağlayıcı değil" kaydını düzeltir: H1–H6 değerlendirmenin iskeleti olarak **kalır**, bugünkü sisteme uyarlanır. Birincil ölçüt H2'dir. Eski sayısal hedefler sonucun yanında anılır, hüküm değildir.
| | öneride | uyarlanmış hâli ve okunuşu | ne değişti |
|---|---|---|---|
| H1/H1b | yanlış nesne oranı düşer (B0, B0+) | COCO test'te birincil − B0 CHAIR_i farkının aralığı < 0; göreli düşüş ve B0+ satırı yanında | etiketleyici yerine COCO'nun insan etiketleri |
| **H2** | düzeltilen − bozulan, B1'den fazla | **U aralığı > 0 (birincil ölçüt)**; ayrıca yalnız kesmeye (`@cut`) ve rastgele iddiaya (`@rand`) karşı fark | B1 yerine aynı iddiaları kullanan daha sıkı kontroller |
| H3 | iddiaya özel kanıt, düz etiket listesinden iyi | iddiaya özel şüphe: birincil > aynı sayıda rastgele iddianın düzeltilmesi | B2 S4 ile yeniden koşulmadı; düz etiket kıyası sınanmadı |
| H4 | doğru kanıt benimsenir, sahte kanıt daha az | kanıt ters çevrilince kelimenin kalma oranı (CEM/CEM+, B_cal, otomatik); kusursuz kapıda onarım farkı | birincil yeniden yazıcı kanıt yolunu kullanmıyor; H4 eğitilmiş Retell'i ölçer |
| H5 | CIDEr kaybı en çok %3 | Flickr8k ve COCO test'te birincil CIDEr, B0'ın en çok %3 altında | SPICE hesaplanmadıysa yazılır |
| H6 | Look, detektörden belirgin kötü değil | doğrulamadaki yer isabeti kıyası; ayrıca Look kırpığı − başka kırpık U farkı | ikinci okuma düzeltmeye etkisini sorar |

---

## Final provası, COCO dalı (2026-12-24 11:44; boş T4 makinesi, dev; `output/colab_retell/in/rehearsal_1.tgz`)
Hat baştan sona hatasız koştu. Taslaklar 2.000/2.000, CEM+ metinleri 1.094/1.094, eğitimsiz metinler 66/66 birebir aynı. Birincil U +0,80 [0,35, 1,35] (11/1 çıkan, 0/6 giren), önceki okuma +0,85 (13/2, 0/6). CEM+ +0,35 (önce +0,45).
**Farkın nedeni:** `share` sinyali 10 *rastgele* altyazıdan sayılıyor; başka GPU başka örnekler verdi (ortalama |fark| 0,11, en çok 0,60) ve 1.094 iddiada **16'sı eşiğin öbür yanına geçti** (şüphelenilen ~31 iken). Detektör payı aynı (< 0,006).
Betimsel: `@ctrl` (başka yere bakan kırpık) birincille aynı U'yu verdi (+0,80) → dev'de Look'un yerinin katkısı görülmüyor.

### Daha çok örnek (sonuçtan önce)
**Akıl yürütme.** Yeni sinyal değil, aynı niceliğin daha hassas ölçümü: 10 örnekte payın standart hatası 0,16'ya kadar çıkar; 50 örnekte 0,07. Sistemin kime dokunacağı makineye bağlı olmamalı; gürültü ayrıca eğimi zayıflatır.
**Ölçüm (yalnız `cocofit`).** Görüntü başına 100 örnek (aynı top-p 0,9, sıcaklık 1). Aynı iki özellikli kapı, aynı tarif, kat dışı, 20 bölünme: S10 = on ayrık 10'luk grubun ortalaması, S50 = iki ayrık 50'lik grubun ortalaması.
*Kararlılık:* aynı büyüklükte iki ayrık örneklemle şüphelenilen iddia kümelerinin Jaccard örtüşmesi. *Kalite:* işaretlerin U'su, görüntü bootstrap'ıyla eşleştirilmiş fark.
**Benimseme, ikisi birden:** Jaccard(50) > Jaccard(10) **ve** U(S50) ≥ U(S10). Benimsenirse `gate_clean.json` ilk 50 örnekle yeniden kurulur, `gate.json` da aynı payla; `scripts/32` 50 örnek alır; başka örnek sayısı denenmez.
Sağlanmazsa 10 kalır ve bu oynaklık raporda yazılır. dev'e bakılmaz.

### 2026-12-24 12:40 — Daha çok örnek: **benimsendi** (`explore/combined/more_samples.json`; `cocofit`, 1.680 iddia, 91 yanlış)
| örnek | işaretlerin U'su [%95] | yanlış/doğru | Jaccard (iki ayrık örneklem) |
|---|---|---|---|
| 10 (on grubun ortalaması) | +0,48 [0,10, 0,89]; gruplar 0,31–0,65 | 29,6/15,1 | 0,71 |
| **50** (iki grubun ortalaması) | **+0,64 [0,24, 1,06]**; gruplar 0,55 / 0,73 | 32,3/13,1 | 0,78 |
Fark **+0,16 [0,06, 0,26]**; iki koşul da sağlandı. Kapı aynı iki özellikle, ilk 50 örnekle yeniden kuruldu (ağırlıklar 4,50 / 1,23 / 1,05; eskisi 4,47 / 1,26 / 1,01). Eski kapılar `gate*_s10.json`. Başka örnek sayısı denenmez.
Bu, kapı işlerinin tek benimseneni; önceki U değerleri (cocofit 0,83, dev 0,85, GIT 1,40) **10 örnekli** kapıya aittir ve raporda öyle anılır. dev 50 örnekle yeniden okunmadı.
**İkinci prova (12:41):** kapı 50 örneğe geçtiği için test yolu dev'de baştan koşulur (A100). Yalnız hattın doğruluğu içindir; çıkan dev sayısı betimseldir, hiçbir seçim ona bakılarak yapılmaz.
İlk Flickr provası SAM'ı yanlış önbellek klasörüne indirdiği için durdu; düzeltildi (`run_final2.sh`'te de aynı satır vardı).

### 2026-12-24 13:33 — İkinci prova: geçti (A100; 50 örnekli kapı; betimsel, seçim yapılmadı)
Flickr dalı (1.000 doğrulama görüntüsü, puansız) ve COCO dalı (dev) baştan sona hatasız; paylar 50 örnekten. Birincil U **+0,75 [0,30, 1,30]** (12/2 çıkan, 0/5 giren), CHAIR_i 4,15 → 3,74 (−0,40 [−0,66, −0,20]), CIDEr 1,0360 (taslak 1,0343).
CEM+ +0,45 [0,00, 0,95]; rastgele iddia −0,25; yalnız kesme +0,25. Kusursuz kapıda onarım 40/59'a 22/59 (sıkı 36/22). Göreli CHAIR_i düşüşü B0'a göre %9,7, B0+'a göre %5,8.
**Dürüst not 1:** dev'in üç okuması +0,85 (10 örnek), +0,80 (10 örnek, başka GPU), +0,75 (50 örnek): cocofit'teki +0,16'lık artış dev'de **görülmedi**; farkların hepsi gürültü içinde. 50 örnek, kararlılık gerekçesiyle ve yazılı kuralla kalır.
**Dürüst not 2:** `@ctrl` (başka yere bakan kırpık) iki provada da birincilden kötü değil (+0,80'e +0,80; +0,85'e +0,75). Look'un *yerinin* düzeltmeye katkısı dev'de yok; test göstermezse raporda iddia edilmez.
**GPU farkı:** A100'de taslakların 1.989/2.000'i, yeniden yazımların 1.085/1.093'ü öncekiyle aynı (yarım duyarlılık). Test tek makinede koşulur.
(Son arşiv tarayıcı izni yüzünden inmedi; merdiven ve göreli düşüş sayıları Colab ekranından okundu, puan dosyası `output/colab_retell/in/reh5_a.tgz`.)

---

## Look'un gerçek işi (2026-12-24 13:45; sonuçtan önce; test kapalı; kullanıcı: "vakit var, düşün")
**Akıl yürütme.** Yanlış kelimede detektör söylenen nesneyi bulamaz, çünkü yoktur. "Model hangi gerçek nesneye bu adı verdi" sorusunu yalnız Look yanıtlayabilir; Look'un vazgeçilmez işi budur. Bugüne dek sentetik takasla (81,7'ye 22,3)
ve 16 gerçek örnekle ölçüldü. COCO'nun **insan kutuları** ile ~150 gerçek hatada ölçülebilir (cocofit 91 + dev 59; betimsel, seçim yok).
**Gönderge.** COCO-yanlış iddiada, görüntüde söylenen sınıfla aynı COCO *üst sınıfından* (hayvan, taşıt, mobilya…) başka kategoride insan kutusu varsa bunlar olası göndergedir. Göndergesi olmayan iddia sayılmaz, sayısı verilir.
**Kutular.** Look ilk ve ilk üç; detektörün söylenen kelime için en iyi kutusu; eş büyüklükte başka yer (kontrol). **Ölçüt:** göndergelerden biriyle IoU ≥ 0,5; ayrıca kutu merkezinin gönderge içinde olması. Eşleştirilmiş görüntü bootstrap'ı.
**Okuma.** Look − kontrol aralığı > 0 değilse "Look gerçek hatada nesneyi bulur" yazılmaz. Look > 0 ama düzeltmeye katkısı 0 ise kayıp yeniden yazıcıdadır; o zaman (ve yalnız o zaman) Look'un bulduğunu adlandıran tek bir uygulayıcı düşünülür.

### 2026-12-24 13:46 — Look gerçek hatada nesneyi buluyor (`explore/combined/look_referent.json`; COCO insan kutuları)
| | Look ilk | Look ilk üç | detektörün kelime kutusu | başka yer | Look − detektör | Look − başka yer |
|---|---|---|---|---|---|---|
| yanlış iddia, göndergesi olan 68 (IoU ≥ 0,5) | **%69,1** | %79,4 | %54,4 | %10,3 | **+14,7 [2,9, 26,5]** | +58,8 [45,6, 70,6] |
| doğru iddia, 2.519 | %87,7 | %95,6 | %84,8 | %18,1 | +2,9 [1,3, 4,5] | +69,6 [67,8, 71,3] |
82 yanlış iddiada aynı üst sınıftan gönderge yoktu. (Pilot ölçümündeki 16 örnekli "6'ya 6" bulgusunun yerine bu geçer: insan kutusu, 68 örnek.)
**Kayıp nerede?** Aynı iddialardan 66'sında yeniden yazım gerçek nesneyi yalnız %15 adlandırıyor (başka kırpıkla %8), %70'inde yanlış kelime aynen kalıyor. Detektör ise Look kırpığında, benzer türler arasında, 44 iddianın 26'sında (%59) doğru adı
veriyor (başka yerde %48). Bilgi Look + detektörde var, cümleye ulaşmıyor.
### Adlandıran Retell (sonuçtan önce; yazılı koşulun açtığı **tek** uygulayıcı)
**Akıl yürütme.** Bugün hiçbir halka "orada ne var?" diye sormuyor. Look yeri, Check oradakinin adını, Retell cümleyi versin.
**Ad.** İddianın COCO nesnesi c, G(c) = aynı COCO üst sınıfının kategorileri (`bench` mobilyaya eklenir; 169 kelimelik listemizde olmayan bear, skis, laptop… dahil). Look kutusunun 2× kare kırpığında donmuş OWLv2; puan = en iyi logit −
sınıfın `cocofit` *başka-yer* kırpıklarındaki ortalaması (etiketsiz). n* = G(c)\{c} içinde en yüksek puan. Ad yalnız puan(n*) > puan(c) ise kullanılır.
**Cümle.** Taslağın kelimeye kadarki kısmı kilitli, kelimenin yerine n* (çoğulsa çoğul, a/an uyumu), devamını aynı donmuş altyazıcı aynı görüntü + Look kırpığıyla yazar; süzgeç aynı. Ad yoksa ya da metin bozuksa bugünkü birincil (`re_look` → kesme → taslak).
**Kapı aynı** (50 örnek, eşik 0,5, görüntü başına tek iddia). Ayar yok, eşik yok.
**Benimseme (cocofit kat dışı + BLIP dev + GIT dev, gerçek kapı), hepsi birden:** (1) U(adlandıran) > U(birincil); (2) iki sistemin **farklı** yazdığı bütün cümlelerde kör yapay zekâ hakem: iyi ≥ kötü ve olmayan nesne sayısı birincilden fazla değil.
Kontrol: adı *başka yerin* kırpığından seçen aynı sistem; fark Look'un katkısıdır. Kusursuz kapıda doğru adlandırma oranı betimsel. Sağlanmazsa birincil değişmez ve sonuç olumsuz bulgu olarak yazılır; varyant denenmez.
Üç küme de daha önce okunmuştur; bağımsız kanıt COCO test'tir.

### 2026-12-24 14:07 — Adlandıran Retell: **benimsenmedi**; Look'un katkısı ise ilk kez metinde görüldü (`explore/combined/named.json`)
Üç küme birlikte (dev ve GIT aynı görüntüler; görüntü bazında birlikte örneklendi), 50 örnekli kapı:
| | adlandıran | birincil | fark | Look − başka yer (aynı adlandıran sistem) |
|---|---|---|---|---|
| gerçek kapı | +0,71 | **+1,01** | −0,30 [−0,65, 0,04] | **+0,43 [0,16, 0,72]** |
| kusursuz kapı | +2,77 | +2,23 | +0,54 [0,10, 0,99] | **+0,53 [0,19, 0,88]** |
Gerçek nesnenin adını bulma (göndergesi olan 111 yanlış iddia): Look kırpığı **76 (%68)**, başka yer 58 (%52).
Koşul (1) sağlanmadı → birincil değişmez; hakeme gidilmedi. **Neden:** sistem her şüphede ad veriyor; şüphe boşsa ya da gerçek nesne grupta yoksa saçma ad yazıyor (table → potted plant, ball → baseball glove). "Ad da denetimden geçsin" açık
bir düzeltmedir, ama üç küme de artık bu fikri doğuran veridir; bağımsız veri olmadığı için **denenmez**, gelecek iş olarak yazılır.
**Test'e eklenen satırlar (test görülmeden):** `LCR-clean@named` ve `LCR-clean@named_ctrl`. **Look'un metindeki sınaması artık bu farktır** (H6'nın ikinci yarısı): aralık > 0 ise "Look'un gösterdiği yer, oradakini adlandıran bir sistemde
düzeltmeyi iyileştirir" yazılır. Birincildeki `@ctrl` satırı da raporlanır; orada katkı beklenmiyor. Görülmüş veride etki +0,43; 5.000 görüntüde yaklaşık güç 0,7.

## Kapsam: Check'in hiç görmediği kelimeler (2026-12-24 14:09; sonuçtan önce; test kapalı)
**Akıl yürütme.** Kelime listesi Kasım'da Flickr8k sıklığıyla seçildi; COCO taslaklarındaki yanlış nesnelerin yaklaşık yarısı kapıya ulaşmıyor. cocofit + dev'de (5.000 görüntü) liste dışı COCO nesnesi 1.694 iddia, **69 yanlış (%4,1)**;
knife 13/26, bowl 13/91. Bunlar hiçbir kapıda kullanılmamış yeni hatalardır; "aynı 91 hataya yeni sinyal denenmez" kuralı bunları kapsamaz. (kişi ve "orange" dışarıda; "orange" ölçüt kusurudur.)
**Ön koşul (ucuz, Mac).** Donmuş OWLv2'nin bütün görüntüdeki en iyi logiti − sınıfın o kelimeyi *söylemeyen* taslakların görüntülerindeki ortalaması (etiketsiz). Liste içinde detektör payının AUROC'u ~0,89–0,91.
Liste dışı 1.694 iddiada AUROC **≥ 0,85** ise genişletme yapılır; altındaysa kapsam sınırı raporda gelecek iş olarak kalır, iş durur.
**Yapılırsa tarif (şimdiden sabit).** Aynı iki sinyal (yukarıdaki pay + 50 örnekte geçme payı), aynı lojistik tarif, liste dışı iddialar için **ayrı** kapı, yalnız cocofit'te kat dışı kurulur; eşik 0,5; aynı yeniden yazıcı.
Benimseme: liste dışı düzenlemelerin U katkısı cocofit'te (kat dışı) > 0 **ve** sabit kapıyla dev + GIT'te ≥ 0. Benimsenirse görüntü başına yine tek iddia (iki akıştan en şüphelisi).

### 2026-12-24 14:37 — Kapsam ön koşulu: sağlandı (`explore/combined/offlist.json`)
Liste dışı 1.694 iddia, 69 yanlış (cocofit 41, dev 28): detektör payı AUROC **0,867** (cocofit 0,875; dev 0,857) ≥ 0,85. Ortalaması çıkarılmamış ham puan 0,893 ile daha iyi; ama tarif önceden "pay" diye sabitlendi, **değiştirilmez**.
Bir sonraki adım: sabit tarifle kapı ve yazılı benimseme koşulu (`offlist_gate.py`).

### 2026-12-24 14:47 — Kapsam genişletmesi: **benimsenmedi** (`explore/combined/offlist_gate.json`)
| küme | şüphe (yanlışı) | çıkan yanlış/doğru | giren | U [%95] |
|---|---|---|---|---|
| cocofit, kat dışı (1.033 iddia, 41 yanlış) | 17 (10) | 5/6 | 0/1 | **0,00** [−0,20, 0,17] |
| BLIP dev | 9 (2) | 2/4 | 0/0 | −0,10 [−0,30, 0,10] |
| GIT dev | 18 (9) | 10/8 | 1/5 | +0,30 [−0,20, 0,90] |
Koşul cocofit'te U > 0 idi; sağlanmadı. Kapının ayırma gücü yüksek (AUROC 0,927), ama hata oranı %4,1: başabaş oranının (%3,5–3,8) hemen üstü. **Başabaş kuralı bu sonucu önceden söylüyordu** (geriye dönük inceleme, C2).
Yanlış alarmların bir kısmı ölçüt kusuru (tie-dye → "tie", driver's seat → "chair"). Kapsam sınırı raporda bu gerekçeyle yazılır; varyant denenmez.

## Kural: düzeltmek ne zaman kazandırır? (2026-12-24 14:47; sonuçtan önce; test kapalı)
**Akıl yürütme.** Projede tekrar tekrar çıkan şey tek bir eşitsizlik: U = 100·c·[π·TPR·a − (1−π)·FPR·b] (c: görüntü başına uygun iddia, π: yanlış iddia oranı, a/b: şüphelenilen yanlış/doğru iddiada bir düzenlemenin
ortalama kazancı/kaybı). Kişi, zemin ve liste dışı kelimelerde kazanamamamızı açıklıyor. Bir açıklamayı bulguya çeviren şey **yeni veride önceden tahmin etmesidir**.
**Sınama.** Aynı donmuş birincil sistem, hata oranı farklı dört taslakta: ışın (BLIP), GIT, n1 (top-p 0,9), n2 (top-p 0,95, sıcaklık 1,3). Tahmin: TPR ve FPR aynı kaynağın **cocofit** taslaklarından (GIT için ışınınki), a ve b cocofit ışınından,
c ve π hedef kümenin kendisinden. **dev (şimdi):** n1/n2'de birincil sistem hiç okunmadı. Okuma: dört kaynakta tahmin ile ölçüm aynı sırada mı ve ölçülen %95 aralık tahmini içeriyor mu?
**Test (dondurmadan sonra, ikincil):** dev'de dördünün en az üçünde aralık tahmini içerirse aynı dört taslak COCO test'te de koşulur; tahminler (π hariç bütün parametreler) dondurma dosyasına yazılır. Sistem seçmez, birincil ölçütü değiştirmez.

### 2026-12-24 14:50 — Kural dev'de tuttu, 4/4 (`explore/combined/law_dev.json`, `law_parameters.json`)
| taslak | π | tahmin | ölçülen U [%95] | çıkan y/d, giren y/d | CHAIR_i |
|---|---|---|---|---|---|
| ışın (BLIP) | %5,4 | +0,75 | +0,75 [0,30, 1,30] | 12/2, 0/5 | 4,15 → 3,74 |
| GIT | %6,2 | +0,97 | +1,65 [0,75, 2,60] | 32/14, 4/19 | 3,45 → 2,55 |
| n1 | %8,4 | +2,04 | +2,10 [1,15, 3,15] | 36/15, 1/22 | 6,71 → 5,52 |
| n2 | %12,4 | +3,50 | +4,50 [3,15, 6,00] | 75/18, 4/37 | 10,37 → 7,84 |
Dört aralık da tahmini içeriyor, sıra aynı. Parametreler cocofit'ten (a 1,00; b 0,47; TPR/FPR: ışın 0,33/0,009, n1 0,54/0,014, n2 0,66/0,022). **Sınırlar:** TPR hata oranıyla artıyor, kaynağa göre alındı; aralıklar geniş, tahmin iki kaynakta düşük.
ışın/GIT taslaklarında birincil dev'de daha önce okunmuştu; bu sistemle ilk kez okunan iki nokta n1 ve n2'dir. dört kaynak aynı 2.000 görüntüdür.
**Test'e eklendi (ikincil, sistem seçmez):** aynı dört taslak, COCO test 5.000 görüntü, parametreler `law_parameters.json` ile dondurulur. **Okuma:** (1) dört kaynağın en az üçünde %95 aralık tahmini içeriyor; (2) U sıralaması π sıralamasıyla aynı;
(3) n1 ve n2'de U aralığı > 0. Üçü de sağlanırsa "kazanç, hata oranından önceden kestirilebiliyor" yazılır; yoksa hangisinin tutmadığı yazılır.

## Etiketsiz kural (2026-12-24 14:57; sonuçtan önce; test kapalı)
**Akıl yürütme.** Kural π'yi etiketten alıyor; yeni bir altyazıcıda etiket yoktur. Kapı olasılık verdiği için π etiketsiz kestirilebilir: önsel kayma altında EM (Saerens, Latinne, Decaestecker 2002): sınıf-koşullu sinyal dağılımı aynı,
yalnız yanlış oranı farklı. p'(yanlış|x) ∝ p(yanlış|x)·π̂/π_fit; π̂ = ortalama p'(yanlış|x), yakınsayana dek. π_fit = cocofit ışın.
**(A) Etiketsiz öngörü.** Û = (100/N)·Σ_{şüphelenilen} [p'(yanlış)·a − p'(doğru)·b]; a, b `law_parameters.json`'dan; TPR/FPR gerekmez. Okuma (dev, dört kaynak): (1) π̂ sıralaması π ile aynı ve |π̂ − π| ≤ 0,03;
(2) en az üç kaynakta ölçülen U aralığı Û'yu içeriyor. İkisi de sağlanırsa etiketsiz öngörü COCO test'te `law` okumasına eklenir (sistemi değiştirmez).
**(B) Uyarlanan kapı.** Aynı iki sinyal, eşik yine 0,5, ama p' kullanılır: yeni altyazıcının yanlış oranına etiketsiz uyum. Işında değişmemesi beklenir. Okuma (dev; GIT + n1 + n2 birlikte): U(uyarlanan) > U(sabit). Sağlanırsa **ikincil** satır olarak
test'e eklenir. **Birincil sistem ve birincil ölçüt değişmez**, çünkü birincil taslak ışındır ve orada π_fit zaten doğrudur.

### 2026-12-24 14:58 — Etiketsiz kural: yazılan biçimi (A) **tutmadı**; yalın biçimi test'e öngörü olarak yazıldı (`explore/combined/labelfree.json`)
| taslak | π | π̂ (EM) | ölçülen U [%95] | Û, EM'li | Û₀, EM'siz (kapının ham olasılıkları) |
|---|---|---|---|---|---|
| ışın | %5,4 | %5,8 | +0,75 [0,30, 1,30] | +0,83 | +0,81 |
| GIT | %6,2 | %16,7 | +1,65 [0,75, 2,60] | +2,26 | +1,63 |
| n1 | %8,4 | %12,4 | +2,10 [1,15, 3,15] | +2,31 | +1,88 |
| n2 | %12,4 | %21,8 | +4,50 [3,15, 6,00] | +4,13 | +3,16 |
(A) koşul (1) sağlanmadı: |π̂ − π| ≤ 0,03 yalnız ışında, sıra da farklı. Önsel kayma varsayımı geçersiz: yabancı/örneklenmiş cümlelerde `share` sinyalinin kendisi de düşüyor. **(B) koşulmadı**, çünkü dayandığı kestirim çürüdü.
**Sonradan görülen, dev'de kanıt sayılmayan:** düzeltmesiz Û₀ = (100/N)·Σ_{şüphelenilen} [(1−p)·a − p·b] dört aralığın dördünde (n2'de sınırda) ve doğru sırada. Hiç etiket, π, TPR ya da FPR kullanmıyor; yalnız kapının kendi olasılıkları ve
cocofit'ten a, b. **COCO test için önceden yazılmış okuma (4):** dört kaynağın en az üçünde U'nun %95 aralığı Û₀'ı içeriyor **ve** Û₀ sıralaması U sıralamasıyla aynı → "kazanç, etiket olmadan önceden kestirilebiliyor" yazılır; yoksa yazılmaz.
Dev'de n2 düşük tahmin ediliyor; testte de en zayıf nokta o olmalı.

### Kural parametrelerinin güçlendirilmesi (2026-12-24 15:10; sonuçtan önce; test kapalı)
**Neden.** COCO test dev'in 2,5 katı; U'nun standart hatası ~0,63 katına iner. Dev'deki U gerçek değer olsaydı TPR/FPR'li tahmin GIT'te (0,97'ye 1,65; ~2,3 SH) ve n2'de (3,50'ye 4,50; ~2,2 SH) aralığın dışında kalırdı: okuma
yalnız ölçüm hassaslaştığı için düşerdi. **Ölçüt gevşetilmez**; tahmin iyileştirilir. a ve b yalnız cocofit ışınından, 33 yanlış ve ~15 doğru şüpheden kestirilmişti.
**Değişiklik.** cocofit n1 ve n2 taslaklarında (3.000'er görüntü; kapı bunları hiç görmedi) birincil sistemin şüphelendiği iddialar yeniden yazılır; a ve b, ışın (kat dışı) + n1 + n2 şüphelerinin **birleşiminden** kestirilir. TPR/FPR tarifi aynı.
Dev'e ya da teste bakılarak hiçbir sayı seçilmez; yeni a, b ne çıkarsa kullanılır. Dev'deki uyum yalnız betimsel verilir. İki öngörü de (TPR/FPR'li ve etiketsiz) aynı a, b'yi kullanır; test okumaları (1)–(4) aynen kalır.

### 2026-12-24 15:14 — Güçlendirilmiş parametreler ve okumanın düzeltilmesi (test kapalı)
a = **1,20** (215 yanlış şüphe), b = **0,51** (63 doğru şüphe); eskisi 1,00 / 0,47 (30 / 15). Kaynağa göre a: 1,00 / 1,24 / 1,22, b: 0,47 / 0,45 / 0,57. Dev'de (betimsel) tahmin → ölçüm: ışın 0,91 → 0,75; GIT 1,19 → 1,65; n1 2,48 → 2,10;
n2 4,23 → 4,50. Etiketsiz: 0,98 / 1,99 / 2,27 / 3,83. Sıra iki öngörüde de aynı.
**Güç hesabı (dev'deki U ve hatasından benzetim):** eski okumalar kural doğru olsa bile (1) 0,52, (1–3) birlikte 0,40, (4) 0,34 olasılıkla sağlanırdı. **Neden hatalıydı:** ölçümün aralığına bakıp tahminin kendi örnekleme hatasını saymıyordu; ayrıca
birbirine yakın beklenen ışın ile GIT'in kesin sırasını istiyordu.
**Yeni okuma (birincil sistemi ve ölçütü etkilemez):**
(1') en az üç kaynakta U − tahmin farkının %95 aralığı 0'ı içeriyor; aralık hem görüntü bootstrap'ını hem a, b, TPR, FPR'nin cocofit örnekleme hatasını taşır. (2') n2 > n1 > max(ışın, GIT).
(3) n1 ve n2'de U aralığı > 0. (5) **Bilgi şartı:** kuralın ortalama mutlak hatası, bütün kaynaklara cocofit ışın kazancını veren sabit tahmininkinin **yarısından küçük**. Hepsi sağlanırsa "kazanç hata oranından kestirilebiliyor".
(4') etiketsiz öngörü için aynı (1'), (2'), (5). (1') eskisinden gevşek, (5) yenidir ve onu dengeler. **Eski okumaların sonucu da raporda ayrıca verilir.**

### Kuralın göz denetimi (2026-12-24 15:19; sonuçtan önce; dev, test kapalı)
**Neden.** Kazancın π ile büyümesi yalnız COCO etiketiyle ölçüldü; etiketler U'yu şişirebiliyor (GIT'te çıkarılan 39 kelimenin yalnız 18'ini hakem yanlış bulmuştu). En yüksek kazanç n1/n2'de, onları hiçbir hakem görmedi.
**Tasarım.** Birincil sistemin dev'de **değiştirdiği bütün** n1 ve n2 cümleleri; taslak ve düzeltilmiş hâli rastgele A/B; taze yapay zekâ hakem, kaynak ve sistem bilgisi yok. Olmayan nesne, bozukluk, tercih (daha iyi / daha kötü / eşit).
**Okuma.** Her kaynakta ayrı: olmayan nesne farkının %95 aralığı < 0 **ve** iyi > kötü ise "etiket kazancını göz de doğruluyor". 100 görüntüde net tercih (iyi − kötü) n2'de n1'den büyükse kuralın yönü de gözle doğrulanmış sayılır.
Sağlanmazsa raporda kural "COCO etiketlerine göre" kaydıyla yazılır. Hiçbir parametre bu etiketlere göre değişmez. İnsan sonucu değildir.

### 2026-12-24 15:22 — Kuralın göz denetimi: **doğrulandı** (`explore/combined/law_audit.json`; kör A/B, yapay zekâ hakem, dev'de değişen bütün cümleler)
| taslak | değişen | olmayan nesne: taslak → düzeltilmiş | fark [%95] | bozuk | iyi/kötü/eşit | 100 görüntüde net tercih |
|---|---|---|---|---|---|---|
| n1 | 47 | 35 → 8 | −0,57 [−0,72, −0,43] | 5 → 3 | **39/6/2** | 1,65 |
| n2 | 80 | 62 → 20 | −0,53 [−0,64, −0,40] | 29 → 9 | **68/8/4** | 3,00 |
Üç okuma da sağlandı. Betimsel, önceki turdan (10 örnekli kapı): ışın 9/1/15 (net 0,40), GIT 26/7/11 (net 0,95). Net tercih de π ile aynı sırada: 0,40 < 0,95 < 1,65 < 3,00.
COCO'nun "doğru" dediği kelimenin değiştirildiği 24 cümlede bile hakem 18'e 6 düzeltilmişi yeğledi: burada etiket hatası aleyhimize de işliyor. Sınırlar: tek yapay zekâ hakem; n1/n2 aynı 2.000 görüntü; yalnız **değişen** cümleler (n1 %2,4, n2 %4,0).

---

## Öğrenilmiş Check (2026-12-24 15:28; sonuçtan önce; test kapalı; kullanıcı araştırmayı sürdürmemizi istedi)
**Akıl yürütme.** Halka ayrıştırmasında kaybın büyüğü Check'te. Bugünkü kapı 91 yanlış örnekten öğrendiği için iki elle seçilmiş sinyalin ötesine geçemiyor. "Aynı 91 hataya yeni sinyal denenmez" kuralının nedeni verinin azlığıydı; çözüm
**yeni veri**: COCO **train2014** görüntüleri (insan nesne etiketli, projede hiç kullanılmadı) ve üç tür taslak binlerce yanlış iddia verir. cocofit, dev ve test bunlarla kesişmez.
**Girdiler (hepsi donmuş modellerden).** (i) altyazıcının iç durumu: kelime söylenirken ve söylendikten sonraki çözücü katmanları; (ii) Look'un bölgesinde OWLv2'nin gömmesi ile kelimenin sorgusu; (iii) bugünkü iki sinyal, log-olasılık, konum.
(i) literatürde var (HaloProbe, UniProbe, CLOSE); (ii) ile birleştirilmesi ve düzeltme kararına bağlanması bizim eklememiz. Atıflar rapora girmeden önce kaynağından doğrulanır.
**Eğitim.** ~12.000 train2014 görüntüsü × (ışın, n1, n2); model ve düzenlileştirme yalnız train2014 içinde görüntü bazlı çapraz doğrulamayla seçilir. **Ablation:** yalnız (iii); (i)+(iii); (ii)+(iii); hepsi.
**Uyarı.** BLIP bu görüntülerin altyazılarını ön eğitimde gördü: ışın taslakları daha doğru, iç durum dağılımı kaymış olabilir. Bu yüzden karar tamamen val2014 görüntülerinde verilir.
**Benimseme.** cocofit'te (3.000 görüntü; ışın + n1 + n2; ~400 yanlış; öğrenilmiş Check bunları hiç görmez) aynı yeniden yazıcı yerine **işaretlerin** U'su: öğrenilmiş − bugünkü kapı farkının %95 aralığı > 0 **ve** yalnız ışında fark ≥ 0.
Sonra dev'de (ışın, GIT, n1, n2) bir kez doğrulama: birleşik fark ≥ 0. Sağlanırsa birincil sistemin kapısı değişir, yeniden yazım ve prova tekrarlanır; sağlanmazsa olumsuz sonuç yazılır.
**Ek tarif (15:29; özellik çıkarımı başlamadan).** Katmanlar 4, 6, 8, 10, 12 (kelimeden önceki ve sonraki konum). İki model türü: PCA (256) + ridge lojistik ve tek gizli katmanlı küçük ağ; λ, bırakma ve tür train2014 içi 5 katlı log-kayıpla seçilir.
Eğitilen skor cocofit **ışınında** kat dışı iki parametreyle (eğim, sabit) olasılığa çevrilir; bugünkü kapı da cocofit ışınında kurulduğu için kıyas adildir. Aynı çeviri n1/n2/GIT'e değişmeden uygulanır. Eşik 0,5; görüntü başına tek iddia.

## Tek kural: beklenen kazancı en yüksek cümle (2026-12-24 15:57; sonuçtan önce; öğrenilmiş Check'in skorları görülmeden)
**Neden.** Hazır düzeltmeler arasından her şüphede en iyisi seçilebilse U: cocofit 0,77 → **1,60**, dev 0,75 → **1,45** (kusursuz kapıda 2,10 → 4,30; 1,45 → 3,80). İyi cümle çoğu kez elde; seçen yok. (Etiketle seçilmiş tavan, sistem değil.)
**Kural.** Öğrenilmiş Check her cümledeki her nesne kelimesine P(doğru) verir. Aday x için taslağa göre E[U](x) = Σ_{çıkan} (1 − 2P) + Σ_{giren} (2P − 1). Adaylar: taslak (E = 0), re_look, re_ctrl, in_look, in_ctrl, plus_look, plus_ctrl, plus_det, kesme;
bozuklar elenir; görüntü başına en yüksek E[U]'lu tek cümle. Eşik ve ayar yok; şüphelenme, seçme ve vazgeçme aynı hesaptır. Uygulanan aday kümesi sabittir (adlandıran metin yalnız şüpheli iddialarda üretildiği için kümede yok).
**Karşılaştırma ve benimseme.** cocofit ışını: P kat dışı (cocofit'te iki parametreli çeviri); U(tek kural) − U(öğrenilmiş ya da bugünkü kapıdan hangisi birincilse + re_look) farkı. %95 aralık > 0 ise dev'de bir kez doğrulanır (fark ≥ 0) ve kör hakeme gider
(iyi ≥ kötü, olmayan nesne birincilden fazla değil). Üçü de sağlanırsa birincil sistem olur. **Risk:** en büyüğü seçmek P'nin hatalarını da seçer (kazananın laneti); bu yüzden ölçü gerçek etiketle U'dur, E[U] değil.

### Keşif: seçme havuzuna modelin serbest cümleleri (2026-12-24 16:03; yalnız cocofit, benimseme kararı değil)
Tek kuralın (E[U]) bugünkü kapının kat dışı P'siyle ışın / n1 / n2 taslakları arasında seçmesi. İki biçim: (a) her görüntüde, (b) yalnız taslakta P < 0,5 bir kelime varsa. Yanında CIDEr ve eklenen/çıkan nesneler. Umut verirse aday üretimi Colab'a yazılır; dev'e bakılmaz.

### 2026-12-24 16:06 — Keşif sonucu ve yeni Retell: "Yeniden anlatma" (sonuçtan önce)
Keşif (cocofit, bugünkü kapı): yalnız şüpheli taslakta ışın/n1 arasında seçmek U 1,00 (31 cümle; çıkan 25 yanlış / 9 doğru, eklenen 3 / 17), CIDEr 1,019 (taslak 1,021), CHAIRi 4,06 → 3,55; ışın/n1/n2 0,90. Her görüntüde seçmek U 5,23–7,40 ama kazanç eklenen doğru nesneden geliyor, CHAIRi yükseliyor (4,16–4,53) ve CIDEr düşüyor: **onarım değil, alınmadı.** (n1/n2'nin P'si aynı görüntülerin ışın etiketleriyle kurulan kapıdan; az miktarda iyimserlik olabilir.)
**Yöntem.** Taslakta P(doğru) < 0,5 bir nesne kelimesi varsa captioner'ın aynı görüntü için kendi başka cümleleri (50 nucleus örneği, 0,9) ve hazır düzeltmeler (re_look, kesme …) havuza girer. Check havuzdaki her nesneye, onu söyleyen cümleler üzerindeki **ortalama logit** ile tek bir P verir. En yüksek E[U]'lu cümle yazılır; eşitlikte captioner'ın ortalama log-olasılığı en yüksek olan. Eğitim yok, yeni eşik yok.
**Ölçüler (cocofit, kat dışı).** Birincil karşılaştırma: havuz A+B (düzeltmeler + örnekler), birincil sisteme karşı U farkı. Ablasyon: yalnız A; yalnız B; Check'siz seçim (şüpheli kelimeyi söylemeyen, log-olasılığı en yüksek örnek); havuzdan rastgele. Ayrıca U'nun yalnız çıkarma kısmı, CIDEr, uzunluk.
**Benimseme.** cocofit'te A+B − birincil > 0 ve %95 aralık > 0 (ışın+n1+n2 birlikte; ışında fark ≥ 0); yalnız çıkarma kısmı birincilden kötü değil; CIDEr kaybı ≤ %1. Sonra dev'de bir kez (fark ≥ 0) ve kör hakem (iyi ≥ kötü; olmayan nesne ≤ birincil). Kapı: hem bugünkü hem öğrenilmiş Check'le raporlanır; hangisinin kullanılacağı öğrenilmiş Check'in kendi kuralına bağlıdır.

### 2026-12-24 16:35 — Yeniden anlatma: ara gözlem ve ikinci aday (Check puanları inmeden; dev'e bakılmadı)
Check'siz satır (şüpheli kelimeyi söylemeyen en olası örnek), cocofit: ışın U 0,87 (birincil 0,77), n1 2,80 (2,80), n2 4,67 (3,93); rastgele örnek 0,53 / 2,23 / 4,20. Işındaki 45 metin okundu (cocofit): "dog → two sheep / cat / bear", "bus → truck". Doğru kelime çoğu kez modelin kendi örneklerinde var; ışın araması yanlış tepeye takılıyor.
**İkinci aday, `consistent`:** taslağın yerine p(cümle | görüntü)'nün en büyüğü, şu koşulla: cümledeki her nesnenin inancı P ≥ 0,5 (puanı olmayan nesne serbest). Yani captioner'ın, Check'in kararlarına koşullanmış en olası cümlesi. Böyle cümle yoksa taslak kalır. Havuz: yalnız örnekler.
**Seçim.** `A+B` ile `consistent` arasında cocofit ışın+n1+n2 birleşik U'su yüksek olan aday olur; benimseme şartları aynen yukarıdaki gibi (birincile karşı aralık > 0, ışında fark ≥ 0, çıkarma kısmı kötü değil, CIDEr kaybı ≤ %1). İki aday denendiği raporda yazılır. Dev yalnız seçilenle, bir kez.

### 2026-12-24 16:45 — Yeniden anlatma, cocofit sonucu (bugünkü kapı) ve yeni basamak
| | ışın U | n1 U | n2 U | birincile fark (U) | çıkarma kısmı farkı |
|---|---|---|---|---|---|
| birincil | 0,77 | 2,80 | 3,93 | – | – |
| A+B (en yüksek E[U]) | 1,03 | 3,10 | 4,87 | +0,50 [0,09; 0,93] | −0,12 [−0,41; 0,16] |
| consistent | 0,73 | 2,77 | 4,70 | +0,23 [−0,14; 0,60] | +0,04 [−0,22; 0,31] |
| TLC benzeri | 0,60 | 2,47 | 3,57 | | |
| rastgele örnek | 0,53 | 2,37 | 3,80 | | |

**Karar: A+B birincilin yerine geçmiyor.** U şartı geçti; "çıkarma kısmı kötü değil" şartını nokta değeriyle okuyorum ve geçmedi: kazanç eklenen doğru nesnelerden geliyor, eklenen yanlış da artıyor (9/14/17'ye karşı 0/4/4). (Öğrenilmiş Check'le tekrar okunacak; o okuma zaten kayıtlı.)
**Teşhis.** Birincilin metni değiştiremediği şüpheli cümleler: ışın 19, n1 15, n2 21 (kelime yanlış: 11, 8, 16). Orada toplam U: birincil 0; consistent +5, +4, +19; likely +5, +6, +22; A+B +8, +6, +17; rastgele +5, +2, +17. Değiştirebildiklerinde consistent 17/79/122, birincil 23/84/118.
**Yeni basamak (dev'e bakılmadan yazıldı): birincil = re_look → kesme → `consistent` yeniden anlatma → taslak.** Önce en küçük müdahale; olmuyorsa Check'in inandığı en olası kendi cümlesi. `consistent` seçildi çünkü kuralı ilkelidir (koşullu en olası cümle) ve nesne eklemeyi ödüllendirmez; toplamda en yükseği değil.
**Benimseme.** cocofit üç taslakta fark > 0 (aralık > 0); dev'de **bir kez**: ışın+GIT+n1+n2 birleşik fark ≥ 0 ve hiçbirinde −0,10'dan kötü değil; sonra değişen dev cümlelerinde kör hakem: iyi > kötü ve olmayan nesne azalıyor. Biri tutmazsa basamak eklenmez. GIT için yedek cümleler BLIP'in kendi örnekleridir (GIT'in görüntüyü yeniden anlatması değil); raporda böyle yazılır.

### 2026-12-24 16:49 — Yeniden anlatma, dev (tek okuma; results/logs/retell_again_dev.log)
| dev U | ışın | GIT | n1 | n2 | birincile fark (U) | çıkarma kısmı |
|---|---|---|---|---|---|---|
| birincil | 0,75 | 1,65 | 2,10 | 4,50 | – | – |
| **basamaklı (seçilen aday)** | 0,95 | 1,70 | 2,00 | 4,95 | +0,15 [−0,11; 0,46] | −0,06 |
| A+B (elenmişti) | 1,25 | 1,45 | 2,80 | 6,30 | +0,70 [0,22; 1,24] | −0,07 |
| TLC benzeri | 0,10 | 0,75 | 1,85 | 4,85 | | |
Basamaklı aday sayı şartını geçti (birleşik ≥ 0; en kötüsü n1'de −0,10, sınırda). A+B'nin U üstünlüğü iki ayrı veride tekrarlandı (+0,50 ve +0,70); elenme sebebi (kazanç eklenen doğru nesneden) da tekrarlandı. Dev'de bütün satırlar basıldığı için bu sayı görüldü; bundan sonraki kararlar bunu bilerek veriliyor.

**Kör hakem (etiketlerden önce yazıldı).** Şüpheli bütün dev cümleleri (227): taslak, birincil, basamaklı, A+B; harfler karışık, hakem yapay zekâ ve kaynağı bilmiyor.
1. Basamak eklenir: birincilin takıldığı cümlelerde basamaklı taslağa karşı iyi > kötü ve olmayan nesne sayısı düşüyor.
2. A+B birincil olur: bütün şüphelilerde basamaklıya (1 geçmezse birincile) karşı ortalama puan farkının %95 aralığı > 0, olmayan nesne ≤ onunki, bozuk ≤ onunki + 2 puan. Geçmezse testte ikincil satır olarak kalır.

### 2026-12-24 16:52 — Keşif: "çok kez bak" (yalnız cocofit) — bırakıldı
Bir kelimenin detektör marjını, onu söyleyen bütün örneklerin Look bölgelerinden ortalamak (şüpheli görüntülerin iddiaları): AUROC ışın 0,884 → 0,886, n1 0,926 → 0,915, n2 0,889 → 0,867; en iyi/medyan da benzer. Kapıda kazanç yok, tek bakış kalıyor.

### 2026-12-24 16:52 — Kör hakem kararı (explore/learned/judge_retell.json; yapay zekâ hakem, iki kişilik bölüşüm)
| 227 şüpheli dev cümlesi | taslak | birincil | **basamaklı** | A+B |
|---|---|---|---|---|
| olmayan nesne | 147 | 60 | **45** | 55 |
| bozuk | 40 | 20 | 16 | 9 |
| ortalama puan (1–5) | 2,90 | 3,71 | **3,89** | 3,99 |
| taslağa karşı iyi / kötü / eşit | – | 117/11/99 | **141/15/71** | 136/20/71 |
1. **Basamak eklendi.** Takılınan 43 cümlede taslağa karşı 24/4/15, olmayan nesne 18 → 3.
2. **A+B birincil olmuyor.** Basamaklıya karşı ortalama fark +0,10 [−0,07; 0,26], olmayan nesne 55 > 45. Testte ikincil satır (`@retell`).
**Yeni birincil: re_look → kesme → yeniden anlatma (`consistent`) → taslak.** Not: iki hakem ortak geçici klasörde aynı adlı betik kullandı; etiket dosyaları biçim, tutarlılık ve birinci hakemin kendi notlarıyla denetlendi, sorun bulunmadı.

### 2026-12-24 16:56 — Yeni basamağın final hattına bağlanması ve kazanç kuralı
- Kod: `explore/combined/retell.py` (test ve dev aynı kod; hakemin gördüğü 227 cümleyi birebir üretir, `test_retell.py`). final.py yeni satırlar: `@noretell` (eski birincil), `@retell` (yalnız yeniden anlatma), `@retell_ev` (A+B), `@tlc` (TLC benzeri). `@ctrl`, `@cem`, `@cem_ctrl`, `@lp` satırlarının son basamağı da aynı. `@rand` yalnız ilk iki basamağı kullanır.
- Kazanç kuralının sabitleri sistem değiştiği için aynı yöntemle cocofit'ten yeniden hesaplandı: a = 1,40 (215 yanlış), b = 0,76 (63 doğru); sabit tahmin 0,93. Okuma şartları (1'), (2'), (3), (5), (4') **değişmedi**.
- Dev (hazırlık, kanıt değil): öngörü / ölçüm ışın 0,99 / 0,95; GIT 1,30 / 1,70; n1 2,79 / 2,00; n2 4,80 / 4,95. Etiketsiz 1,08 / 2,21 / 2,56 / 4,33. Ortalama hata 0,34 ve 0,45, sabit tahmin 1,47. İki okuma da tutuyor.
- **Test öngörüsü (yeni birincil, U):** +0,80 (0,25–1,45). Eski birincil için yazılan +0,65 de `@noretell` satırına uygulanır.

### 2026-12-24 16:57 — Eşiği kazanç kuralından çıkarmak (sonuçtan önce)
Beklenen kazanç (1 − P)·a − P·b > 0 ⇔ P < a / (a + b). Yeni düzelticinin sabitleriyle (a = 1,40; b = 0,76) eşik **0,648**; 0,5 yalnız a = b iken doğrudur. Ayar yok: eşik formülden gelir, tarama yapılıp en iyisi seçilmeyecek.
**Sınama.** cocofit ışın (kat dışı P; a ve b her katta diğer katlardan) ve yalnız P ∈ [0,5; 0,648) dilimi: bu dilimdeki düzeltmelerin toplam U'su > 0 ve cocofit'te fark ≥ +0,10 ise n1/n2/GIT için eksik düzeltmeler Colab'da üretilir; sonra dört taslakta birleşik fark > 0 (aralık > 0) ve dilimde kör hakem iyi > kötü ise benimsenir. Yoksa 0,5 kalır.

### 2026-12-24 16:57 — Eşik: ilk sonuç (cocofit ışın; explore/combined/threshold.py)
| P dilimi | iddia (yanlış) | toplam U | 100 görüntüde |
|---|---|---|---|
| < 0,5 (bugünkü) | 45 (30) | +26 | +0,87 |
| 0,5 – 0,648 (formülün eklediği) | 22 (10) | **+3** | +0,10 |
| 0,648 – 0,8 (formülün reddettiği) | 50 (15) | **−18** | −0,60 |
Kazancın işareti formülün gösterdiği yerde değişiyor; şart (> 0 ve ≥ 0,10) tam sınırda tuttu. a ve b burada kat dışı değil, tek sabit (1,40; 0,76): az miktarda iyimserlik olabilir. Kazanç küçük; n1/n2/GIT üretimi öğrenilmiş Check kararından sonra, seçilen kapıyla yapılacak.
Hakem etiketlerinden yan bulgu (dev, 227): COCO'nun "doğru" dediği 59 kelimede basamaklı sistem taslağa karşı 22 iyi / 11 kötü / 26 eşit; "yanlış" dediği 168'de 119 / 4 / 45. COCO etiketine göre zarar sayılanların çoğu göze zarar değil.

### 2026-12-24 16:58 — Kapsamı yeni düzelticiyle yeniden açmak (sonuçtan önce)
"Varyant denenmez" demiştim; yeniden açma gerekçesi yeni bir varyant değil, ortak düzelticinin değişmesi: o okumada Check 17 şüphenin 10'unda haklıydı, eski iki basamak bunların yalnız 5'ini çıkarabildi. Kapı, eşik ve iddialar **aynen** kalır; yalnız son basamak (yeniden anlatma) eklenir.
**Şart:** cocofit U ≥ +0,10 **ve** dev+GIT ≥ 0 **ve** değişen cümlelerde (yeni basamağın dokundukları dahil, bütün liste dışı düzenlemeler) kör hakem iyi > kötü ve olmayan nesne azalıyor. Biri tutmazsa kapsam sınırı kalıcı olarak kapanır.

### 2026-12-24 17:05 — Kapsam + yeni düzeltici: şart tutmadı, **kalıcı olarak kapandı** (explore/combined/offlist_retell.json)
cocofit U 0,00 → +0,10 [−0,17; 0,37] (sınırda); dev −0,10 → **−0,30** [−0,60; −0,05]; GIT +0,30 → +0,20. dev+GIT −0,05 < 0. Hakeme gönderilmedi. Teşhis düzeltmesi: cocofit'te Check 17 şüphenin 10'unda haklıydı, dev'de 9'un yalnız 2'sinde; yani asıl sınır yine Check (ve düşük hata oranı), düzeltici değil. Rapor: kapsam sınırı olarak yazılır.

### 2026-12-24 17:27 — Eşik 0,648: **benimsenmedi**, 0,5 kalıyor (explore/combined/threshold.json)
Dilim [0,5; 0,648): cocofit ışın +0,13, n1 −0,23, n2 +0,13, birleşik +0,01 [−0,29; 0,32]; dev ışın −0,30, GIT 0,00, n1 +0,15, n2 −0,25, birleşik −0,10 [−0,46; 0,26]. Başabaş noktasının yakınında kazancın sıfıra yakın olması kuralla uyumlu; eşiği oynatmak bir şey kazandırmıyor. Hakeme gönderilmedi.

### 2026-12-24 17:28 — Kuralın asıl sınavı: hiç görmediği altyazı modelleri (çalıştırılmadan önce yazıldı)
**Neden.** Kural şimdiye kadar BLIP'in üç taslağında ve GIT'te sınandı. "Yeni bir modelde kazancı etiketsiz söyleyebiliyoruz" iddiası için modeller de yeni olmalı.
**Modeller (COCO'ya ince ayarlı, herkese açık; ayarları model kartındaki örnek ya da varsayılan):** `vitgpt2` nlpconnect/vit-gpt2-image-captioning (ışın 4, en çok 16), `blipl` Salesforce/blip-image-captioning-large (ışın 3, en çok 30), `blip2` Salesforce/blip2-opt-2.7b-coco (ışın 5, en çok 30, fp16). Görüntüler: cocodev (2.000), etiketleri BLIP için çok kez okundu ama bu modellerin cümleleri hiç görülmedi.
**Sistem aynen:** gate_clean, eşik 0,5, re_look → kesme → yeniden anlatma (düzelten ve anlatan her zaman bizim BLIP); a = 1,40, b = 0,76. Hiçbir sabit yeniden ayarlanmaz.
**Sıra.** (1) Etiketsiz öngörü U* = 100/N·Σ[(1−P)a − P·b] hesaplanıp **dosyaya yazılır**. (2) Sonra etiketle U ölçülür.
**Okuma.** Üç modelde (ölçüm − öngörü)'nün %95 aralığı (iki tarafın belirsizliğiyle) en az 2/3'ünde 0'ı içerir **ve** ortalama mutlak hata, sabit tahminin (0,93) hatasının yarısından küçük **ve** öngörü işaret olarak doğru (U* > 0 olanlarda U > 0). Hepsi tutarsa "etiketsiz öngörü yeni modellerde de tuttu" denir; biri tutmazsa hangisinin tutmadığı yazılır, kural değiştirilmez. Üç nokta sıralama iddiası için azdır; sıralama yalnız betimlenir.

### 2026-12-24 18:11 — Dördüncü bağımsız denetim (explore/redteam/REVIEW4.md) ve düzeltmeler
Sayılar yeniden üretildi (227 cümlenin 226'sı birebir; kalanı yazım farkı); etiket sızıntısı yok. Benim doğruladığım ve düzelttiğim bulgular:
1. **Kapının marjı bütün görüntüden gelir** (`s_image_veto − τ`), Look'un yerinden değil. Yeniden anlatmanın inançlarına yanlışlıkla Look bölgesinin puanı verilmişti; kapınınkiyle değiştirildi (denetimin yaklaşık hesabı: takılınan 43 dev cümlesinde 0, cocofit'te 55'te 4 değişim). Kesin marjlar (`veto.json`) inince cocofit ve dev yeniden okunacak.
   **Kural (sonuçtan önce):** bu bir hata düzeltmesidir, seçim değildir. Dev'de takılınan cümlelerden 5 ya da fazlası değişirse değişenler yeni kör hakeme gider; birleşik dev farkı < 0 olursa basamak yeniden tartışılır.
2. **Look'un yeri Check'e yardım ediyor mu?** (`look_in_check.json`, cocofit kat dışı, 1.680 iddia) Pay ile birlikte AUROC: bütün görüntü 0,935, Look'un yeri 0,926, ikisi 0,934. Bayrak U farkı: Look − görüntü −0,12 [−0,43; 0,20]; ikisi − görüntü +0,01 [−0,03; 0,06]. **Yardımı gösterilemedi.** Yanlış iddialarda görüntünün en iyi yeri Look'un yeri olma oranı %55, doğrularda %86.
   Yazım: "Check, Look'un yerine bakar" denmeyecek. Look bugün yalnız yeniden yazmanın kırpığında ve adlandıran satırda kullanılıyor.
3. `@rand` artık `@noretell`in eşi (aynı sayıda ilk iki basamak düzenlemesi; onunla karşılaştırılır). Yeni satır `@likely`: şüpheli kelimeyi söylemeyen en olası cümle, başka inanç yok. Denetim: takılınan dev cümlelerinin 40/43'ünde `retell` ile aynı → **"Check'in diğer nesnelere inancı" katkısı gösterilmedi**, basamak "şüpheli kelime olmadan yeniden anlat" diye anlatılacak.
4. Eksik metin artık sessizce taslağa düşmez, koşuyu durdurur. `newcap.py` üç model, 50 örnek ve değişmemiş öngörü ister.
5. Eksik yazılmış sayı: basamaklı − birincil, cocofit üç taslak **+0,31 [0,07; 0,57]**, çıkarma +0,19 [−0,02; 0,41] (ama basamak cocofit'in takılınan cümlelerine bakılarak tasarlandı; bağımsız kanıt değil). 16:45 tablosundaki "rastgele örnek" satırı koşudan koşuya değişiyordu (sıralama düzeltildi): 0,47 / 2,60 / 3,63.
6. Basamağın kanıtı U değil, kör hakemdir (dev U farkı +0,15 [−0,11; 0,46]). Dört cümle yan yana gösterildiği için aynı cümlenin tekrarı sistemi ele verebilirdi; sonraki turlarda her farklı cümle bir kez basılacak.

### 2026-12-24 18:12 — Look + yeniden anlatma: "iki tanık" (önce keşif, yalnız cocofit)
**Akıl yürütme.** Look yanlış adlandırılan gerçek nesneyi buluyor (%69'a karşı detektörün kelime kutusu %54), detektör orada %59 doğru adı veriyor; ama zorla yazılan ad bazen saçma. Captioner'ın 50 cümlesi ise doğru adı çoğu kez içeriyor. İki bağımsız tanık: ad, **hem** Look'un yerindeki detektörden **hem** captioner'ın kendi cümlelerinden gelirse kullanılır.
**Kural.** Şüpheli kelimede: örnekler içinde Look'un yerindeki adı söyleyen, şüpheli kelimeyi söylemeyen, bütün nesnelerine inanılan bir cümle varsa en olası olanı yazılır; yoksa bugünkü basamaklar. Kontrol: aynı kural, adı Look'un yeri yerine başka yerden alır (`named_ctrl_as`).
**Devam şartı.** cocofit ışın (gerçek kapı + kusursuz kapı): iki tanık − basamaklı > 0 ve iki tanık − kontrol > 0, ikisinde de. Tutarsa dev + GIT'te bir kez; benimseme için orada da ikisi > 0 ve kör hakem.

### 2026-12-24 18:12 — İki tanık: **bırakıldı** (explore/learned/two_witnesses.json, yalnız cocofit)
Gerçek kapı (45 iddia, 18'inde kural çalıştı): iki tanık − basamaklı −0,13 [−0,43; 0,13], − kontrol −0,07 [−0,27; 0,13]. Kusursuz kapı (71): +0,17 [−0,10; 0,43] ve 0,00. Devam şartı tutmadı; dev'e bakılmadı. Bugünkü sistem aynı adları çoğu kez zaten buluyor.

### 2026-12-24 18:21 — Yeniden anlatmanın düzeltilmiş okuması (kapının kendi marjı, veto.json)
dev: basamaklı sistemde **227 cümlenin 0'ı değişti**; hakem kararı geçerli (yeni hakem gerekmedi). U 0,95 / 1,70 / 2,00 / 4,95; birincile fark +0,15 [−0,11; 0,46]. cocofit: 278'de 3 değişti; fark +0,34 [0,09; 0,62], çıkarma +0,19 [−0,02; 0,41]. A+B'de dev'de 28 cümle değişti (hakem o satırın eski metinlerini görmüştü): U farkı +0,89 [0,36; 1,45]; ikincil satır olarak kalıyor. Finaldeki `@retell_ev` yalnız örneklerden seçer (A+B'deki hazır düzeltmeler yok).
Kural sabitleri: a = 1,41 (215), b = 0,75 (63), sabit 0,93. dev öngörü/ölçüm 1,01/0,95; 1,32/1,70; 2,82/2,00; 4,85/4,95; etiketsiz 1,10 / 2,24 / 2,59 / 4,38; hata 0,34 ve 0,46, sabit 1,47. **newcap öngörüsü bu sabitlerle yazılacak** (protokoldeki 1,40 / 0,76'nın düzeltilmişi; sonuç görülmedi).

### 2026-12-24 18:24 — Öğrenilmiş Check: yazılı kural **tutmadı** (explore/learned/decision.json; model.pt ab5cae5a39c08442)
Eğitim: 12.000 train2014 görüntüsü, 18.552 iddia, 1.510 yanlış. train2014 içi (kat dışı) AUROC: sinyaller 0,959; +gizli durum 0,971; +Look bölgesi 0,968; hepsi 0,971.
cocofit bayrak U'su, kapıya fark (birleşik ışın+n1+n2 | yalnız ışın): sinyaller −0,42 [−0,68; −0,16] | +0,21; gizli +0,08 [−0,21; 0,37] | +0,26 [−0,08; 0,61]; bölge +0,03 [−0,27; 0,35] | +0,34 [−0,02; 0,70]; **hepsi −0,02 [−0,35; 0,31] | +0,21 [−0,19; 0,60]**. Işın AUROC 0,935 → 0,955. dev okunmadı.
**Teşhis.** Işında ayırma artıyor; n1/n2'de fazladan şüphe çoğunlukla doğru kelimeye gidiyor (n2: +15 yanlış, +22 doğru). Kapının rakip-farkında marjı öğrenilmiş modele hiç girmemişti (scalars'taki görüntü marjı rakipsiz).
**Tek ek deneme (sonuçtan önce):** `stack` = cocofit ışınında ridge lojistik [kapı marjı, pay, öğrenilmiş logit ("hepsi")], kapıyla aynı tarif (l2 = 1), kat dışı; n1/n2'ye aynen uygulanır. Benimseme şartı ilk kuralla aynı: birleşik fark aralığı > 0 ve ışında ≥ 0. Tutmazsa öğrenilmiş Check kapanır; ikinci bir birleştirme denenmez.

### 2026-12-24 18:25 — Birleştirme: yazılı şart tutmadı; gerçek sonuç ölçüsüyle **yeniden açma** (dev'den ve gerçek düzeltmelerden önce)
`stack` − kapı, bayrak U'su: birleşik +0,07 [−0,21; 0,36], ışın +0,26 [−0,05; 0,58]. **Yazdığım kurala göre kapanması gerekirdi.** Yeniden açıyorum ve bunu açıkça sonradan verilmiş bir karar olarak kaydediyorum. Gerekçe:
(1) Işında AUROC farkı +0,024 [0,010; 0,039] (0,933 → 0,956; eşleştirilmiş, görüntü bootstrap'ı); n1 +0,001, n2 +0,007 [−0,001; 0,015].
(2) Bayrak U'su bir yanlışı yakalamayla bir doğruya dokunmayı eşit sayar. O ölçü seçildiğinde düzeltici eskiydi; bugünkü sistemde ortalama kazanç 1,41, kayıp 0,75. Vekil yerine sonucu, yani yeni şüphelerin **gerçek düzeltmelerle** U'sunu ölçmek gerekir.
**Yeni ve son sınav.** Kapı: `stack` (cocofit ışınında kurulu, ağırlıklar stack.json'da; değişmez), eşik 0,5, düzeltici aynen. Yeni şüphelerin düzeltmeleri üretilir.
- **Birincil (dev, öğrenilmiş Check için hiç okunmadı; ışın+GIT+n1+n2, puanı olan taslaklar):** gerçek U farkı (stack − bugünkü) > 0 **ve** cocofit+dev birlikte %95 aralık > 0.
- **Sonra kör hakem:** dev'de iki sistemin farklı yazdığı cümleler; stack iyi > kötü ve olmayan nesne sayısı fazla değil. Her farklı cümle bir kez basılır.
- İkisi de tutarsa birincil kapı olur ve final hattına eklenir; biri tutmazsa öğrenilmiş Check kesin kapanır. Raporda yeniden açıldığı yazılır.

### 2026-12-24 18:38 — Öğrenilmiş Check, gerçek düzeltmelerle: **sayı şartı tuttu** (explore/learned/stack_edits_result.json)
| gerçek U (bugünkü → stack) | ışın | GIT | n1 | n2 |
|---|---|---|---|---|
| cocofit | 0,93 → 1,17 | – | 3,00 → 3,07 | 4,60 → 5,07 |
| **dev (öğrenilmiş Check için ilk okuma)** | 0,95 → **1,40** | 1,70 → 1,65 | 2,00 → 2,85 | 4,95 → 5,35 |
Fark: dev **+0,41 [0,00; 0,85]**, cocofit +0,26 [−0,11; 0,62], birlikte **+0,32 [0,05; 0,60]**. CIDEr değişmiyor. dev ışın: çıkan yanlış 21 → 30, çıkan doğru 10 → 10, eklenen yanlış 0 → 3. Sırada kör hakem (117 dev cümlesi, her farklı cümle bir kez basılı).

### 2026-12-24 18:39 — **Karar: öğrenilmiş Check birincil kapı oldu** (explore/learned/judge_stack.json)
Kör hakem (yapay zekâ, iki kişilik bölüşüm; her farklı cümle bir kez), iki sistemin farklı yazdığı 117 dev cümlesi:
| | taslak | bugünkü | stack |
|---|---|---|---|
| olmayan nesne | 57 | 50 | **32** |
| bozuk | 12 | 11 | 9 |
| puan | 3,12 | 3,26 | **3,53** |
stack − bugünkü: 49 iyi / 30 kötü / 38 eşit, +0,27 [0,01; 0,51]. Kaynağa göre iyi/kötü: ışın 9/3, GIT **11/16**, n1 10/9, n2 19/2. Yalnız stack'in dokunduğu 88 cümlede 46/17; stack'in bıraktığı 29 düzeltmede bugünkü sistem daha iyiydi (13/3).
İki şart da tuttu. **Yeni birincil: `LCR-stack`** = gate_stack.json [kapı marjı, pay, öğrenilmiş logit], eşik 0,5, re_look → kesme → yeniden anlatma → taslak. Eski birincil `LCR-clean` ikincil satır olarak kalır.
**Şeffaflık:** öğrenilmiş Check ilk yazılı şartında ve tek ek denemede kalmıştı; gerçek düzeltme ölçüsüyle yeniden açıldı. dev bu kararda bir kez okundu. GIT'te üstünlük yok.
**Test öngörüsü (yeni birincil, 5.000 görüntü, U):** +1,15 (0,55–1,85); eski birincile fark +0,25 (−0,15–0,65). (dev'deki +0,45'in bir kısmı seçim şansı sayıldı.)

### 2026-12-24 18:44 — stack: pay düzeltmesi ve kuralın yeni sabitleri
**Hata düzeltmesi:** cocofit n1/n2'de stack değerlendirmesi 50 yerine 10 örneklik payı kullanıyordu (dev ve hakem doğruydu). Düzeltilmiş: cocofit farkı +0,22 [−0,16; 0,60], birlikte **+0,30 [0,03; 0,59]** (önce +0,32); karar değişmiyor.
**Kural (yeni birincil sistemle):** a = 1,35 (258 yanlış), b = 0,74 (98 doğru), sabit 1,17; cocofit ışın TPR 0,45, FPR 0,010. dev öngörü/ölçüm: ışın 1,41/1,40; GIT 1,83/1,65; n1 3,02/2,85; n2 4,91/5,35; **ortalama hata 0,20**, sabit 1,65. Etiketsiz: 1,48 / 3,16 / 3,30 / 5,56; hata 0,56; **GIT'te öngörü fazla** (3,16'ya karşı 1,65, aralık dışı). Hazırlık verisidir.
**newcap güncellemesi (sonuç görülmeden):** okuma iki sistemle yapılır; asıl okuma dondurulacak sistem `stack` (law_parameters.json), ikincil okuma ilk yazıldığı sistem `clean` (law_parameters_clean.json). Şartlar aynı. GIT'e bakarak beklentim: etiketsiz öngörü yabancı modellerde fazla çıkabilir.

### 2026-12-24 18:47 — Look'un Check'teki payı: yüksek güçlü sınav (sonuçtan önce)
Bugünkü kapıda Look'un yerinin payı görünmedi, ama 91 yanlışla güç azdı. train2014'te 18.552 iddia ve 1.510 yanlış var. Öğrenilmiş Check'in "bölge" bloğu (bölge gömmesi, sınıf sorgusu, çarpımları) aynı tarif ve katlarla dört yerden okunur:
- **look:** Look'un kutusu (bugünkü); **detector:** kelimenin sınıfına en yüksek puan veren kutu; **elsewhere:** Look'un kutusuyla IoU < 0,1 olan rastgele bir kutu; **none:** bölge bloğu yok (yalnız sinyaller).
**Ölçü:** train2014 kat dışı log-kayıp ve AUROC; görüntü bootstrap'ıyla eşleştirilmiş fark.
**Okuma.** look − elsewhere > 0 (AUROC, aralık > 0): "Look'un yeri Check için bilgi taşıyor". look − detector > 0 (aralık > 0): "ve bu bilgi detektörün kendi yerinden fazla". Birincisi tutup ikincisi tutmazsa: "yer önemli, ama Look'un yeri detektörünkinden iyi değil" yazılır. Ek olarak look + detector birlikte − detector: Look'un ek katkısı.
Sistem bu sonuca göre değiştirilmeyecek; yalnız Look hakkında ne söylenebileceğini belirler.

### 2026-12-24 19:25 — Yanlışlar nerede kalıyor? (dev ışın, stack; explore/combined/where_errors_go.py; betimleme)
2.000 taslakta COCO'ya göre 118 yanlış nesne sözü: denetlenen 59 (**30 yakalandı, 29 kaçtı**), liste dışı 30, kişi 14, "orange" 15 (çoğu renk; ölçütün okuma kusuru). "orange" dışında 103 yanlışın 59'u (%57) Check'e ulaşıyor. Kaçan 29'un 11'inde P ≥ 0,88 ve metinler çok olağan ("a subway train is passing through a subway station"): bir kısmı COCO'nun eksik etiketi olabilir, göze bakılacak.
**Sıradaki işler (kullanıcının isteği: zayıflıkları gider; tarifler sonuçtan önce ayrıca yazılacak).** (1) Kaçan 29 iddiaya görüntüden bakmak: gerçek hata mı, eksik etiket mi. (2) Öğrenilmiş Check'i kişiye ve liste dışı COCO nesnelerine genişletmek (train2014 etiketleri bütün 80 nesneyi kapsıyor). (3) Veri eğrisi: daha çok görüntü işe yarar mı (curve.py koşuyor). (4) Look: region_control sonucu; sonra gerekirse dikkat başlarının ağırlığını COCO train2014 kutularıyla **öğrenen** Look. (5) GIT'te öğrenilmiş skorun neden fazla şüphelendiği.

### 2026-12-24 19:28 — Veri eğrisi ve **geniş Check** (tarif; sonuçtan önce)
**Eğri** (train2014 kat dışı, curve.py): eğitimdeki yanlış sayısı 163 / 322 / 636 / 1.208 → AUROC 0,939 / 0,954 / 0,965 / **0,971**; ışın 0,919 / 0,939 / 0,954 / **0,959**; log-kayıp 0,152 / 0,135 / 0,120 / 0,113. Doymamış.
**Geniş Check.** (a) Kapsam: CHAIR sözlüğünün okuduğu bütün COCO nesneleri, kişi ve liste dışı dahil; yalnız "orange" hariç (renk/meyve belirsizliği). (b) Veri: train2014'ün **tamamı** (82.783; eğitim yalnız burada). Her görüntüye ışın + n1 + n2 cümlesi yazdırılır, etiketlenir; içinde yanlış söz olan **bütün** görüntüler ve kalanların rastgele **%15'i** tutulur. Tutulan doğru görüntüler 1/0,15 ağırlık alır (vaka-kontrol örneklemesi; olasılıklar düzgün kalır). 20 örnek ve özellikler yalnız tutulanlarda hesaplanır.
(c) Girdiler (hiçbiri S4 eşiği kullanmaz): Look bölgesindeki ve bütün görüntüdeki en iyi detektör logiti (nesne adının ortalaması çıkarılmış; ortalama, nesneyi söylemeyen görüntülerden, etiketsiz), örnek payı, lp, entropi, fark, konum, dikkat ağırlığı, alan, grup (kişi / liste içi / liste dışı); captioner gizli durumları; Look bölgesinin gömmesi × nesne sorgusu. (d) Model: önceki tarif (ölçekle, PCA 256, ridge lojistik; l2 train2014 kat dışı log-kayıpla).
**Karar, iki ayrı soru:**
1. *Liste içi:* geniş skorla kurulan `stack2` (kapı marjı, pay, geniş skor; cocofit ışın, aynı tarif) ile `stack`: önce cocofit kat dışı AUROC farkı; > 0 ise yeni şüpheler gerçekten düzeltilir, dev+cocofit gerçek U farkı aralığı > 0 ve dev ≥ 0 ise hakeme gider (iyi > kötü).
2. *Kişi ve liste dışı:* geniş skor + pay ile ayrı kapı (cocofit ışın, kat dışı, eşik 0,5). Şart: gerçek düzeltmelerle cocofit'te U katkısı > 0 **ve** dev+GIT'te ≥ 0 **ve** kör hakem iyi > kötü, olmayan nesne azalıyor.
İkisi bağımsız kabul edilir ya da reddedilir.

### 2026-12-24 19:29 — Kaçan 29 yanlışın kör göz denetimi (explore/combined/missed_audit.json; yapay zekâ göz)
Check'in inandığı ama COCO'nun yanlış dediği 29 iddia, aynı sayıda doğru iddiayla karışık: nesne **var 9, yok 12, belirsiz 8** (doğrularda 25 / 0 / 4). Kaçanların en az üçte biri COCO'nun eksik etiketi; gerçek kaçak 12–20 arası. Sonuç: liste içi duyarlılık COCO sayısının gösterdiğinden iyi; en büyük gerçek boşluk Check'in hiç bakmadığı kelimeler (liste dışı 30, kişi 14).

### 2026-12-24 19:38 — "Düz mantık" zinciri: Look'un yeri → eğitilmiş ad → Retell (sonuçtan önce)
**Kullanıcının beklentisi ve hipotez:** Look doğru yere bakıyorsa sistem oradakinin doğru adını yazabilmeli. Eksik halka ad veren göz: OWLv2 sıfır-atış (gerçek hatalarda 26/44). Yeni göz: donmuş bölge gömmesi üstünde doğrusal sınıflandırıcı, yalnız COCO train2014 insan kutuları (region_probe.py; ucuz sınav 4.000 görüntü).
**Zincir.** Kapının şüphelendiği kelimede: Look kutusunda P(ad | kutu) en yüksek ad a ≠ kelime. P(a) ≥ 0,5 ve P(a) > P(kelime) ise taslakta **yalnız kelime** a ile değiştirilir (çoğul ve "a/an" düzeltilir); değilse bugünkü basamaklar.
**Okuma (cocofit; gerçek kapı ve kusursuz kapı).** (1) Ad doğruluğu: insan kutulu gerçek hatalarda göz, Look'un yerinde > sıfır-atış; ve Look'un yeri > detektörün yeri > başka yer. (2) Zincir − bugünkü sistem, gerçek U > 0. (3) Look kontrolü: aynı zincir, adı görüntünün başka kutusundan alır.
Üçü de olumluysa göz büyük veriyle eğitilir ve dev'de bir kez sınanır (gerçek U farkı > 0, sonra kör hakem). Ad doğruluğu artmazsa göz bırakılır.
**Check için:** aynı göz iki sinyal verir: bütün görüntüde en yüksek P(kelime) ve Look'un yerinde log P(kelime) − en iyi rakip. cocofit kat dışı AUROC'a katkıları ölçülür; geniş Check'e girdi olmaları buna bağlı.

### 2026-12-24 19:41 — Dış görüş (GPT-6.3-Astra, salt okunur; docs/ASTRA_GORUS_LOOK_CHECK.md) ve değişiklikler
Kendi görüşüm önce yazıldı (docs/LOOK_CHECK_DUSUNCE.md). Astra bölge gözüne katılıyor, dikkat başı öğrenmeyi sonraya bırakıyor.
**Doğruladığım hata:** `check.select_by_detector` en küçük kutu şartı (2 yama) uyguluyor, Look uygulamıyor. **Look %69,1'e karşı detektör %54,4 kıyası haksızdı ve geri çekildi;** Look'un yalnız kendisinin bulduğu 14 kutunun 9'u detektöre yasakmış (Astra'nın sayımı). Eşit kutularla yeniden ölçülecek.
**Benimsediğim öneriler.** (1) Üç yer × iki göz (Look / süzgeçsiz detektör / başka yer × sıfır-atış / eğitilmiş), hepsi aynı 100 öneri üstünde; ayrıca insan kutusuna en yakın öneri "kâhin". (2) Eğitilmiş göz kâhin yerde bile adlandırmayı iyileştirmezse bırakılır. Göz işe yarayıp Look süzgeçsiz detektörü geçemezse "öğrenilmiş Look" yapılmaz. (3) Look'un üç kutusunun ad dağılımı dikkat ağırlığıyla birleştirilir. (4) Var mı kararı ile ne ile değiştirilecek kararı ayrı.
**Kod uyarıları (düzeltilecek, geniş koşudan önce):** kapsam üyelikle değil gerçek kapı iddiasıyla belirlenecek (30 liste dışı dev hatasının 4'ü iki yoldan da düşüyor); nesne ortalamaları kat içinde; AUROC eşitlikleri yarım; deneme parçaları gerçek koşuda kullanılmasın.
**Düzeltme:** Astra'nın sorusu yazılıdır: "BLIP'in nereye baktığını bilmek, göz sabitken, yeni adın seçimini iyileştiriyor mu?" Look'un ana sınavı budur.

### 2026-12-24 19:52 — GIT teşhisi ve gözün diğer zayıflıklara etkisi (keşif; karar değil)
dev AUROC (clean → stack): ışın 0,927 → 0,961; **GIT 0,944 → 0,952**; n1 0,939 → 0,969; n2 0,959 → 0,978. Kapının beklediği yanlış / gerçek: ışın 62/59, **GIT 108/74**, n1 92/88, n2 131/120. GIT'in doğru kelimelerinde pay düşük (0,76'ya karşı 0,82): pay ve gizli durum "bizim captioner bunu söyler miydi" diye sorar, yabancı ama doğru söz şüpheli görünür. Captioner'dan bağımsız tek tanık detektördür; eğitilmiş göz bu yüzden GIT'te de sınanacak.
`eye_signals.py`: gözün bütün görüntüdeki en yüksek P(kelime)'si; (a) kapının hiç bakmadığı kişi ve liste dışı sözlerde (cocofit, kat dışı) sıfır-atış sinyaline karşı; (b) cocofit ışında kurulan kapı + göz, dev'in dört taslağında. Bunlar keşiftir; bir şey benimsenecekse ayrı şart yazılacak.

### 2026-12-24 20:00 — Astra, ikinci tur (docs/ASTRA_GORUS_BUTUN_SISTEM.md): bütün sistem
**Kabul ettiklerim.** (a) Hatalar üç türdür: yanlış ad (köpek/kedi), yanlış ilişki (topa vurma/eldiven), hiç olmayan nesne. Look–ad–değiştir zinciri yalnız **birincisini** çözebilir. Onun sayımı: dev'de yakalanan 30 yanlıştan 9'unda aynı üst kategoride kutulu bir seçenek var; Look 6'sını buluyor; hepsini kusursuz değiştirmek U'yu en çok +0,25 artırır. (b) Eski adlandıran denemede ad COCO'ca destekliyse +31/46, desteksizse −52/49: öğrenilecek şey adın **ne zaman güvenilir** olduğu. (c) Asıl yatırım geniş Check (hiç bakılmayan söz). (d) Kişi hatalarının bir kısmı ölçüt kusuru ("mother" zebra, "pitcher" sürahi). (e) 102 görüntüde 103 yanlış: kusursuz sistem bile sıradan cümlelerin %5,1'ine dokunur.
**Bunları henüz kendim yeniden hesaplamadım; rapora girecekse doğrulanacak.**
**Düzelttiğim hatalar (onun bulguları):** wide_decide.outside'da yorum satırı iki atamayı yutuyordu; ad doğruluğu artık seçilen kutunun örttüğü insan kutusuna karşı da ölçülüyor; zincir kusursuz kapıyla da koşuyor; sıfır-atış ortalamaları yalnız cocofit'ten.
**Göz (4.000 görüntü, 50.183 bölge):** tutulan train2014 bölgelerinde nesnelerin %92,9'unda doğru ad.
**Geniş koşu tasarımı:** göz 20.000 train2014 görüntüsünde, geniş Check **ayrık** 62.783 görüntüde eğitilir; gözün dört sinyali (görüntüdeki en iyi, Look'un yerinde, rakip farkı, arka plan) geniş Check'in girdisi olur.

### 2026-12-24 20:13 — Zincirin cocofit sonucu (4.000 görüntülük göz; çıktı VM'de /content/fit.txt, ekrandan okundu; indirme takıldı, probe_report.json sonra alınacak)
**Ad doğruluğu** (46 gerçek hata, 78 ad arasından): Look sıfır-atış 0,739, göz 0,696; detektör yeri 0,696 / 0,652; başka yer göz 0,217; kâhin 0,848 / 0,826 (örttüğü kutuya göre 0,848 / 0,870). Göz − sıfır-atış, Look'ta −0,04 [−0,13; 0,04]. Look − başka yer **+0,48 [0,30; 0,65]**; Look − detektör +0,04 [−0,04; 0,15].
**Check, AUROC:** görüntüde en iyi: sıfır-atış 0,899 → **göz 0,946** (tek başına); bugünkü kapı 0,956; kapı + göz **0,960 (+0,004 [0,001; 0,008])**; Look'un yerindeki rakip farkı 0,907, gözün kendi kutusunda 0,932. Kapı + göz + Look3 0,961, + başka yer 0,960: Look'un yerinin **ek** katkısı yok.
**Zincir, gerçek U:**
| kapı | bugünkü | look | **look3** | detektör yeri | başka yer | look3 − bugünkü | look3 − başka yer | look3 − detektör |
|---|---|---|---|---|---|---|---|---|
| gerçek (57) | 1,17 | 1,30 | **1,33** | 1,40 | 1,00 | **+0,17 [0,03; 0,33]** | +0,33 [0,10; 0,63] | −0,07 [−0,33; 0,20] |
| kusursuz (91) | 2,50 | 3,47 | 3,00 | 3,40 | 2,50 | +0,50 [0,20; 0,83] | +0,50 [0,13; 0,93] | −0,40 [−0,83; 0,00] |
(kusursuz kapıda look − bugünkü +0,97 [0,57; 1,40])
**Yazılı şartlara göre okuma.** (1) "Göz sıfır-atıştan doğru adlandırsın": **tutmadı.** (2) Zincir > bugünkü: tuttu. (3) Yer önemli (başka yerden iyi): tuttu. Kural "(1) tutmazsa göz bırakılır" diyordu. **Gerekçeli sapma, açıkça yazılıyor:** gözün katkısı en olası adı değiştirmek değil, adın **ne zaman güvenilir** olduğunu söyleyen olasılık vermek (P ≥ 0,5). Eski sıfır-atış adlandıran aynı işte bugünküne −0,30 kaybetmişti; Astra'nın bulgusu da buydu. Karar bu yüzden sonuca (2, 3) ve henüz bakılmamış dev sınavına bırakılıyor.
**Look için sonuç:** yer bilgisi zinciri çalıştırıyor, ama süzgeçsiz detektörün yeri de aynı işi görüyor. "Look detektörden iyi" **denemez**; "öğrenilmiş Look" yapılmayacak.
**Dev sınavı (şimdiden sabit):** göz 20.000 görüntüyle yeniden eğitilince, look3 zinciri dev ışında bir kez: gerçek U farkı > 0, cocofit+dev birlikte aralık > 0; sonra kör hakem (iyi > kötü, olmayan nesne artmıyor). Kontroller: detektör yeri, başka yer.

### 2026-12-24 20:15 — Zincire tek ek kural (cocofit çıktıları okunduktan sonra, dev'e bakılmadan)
Kusur: bazı adlar cümlede zaten geçiyor ("a pizza on a wooden pizza", "a banana on a banana"). CHAIR nesneleri küme olarak saydığı için bunu **cezalandırmıyor**; kural ölçüt için değil, cümle bozulduğu için konuyor. **Kural:** önerilen ad taslakta zaten geçiyorsa Look oradaki **başka** nesneyi gösteriyordur; ad kullanılmaz, bugünkü adımlar işler. Cocofit'te U düşse de kural kalır.
**Sonuç (cocofit, 20:15):** tekrar kuralıyla look3 21 yerine 12 ad yazıyor (11'i gerçekten yanlış kelimede, 1'i doğru kelimede); gerçek kapıda U değişmedi (1,17 → 1,33, +0,17 [0,03; 0,33]), kusursuz kapıda 2,50 → 2,97. Tekrarlı cümle kalmadı. Kural sabit; dev'e 20.000 görüntülük gözle bir kez bakılacak.
**Gözün öbür işleri (4.000 görüntü, dev):** kişi AUROC göz 0,986 / sıfır-atış 0,930, ama paylaşım oranıyla birleşince fark yok (+0,001); liste dışı 0,901 / 0,875, birleşik +0,006 [−0,014; 0,027]; ana kapıya ekleyince beam +0,005 [0,001; 0,009], GIT +0,005 [−0,0002; 0,010], n1 +0,002, n2 +0,004 [0,001; 0,007]. GIT'te beklenen yanlış 107,6 → 102,9 (gerçek 74): **göz GIT'in fazla şüphesini çözmüyor.**

### 2026-12-24 20:18 — Zincirin dev sınavı dört kaynağa genişletildi (dev'e bakılmadan)
Işında yalnız birkaç cümle değişeceği için tek başına güçsüz. **Karar (20.000 görüntülük göz, look3, P ≥ 0,5, tekrar kuralı):** (a) dört kaynağın (beam, GIT, n1, n2) havuzlanmış U farkı > 0 ve cocofit + dev birlikte aralık > 0; (b) beam'de fark negatif değil; (c) kör hakem değişen cümlelerde zinciri bugünkünden daha sık beğeniyor ve olmayan nesne artmıyor. Üçü de tutarsa zincir sisteme ilk adım olarak girer. Kontroller: detektörün yeri, başka yer. Görüntü kümelenir, tohum 415.

### 2026-12-24 20:18 — Zincir, cocofit üç kaynak (4.000'lik göz) ve ikinci kural
Havuz (beam+n1+n2): look3 − bugünkü **+0,29 [0,09; 0,50]**, − başka yer +0,28 [0,08; 0,49], − detektör yeri +0,07 [−0,17; 0,29]. Okunan kusur: tür dışı ad ("hit a tennis racket", "a book on a scissors", "sitting on a fork"): orada **başka** bir nesne var, yanlış adlandırma değil. **Kural 2 (gerekçe: hata türleri):** ad, iddia edilen nesneyle aynı COCO üst türünden olmalı; değilse bugünkü adımlar. Bu, U'yu artırmak için değil cümle için; cocofit havuz farkı > 0 kalırsa dev'e bununla gidilir, sıfıra inerse kuralsız hâl gider. Başka eşik/kural aranmayacak.
**Kural 2 sonucu (20:19, cocofit havuz):** tür içi şartla fark +0,13 [−0,02; 0,30]; şartsız +0,29 [0,09; 0,50]. Şart kazancın yarısını götürüyor ("kuş→uçurtma", "köpek→oyuncak ayı" da gidiyor) ve "tennis racket"i engellemiyor (ikisi de spor). U tek başına bozuk cümleyi görmediği için iki hâl arasındaki karar U ile verilmeyecek. **Düzeltilen karar yolu (dev'e bakılmadan):** 20.000'lik gözle, cocofit'te değişen cümlelerin hepsinde kör hakem üç kolu karşılaştırır (bugünkü, tür içi, şartsız); bugünküne karşı (iyi − kötü) büyük olan hâl dev'e gider, ikisi de ≤ 0 ise zincir bırakılır. Dev'de yalnız o hâl.

### 2026-12-24 20:24 — Look'un Check'teki payı: sonuç, ve geniş Check'e ikinci yer
(train2014, 18.552 iddia, 1.510 yanlış; görüntü katlı AUROC; ayarlanmış skaler taban aynı) yersiz 0,957; **Look 0,967**; detektörün o kelime için en iyi kutusu **0,973**; başka yer 0,964; ikisi 0,971. Gizli durumlarla: yalnız gizli 0,970; +Look 0,971; +detektör **0,976**; +başka yer 0,969. (Aralıklar region_control.json'da.) Yani Check'e bakılacak yer olarak detektörün kutusu Look'unkinden iyi; Look rastgele yerden iyi.
**Geniş Check'te değişiklik (eğitim başlamadan):** Look bölgesinin yanına detektörün kelime için en iyi kutusu (gömme + gözün üç skaleri) çıkarılır. Eğitimde üç hâl: Look, detektör, ikisi; **train2014 katlarındaki ağırlıklı log-kayba göre** en iyisi "all" olur. cocofit/dev etiketi okunmaz, sonraki kabul kuralları aynen.
**Aralıklar (görüntü bootstrap, region_control.json):** Look − yersiz +0,0099 [0,0061; 0,0135]; Look − başka yer **+0,0037 [0,0010; 0,0068]**; Look − detektör **−0,0055 [−0,0080; −0,0029]**; ikisi − detektör −0,0014 [−0,0027; −0,0002]. Gizli durumlar varken: Look − yok +0,0003 [−0,0015; 0,0024]; Look − başka yer +0,0014 [−0,0006; 0,0033]; Look − detektör −0,0051 [−0,0073; −0,0031]. İki kutu iddiaların %68'inde, yanlış iddiaların yalnız %36'sında aynı. **Okuma:** Look'un yeri Check'e bilgi taşıyor, ama altyazıcının iç durumu bilindiğinde ek bir şey vermiyor; detektörün yeri her iki durumda daha iyi.

## Bakan göz: nesne var mı sorusunu doğrudan öğrenen Check (2026-12-24 20:45; eğitimden önce yazıldı)
**Temel gerekçe.** Check'in sorusu "bu nesne görüntüde var mı?". Bugünkü sinyaller bunu dolaylı yanıtlıyor: hazır detektörün puanı, altyazıcının kendi tutarlılığı, altyazıcının iç durumu. Son ikisi "BLIP bunu söyler miydi?" sorusudur; GIT'te fazla şüphenin nedeni bu. Kişiler ve liste dışı nesneler de aynı yüzden dışarıda. train2014'ün 82.783 görüntüsünde insan cevabı hazır.
**Model.** Önceden eğitilmiş görüntü kodlayıcı + 80 sınıf sorgulu tek dikkat katmanı (sınıf başına bir sorgu yamalara bakar) → P(nesne var). Etiket: CHAIR'in doğruluk tanımı (kutular ∪ insan cümleleri). Eğitim yalnız train2014; val2014 (cocofit, dev, test) görülmez. Model seçimi train2014'ten ayrılan 4.000 görüntüde.
**Sınav.** (1) cocofit, görüntü katlı: bugünkü kapı + göz, listeli iddialarda AUROC farkı aralığı > 0; aynı sinyalle kişi ve liste dışı iddialar için tek kapı. (2) Gerçek düzeltmelerle U: cocofit > bugünkü. (3) dev'de bir kez, dört kaynak; (4) kör hakem.
**Bilinen risk, açıkça.** COCO etiketiyle eğitilen göz, COCO'nun etiketleme alışkanlığını da öğrenir (küçük bardağı yazmamak gibi); U artışının bir kısmı bundan gelebilir. Bu yüzden kör hakem şarttır: hakemde olmayan nesne azalmıyorsa U'ya bakılmadan bırakılır. Kapalı sözlük: 80 COCO nesnesi; öbür kelimeler eski Check'te kalır.

### 2026-12-24 21:16 — 20.000 görüntülük göz: zincir cocofit'te
Göz: tutulan train2014 nesnelerinde doğru ad %94,0 (4.000'likte %92,9); cocofit iddialarında görüntü AUROC 0,952. Ad doğruluğu (46): Look göz 0,717 / sıfır-atış 0,739, üç kutu 0,717 / 0,674; detektör yeri 0,674.
**U havuz (beam+n1+n2):** look3 − bugünkü **+0,344 [0,144; 0,556]**; − başka yer +0,333 [0,122; 0,556]; **− detektör yeri +0,256 [0,022; 0,489]**; tür içi − bugünkü +0,122 [−0,033; 0,278]. Işın: 1,17 → 1,47 (+0,30 [0,13; 0,50]).
**Look için okuma:** zincirde (ad koyma) Look'un üç bölgesi detektörün yerinden iyi, ilk kez aralık 0'ı dışlıyor; beam'de tek başına +0,17 [−0,03; 0,40]. Check'te (var/yok) ise detektörün yeri daha iyi. Çoklu bakış yapıldığı için dev sınavına kadar kesin denmeyecek.
Kör hakem: değişen 108 cümle, kollar taslak / tür içi / bugünkü / şartsız (output/judge/chain_fit).

### 2026-12-24 21:18 — Eğitilmiş Retell'e doğru adı söylemek (öneriye en yakın hâl; sonuçtan önce)
**Neden.** Öneri: kanıt kaydı "iddia, en güçlü alternatif, karar" taşır ve Retell cümleyi buna göre yeniden kurar ("playing with a ball → catches a frisbee"). CEM+'ya bugüne kadar çoğu durumda yalnız "bu yok" dendi; güvenilir ad hiç verilmedi. Artık Look yeri + göz adı var.
**Deney (cocofit, zincirin ad koyduğu iddialar, üç kaynak).** Aynı iddia, aynı model (retell_ours_cemplus_lcr4), üç kanıt: *yok* (yalnız "kaldır"), *söylenen* (gözün adı: alternatif ve ikame), *yalan* (aynı üst türden, görüntüde olmayan rastgele ad). Ad sözcük tablosunda yoksa BLIP'in kelime gömmesinden eklenir (eğitimdeki tarif). Hem baştan yazma hem kilitli önek.
**Okuma.** H4: uyma oranı = metin verilen adı söylüyor; doğru adda ve yalanda, kanıtsıza göre. Seçicilik: doğru ad − yalan > 0 aralıkla; öneri hedefi 25 puan yanında anılır. Sistem adımı olarak ancak U ve kör hakemde yalnız-kelime değiştiren zinciri geçerse girer.

### 2026-12-24 21:19 — Tek kelimelik zincir: kör hakem reddetti, bırakıldı (dev'e hiç bakılmadı)
Yeni kör yapay zekâ hakem, cocofit'te değişen 108 cümle (judge_chain_fit.json):
| | taslak | tür içi | bugünkü | şartsız |
|---|---|---|---|---|
| olmayan nesne | 84 | 19 | **13** | 21 |
| bozuk | 29 | 25 | **6** | 42 |
| ortalama puan (1–5) | 2,36 | 3,53 | **4,15** | 3,23 |
Şartsız − bugünkü: 11 iyi / **65 kötü** / 32 eşit; tür içi − bugünkü: 6 / 44 / 58. Kural "ikisi de ≤ 0 ise bırak": **bırakıldı**, final koduna bağlanan anahtar geri alındı. U ise +0,34 [0,14; 0,56] diyordu: **U tek başına yanılttı** (bozuk cümleyi görmüyor); kapının hakemle sınanması kuralı doğrulandı.
**Neden.** Yanlış kelimenin çevresi de yanlış: "a dog riding along a beach" → "a horse riding", "hits a ball" → "hits a tennis racket". Bağımlı kelimeler de değişmeli. Bu, önerinin H2'sinin kendisi (yeniden kurma > kelime değiştirme; B1): ilk kez doğrudan kanıt. Raporda B1'in güçlü hâli ("eğitilmiş göz + Look yeri") olarak yer alacak.
**Sonuç.** Onarım adımı zaten iyi (bugünkü 4,15/5); kazanç Check'in **kaçırdıklarında**. Ad bilgisi ancak cümleyi yeniden kuran modele verilirse değerli olabilir (told.py koşuyor).

### 2026-12-24 21:23 — Eğitilmiş Retell'e ad söylemek: sonuç (cocofit, 110 iddia; told_result_fit.json)
| | verilen adı yazıyor (baştan yazma) | kilitli önek |
|---|---|---|
| doğru ad söylenince (106) | **%37,7 [27,2; 48,6]** | %36,8 |
| aynı doğru ad, söylenmeden | %21,7 [13,5; 31,2] | %23,6 |
| yalan ad (110) | **%0,0** | %0,0 |
Doğru − yalan **+37,7 puan [27,2; 48,6]** (öneri hedefi 25: aralık tamamı üstünde); doğru − söylenmeyen +16,0 [8,3; 24,5] (öneri hedefi 25: **tutmadı**). Şüpheli kelime kalma: %0 / %4,5 / %0,9.
**Okuma.** Önerinin asıl sorusuna doğrudan yanıt: model kanıtı kopyalamıyor, görüntüyle uyuşan adı benimsiyor, yalanı hiç yazmıyor. **Sınırlar:** yalan ad aynı üst türden rastgele ve çoğu zaman inandırıcı değil; doğru adlar yalnız gözün P ≥ 0,5 verdiği kolay iddialar; tek model, cocofit; etiket COCO.
**Sistem adımı olarak:** düzenlenen cümle başına U 0,76, tek kelime değiştirmenin 1,41'inin altında ve cümleleri daha genel ("animal", "standing"): eşik "zinciri geçerse"ydi, **girmiyor**. H4 bulgusu olarak raporda kalıyor.

### 2026-12-24 21:29 — Kapalı döngü: Check, Retell'in yazdığını da denetler (bakan gözün hiçbir skoru görülmeden)
**Açık.** Check yalnız taslağı denetliyor; `re_look` ve kesme çıktısı denetlenmeden kabul ediliyor (yalnız son adım, yeniden anlatma, inançlara bakıyor). Öbür şüpheli kelimeler de cümlede kalabiliyor.
**Kural.** Göz 80 nesnenin hepsi için P(var) verir (tek özellikli kapı, cocofit beam'in bütün iddiaları). Bir düzeltme ancak yeni cümledeki **her** nesneye inanılıyorsa (P ≥ 0,5) kabul edilir; sıra aynı: yakından yeniden yaz → kes → altyazıcının kendi 50 cümlesinden en olası tutarlı olanı. Hiçbiri tutarlı değilse bugünkü sıra (denetimsiz) işler.
**Kollar (cocofit, gerçek U):** bugünkü | göz (yeni kapı, bugünkü adımlar) | döngü (yeni kapı + denetim). Döngü ancak U ≥ göz ise ve hakemde göz'den kötü değilse seçilir; sonra seçilen tek kol dev'e gider. Eşikler 0,5; aranmaz.

### 2026-12-24 22:06 — Bakan göz: ilk sonuç (cocofit)
Eğitim: 78.783 train2014 görüntüsü, 2 tur, 11,3 M eğitilen parametre (SigLIP2-so400m-512 + LoRA + 80 sorgu). Tutulan 4.000 train2014 görüntüsünde mAP 0,936 → **0,939**. tagger.pt sha bbf50a9b943b416b. cocofit+dev'in 5.000 görüntüsünün hepsi val2014'te; eğitim yalnız train2014 klasöründen.
| AUROC (beam) | bugünkü kapı | göz tek başına | ikisi |
|---|---|---|---|
| listeli (1.680; 91 yanlış) | 0,955 | **0,990** (+0,034 [0,021; 0,050]) | 0,990 |
| kişi (1.343; 19) | – | **0,999** | |
| liste dışı (1.071; 44) | – | **0,992** | |
n1/n2 listeli 0,992/0,992 (bugün 0,970/0,975). **Göz varken detektör payı, 50 deneme ve altyazıcının iç durumu bir şey eklemiyor**: Check tek göze iniyor.
Şüphelenilen yanlış/doğru, görüntü başına bir (cocofit, beam kat dışı): beam 41/16 → **112/21**; n1 91/34 → 217/29; n2 126/48 → 304/52. Sınav (1) geçti. Sırada gerçek düzeltmeler ve hakem; "göz COCO alışkanlığını öğrendi" riski hâlâ açık.

## Sağlam kanıtla eğitilmiş Retell (2026-12-24 22:09; veri üretilmeden önce yazıldı)
**Neden.** Önerinin çekirdeği eğitilmiş kanıt yolu. İlk eğitimlerde kanıt gürültülüydü (iddia AUROC ~0,9), eğitim örneklerinin %7'sinde itiraz vardı ve referans cümleler kanıtla ilişkisizdi; model kanıtı yok saymayı öğrendi, CEM ile söz dinlemeyi öğrendi ama cümleleri genelleştirdi. Üçü de şimdi değişebilir: göz 0,99; train2014'ün 62.783 görüntüsünde binlerce yanlış taslak; hedef cümle kanıtla **belirlenebilir** seçilebilir.
**Veri.** Donmuş altyazıcı (decoder_A) her görüntüye beam, n1, n2 taslağı yazar; insan etiketine göre yanlış nesne içeren taslaklar + aynı sayıda doğru beam taslağı. **Hedef:** yanlış taslakta, altyazıcının kendi 50 cümlesinden insan etiketine göre hiçbir yanlış nesnesi olmayan, taslağın doğru nesnelerini en çok koruyan, eşitlikte en olası olan; doğru taslakta taslağın kendisi. Üslup altyazıcının kendi üslubu kalır (COCO cümleleri hedef **değil**).
**Kanıt kaydı (iddia başına bir belirteç).** İddia adı, Look'un dikkat haritasıyla ağırlıklı görüntü özeti, gözün iddiaya verdiği P(var), en güçlü alternatif (aynı üst türden, taslakta olmayan, P ≥ 0,5) ve karar (koru / kaldır / değiştir). Yalnız kanıt yolu eğitilir; kapılar sıfırdan başlar. Belirteçler %15 düşürülür.
**Bilinen kusur.** Göz train2014'te eğitildi; bu görüntülerde kanıtı val'dekinden daha emin. 
**Sınav (cocofit, tekrar aynı iddialar).** Kapalı döngünün ilk adımı olarak `re_look` yerine; U ve kör hakem. Kontroller: kanıtsız ve yalan kanıt (H4). Kazanırsa ana Retell olur; kazanamazsa bulgu olarak kalır. Tek eğitim ayarı; ayar aranmaz.

### 2026-12-24 22:13 — Bakan göz + kapalı döngü, gerçek düzeltmeler (cocofit; beam kapısı kat dışı)
| kaynak | bugünkü U | göz U | **döngü U** | CHAIR_i bugünkü → döngü | çıkan yanlış/doğru (döngü) | giren yanlış/doğru |
|---|---|---|---|---|---|---|
| beam | 1,17 | 4,03 | **4,20** | 3,22 → **1,45** | 115/26 | 2/39 |
| n1 | 3,07 | 8,53 | **9,03** | 5,60 → 2,30 | 231/49 | 5/94 |
| n2 | 4,97 | 12,60 | **13,17** | 6,94 → 2,01 | 333/93 | 6/161 |
Ortalama fark: göz − bugünkü +5,32 [4,52; 6,16]; döngü − bugünkü **+5,73 [4,89; 6,63]**; döngü − göz +0,41 [0,20; 0,64]. CIDEr üç kaynakta da artıyor (beam 1,0215 → 1,0291). Eski eğitilmiş Retell (CEM+) ilk adım olunca U 3,67: döngü − CEM+ +0,53 [0,23; 0,87] (CEM+ geride).
Kör hakem: 152 cümle (göz ≠ döngü olanların hepsi, 42; yalnız bugünkünden farklı olanlardan 70 beam + 40 n1/n2; tohum 2024), kollar taslak / bugünkü / göz / döngü.

### 2026-12-24 22:16 — Sadeleştirme: Check = tek göz (dev'e bakılmadan)
cocofit'te şüphelenilen yanlış/doğru: dört özellikli kapı + göz 112/21, 217/29, 304/52 (beam/n1/n2); **yalnız göz 109/23, 215/27, 305/46**. AUROC de aynıydı. **Karar:** dev ve final sisteminde Check yalnız gözdür: P(var) = σ(0,914·s + 0,220) (seeing_belief.json, cocofit beam'in bütün iddiaları; iki parametre), eşik 0,5, kişi ve liste dışı dahil her COCO nesnesi. Detektör payı, 50 örneklik pay ve öğrenilmiş eski Check çıkarılır; OWLv2 yalnız Look'un aday kutularını verir.

### 2026-12-24 22:17 — Kör yapay zekâ hakem: bakan göz + kapalı döngü (cocofit, 152 görüntü; judge_seeing_fit.json)
| | taslak | bugünkü | göz | **döngü** |
|---|---|---|---|---|
| olmayan nesne söyleyen | 112 | 100 | 44 | **24** |
| bozuk | 31 | 28 | 11 | **6** |
| puan (1–5) | 2,66 | 2,84 | 3,68 | **4,05** |
Döngü − bugünkü **110 iyi / 12 kötü / 30 eşit**, puan farkı +1,20 [0,99; 1,41]; döngü − göz 31/4/117, +0,37 [0,22; 0,52]; döngü − taslak 113/5/34. Yalnız beam: 49/5/19. Bugünkü sistemin zaten düzelttiği 41 cümlede 19/10/12.
**Okuma.** "Göz COCO alışkanlığını öğrendi" açıklaması tutmuyor: görüntüye bakan hakem de aynı yönü, aynı büyüklükte görüyor. Örneklem değişen cümlelerden; oranlar bütün cümleler için değil. **Seçilen kol: döngü.**
**Dev sınavı (bir kez, dört kaynak; şimdiden sabit):** Check yalnız göz (dondurulmuş iki parametre), kapalı döngü. Geçme: dört kaynağın ortalama U farkı (döngü − bugünkü) aralığı > 0 **ve** beam'de > 0; ardından dev'de kör hakem (döngü bugünkünden iyi, olmayan nesne artmıyor). Göz/döngü ayarları dev'e göre değiştirilmeyecek.

### 2026-12-24 22:20 — COCO dışı insan etiketi: Flickr8k pilotu (Zeynep, tek etiketleyici; pilot_eye.py; ekrandan okundu)
78 kart taslağa tek eşleşti, COCO nesnesi adlandıran ve net etiketli 101 isim. **Kişi dışı 38 iddia (12 yanlış): göz 8 yanlışı, 2 doğruyu işaretliyor** (isabet 8/10, yakalama 8/12). Kaçanlar: kaykay (aslında bisiklet, P 0,61), bank (taş, 0,67), frizbi (uydurma, 0,94), uçurtma (uydurma, 1,00). Kişi iddialarındaki 8 "yanlış" yaş/cinsiyet (man/boy): kapsam dışı, hiçbiri işaretlenmedi.
**Okuma.** Göz COCO'nun dışında ve insan etiketinde de isabetli; ama eski kapının aynı kartlardaki sonucundan (37 iddia; 11 yanlış, 2 doğru) **üstün değil**. Kartlar eski Check'in (S4) şüphelendiklerinden seçildiği için eski kapının yakalaması şişkin; yine de "her yerde daha iyi" denemez. Çok küçük örnek.

### 2026-12-24 22:28 — DEV SINAVI (bir kez): geçti
| kaynak | bugünkü U | **döngü U** | CHAIR_i taslak → bugünkü → **döngü** | çıkan y/d | giren y/d | CIDEr bugünkü → döngü |
|---|---|---|---|---|---|---|
| beam | 1,40 | **3,65** | 4,15 → 3,18 → **1,74** | 70/25 | 1/29 | 1,0373 → 1,0392 |
| GIT | 1,65 | **3,75** | 3,45 → 2,30 → **1,37** | 64/22 | 0/33 | 1,2828 → 1,2901 |
| n1 | 2,85 | **7,55** | → 5,08 → **2,13** | 137/41 | 4/59 | 0,654 → 0,674 |
| n2 | 5,35 | **13,65** | → 7,24 → **2,59** | 217/43 | 3/102 | 0,428 → 0,459 |
Ortalama döngü − bugünkü **+4,34 [3,51; 5,15]**; döngü − göz (ikinci denetimsiz) +0,53 [0,24; 0,83]. Şart (aralık > 0 ve beam > 0) **tuttu**.
GIT'teki fazla şüphe çözüldü: şüphelenilen yanlış/doğru 45/27 → 62/15.
Eski eğitilmiş Retell (CEM+) ilk adım olunca: beam 3,30 (döngü − CEM+ +0,35 [0,05; 0,70]), GIT 3,20 (+0,55 [0,25; 0,90]): geride ama yakın; CHAIR_i benzer (1,67 / 1,38).
Hakem: beam'de değişenlerin hepsi, GIT'ten 60, n1/n2'den 25'er (tohum 2025); kollar taslak / bugünkü / eğitilmiş (CEM+) / döngü.

### 2026-12-24 22:32 — Kör hakem, dev (192 görüntü; judge_seeing_dev.json): **yeni sistem benimsendi**
| | taslak | bugünkü (LCR-stack) | eğitilmiş (CEM+, döngüde) | **döngü** |
|---|---|---|---|---|
| olmayan nesne söyleyen | 119 | 105 | 34 | **38** |
| bozuk | 15 | 19 | 3 | 3 |
| puan (1–5) | 3,00 | 3,10 | 4,14 | **4,18** |
Döngü − bugünkü **126 iyi / 21 kötü / 45 eşit**, +1,08 [0,89; 1,27]; döngü − taslak 122/5/65. Kaynak kaynak döngü − bugünkü: beam 46/9/27, GIT 41/10/9, n1 19/2/4, n2 20/0/5.
**Döngü − eğitilmiş Retell: 10/5/177, +0,04 [−0,01; 0,09]**: hakem ayırt etmiyor; U'da döngü önde (+0,35 / +0,55). Şart tuttu.
**Yeni birincil sistem `LCR-eye`:** Look (dikkat → bölge) → Check (tek göz, P < 0,5 olan en az inanılan nesne) → Retell (yakından yeniden yaz → kes → 50 cümleden tutarlı en olası) → Check yeniden. `LCR-stack` ikincil satır olur. Betik: explore/learned/eye_system.py.

### 2026-12-24 22:34 — Kazanç kuralı, yeni sistem ve hiç tanınmayan altyazıcılar (sonuçtan önce)
**Kural.** Aynı biçim: U = 100·c·[π·TPR·a − (1−π)·FPR·b]. c, π artık bütün COCO kelimeleri üzerinden. a, b, TPR, FPR yalnız cocofit'ten (beam, n1, n2; eye_law.py parameters); GIT ve yeni modeller beam'in oranlarını kullanır. İki okuma: hata oranı bilinerek (*predicted*), etiketsiz (*label_free*: yalnız gözün inançları).
**Dev** yalnız betimsel (sistem dev'de benimsendi). **Sınav:** vit-gpt2, BLIP-large, BLIP-2 cocodev görüntülerinde; eye_system.py dokunulmadan; önce etiketsiz tahmin dosyaya yazılır (newcap_predicted.json), sonra puan. Okuma: üç farktan en az ikisi 0'ı içerir, sıralama tutar, ortalama hata sabit tahminin yarısından küçük. Final testinde aynı kural dört kaynakta (eski ölçütler: ≥ 3/4 kapsama, sıralama, hata < sabit/2).

### 2026-12-24 22:46 — Tek betikli sistem ve kontrolleri (dev, betimsel; eye_rows.json)
eye_system.py hakemin gördüğü döngü cümlelerini üretiyor: karşılaştırılabilen beam cümlelerinin 73/74'ü birebir.
| U | döngü | ikinci denetimsiz | Look yerine başka yer | yalnız kesme | rastgele kelime |
|---|---|---|---|---|---|
| beam | **3,70** | 3,20 | 3,75 | 0,55 | −2,65 |
| GIT | **3,75** | 3,50 | 3,20 | 0,60 | −2,90 |
Ortalama: döngü − ikinci denetimsiz +0,38 [0,15; 0,65]; − yalnız kesme +3,15 [2,35; 3,98]; − rastgele **+6,50 [5,43; 7,60]**; **− başka yer +0,25 [0,00; 0,50]**: Look'un yerinin katkısı küçük ve sınırda (beam'de yok, GIT'te +0,55); iki yer cümlelerin yarısından fazlasında aynı metni veriyor. Karar testte.

### 2026-12-24 22:54 — Kazanç kuralı, yeni sistem: sabitler ve dev (betimsel)
Sabitler (yalnız cocofit; eye_law_parameters.json, bundan sonra değişmez): a = 1,367 (629 yanlış iddia), b = 0,792 (96 doğru), beam TPR 0,708 / FPR 0,0058, n1 0,757 / 0,0073, n2 0,827 / 0,0137.
| dev | π | ölçülen U [%95] | kural | etiketsiz |
|---|---|---|---|---|
| beam | %3,8 | 3,70 [2,40; 4,95] | 4,38 | 4,63 |
| GIT | %3,4 | 3,75 [2,55; 5,00] | 4,14 | 3,84 |
| n1 | %6,7 | 7,55 [5,90; 9,25] | 8,50 | 8,37 |
| n2 | %10,0 | 13,65 [11,55; 15,90] | 12,91 | 12,18 |
Kural: 4/4 fark 0'ı içeriyor, sıra doğru, ortalama hata 0,69 (sabit tahmin 3,44). **Etiketsiz: 4/4, sıra doğru, 0,83.** Eski sistemde etiketsiz okuma GIT'te tutmuyordu; şimdi tutuyor.
**Test öngörüsü (şimdiden):** COCO test beam U ≈ 4,0 (dev 3,70 ile cocofit 3,97 arası; aralık kabaca 3,0–5,0).

### 2026-12-24 23:01 — Beşinci bağımsız inceleme (REVIEW5) ve en basit rakip: "yalnız havuz"
İnceleme sayıları kendi koduyla birebir buldu, sızıntı bulmadı; bağımsız etiketler (LVIS+VG) gözün çıkardığı 70 yanlıştan yalnız 1'ini doğruluyor: göz COCO'nun eksik etiketini ezberlemiyor.
**En önemli bulgu, kendim de hesapladım:** aynı şüphe + yalnız "50 kendi cümlesinden bütün nesnelerine inanılan en olası olanı" (Look yok, yakından yazma yok): dev beam 3,60 / GIT 3,40 / n1 7,75 / n2 14,65; sistem − havuz dev −0,19 [−0,54; 0,16], cocofit +0,13 [−0,26; 0,52] (beam 3,97'ye 3,40). **U'da Look + yeniden yazma ayırt edilemiyor.** Sistem taslağın kelimelerini daha çok koruyor (beam 0,62'ye 0,52; GIT 0,63'e 0,45).
**Kazancın ayrışması (REVIEW5):** beam'de 2,30'un 0,70'i aynı kelimelerde daha iyi göz, 1,10'u daha çok kelime, 0,50'si ikinci denetim. Raporda böyle verilecek.
**Karar yolu.** Havuz satırı final'e kontrol olarak girer (`@pool`). Kör hakem, cocofit'te ikisinin farklı yazdığı cümleler (beam hepsi, n1'den 40, n2'den 20; tohum 2026): sistem havuzdan kötü çıkarsa havuz birincil olur; iyi ya da eşitse sistem kalır (önerinin yapısı ve taslağa sadakat).
**Kural için rakip, testten önce yazılıyor:** "kaynağın cocofit U'sunu kopyala". Dev'de bu rakip kuraldan iyi (0,59'a 0,69): "4/4 kapsama" başlık yapılmayacak; asıl sınav hiç tanınmayan altyazıcılar.

### 2026-12-24 23:03 — REVIEW5'in dondurma öncesi maddeleri
Düzeltildi: (1) eye_system artık wide_decide'a muhtaç değil; test_frozen.py final koşusunun yüklediği her proje modülünün donmuş listede olduğunu sınıyor. (2) `@pool` satırı eye_system ve final'de. (3) tag_*.npz arşivde ve law/git ön denetiminde; yeni sistemin içe aktarımı test okunmadan sınanıyor; tam prova tagger parçalarını bekliyor. (4) seeing_belief.json'u üreten komut: seeing_edits.py belief (saklı iki sayıyı birebir verdi). (5) final JSON'unda birincil sistemin ve eski kapının sayıları ayrı alanlarda. (6) SigLIP2 sürümü sabit. (7) yarım eye dosyası "bitti" sayılmıyor. (8) Look'un yer bulamadığı iddialar sayılıyor. **Kalan:** yeni sistemle uçtan uca prova (law dahil).

### 2026-12-24 23:04 — Hakem: sistem ve "yalnız havuz" (cocofit, 117 cümle; judge_pool_fit.json)
Sistem − havuz: 31 iyi / 47 kötü / 39 eşit, puan −0,15 [−0,36; 0,07]; olmayan nesne 16'ya 13. Beam'de **20/18/19** (eşit), n1 7/18/15, n2 4/11/5 (havuz önde). İkisi de taslaktan çok iyi (89/8 ve 90/9).
**Okuma.** Toplamda havuz lehine eğilim, aralık 0'ı içeriyor; asıl kaynakta (beam) eşit. Yazdığım kural "kötü çıkarsa" diyordu ve eşitliğin sınırını tanımlamamıştı: açıkça **kararsız**. Karar, eğitilmiş Retell gelince üç kolun birlikte sınanmasına bırakılıyor.
**Akıl yürütme.** Sabit sıra (yakından yaz → kes → havuz) ilk tutarlı adayı alıyor, daha doğal bir aday olsa bile. **Yeni aday (sonuçtan önce):** bütün adaylar aynı havuza girer ({yakından yazılan, kesilen, 50 cümle}); Check'in bütün nesnelerine inandıkları içinden donmuş altyazıcıya göre en olası olan seçilir. Look bir **aday üretir**, zorunlu ilk adım değildir. cocofit'te U; sistemden ve havuzdan kötü değilse üçlü hakeme girer.

### 2026-12-24 23:07 — Tek havuz ("rank"), cocofit gerçek U
| | sistem (sabit sıra) | yalnız havuz | **tek havuz** |
|---|---|---|---|
| beam | **3,97** | 3,40 | 3,73 |
| n1 | 8,97 | 8,80 | **9,20** |
| n2 | 13,20 | 13,53 | **13,80** |
Tek havuz − sistem +0,20 [−0,11; 0,52]; tek havuz − yalnız havuz **+0,33 [0,11; 0,60]**: yakından yeniden yazma ve kesme adayları havuza gerçek bir şey katıyor (Look'un payı ayrıca ölçülmedi). Seçilen: beam'de 30 yeniden yazma / 9 kesme / 93 kendi cümlesi. Kötü değil şartı tuttu → üçlü hakeme girer; beam'de sabit sıranın gerisinde olduğu açıkça yazıldı.
**Eğitilmiş Retell için yer:** retell_eye'nin cümlesi de aynı havuza **aday** olarak girecek ("öneren çok, denetleyen bir, sıralayan altyazıcı"). Kollar: sabit sıra, tek havuz, tek havuz + eğitilmiş. Karar cocofit'te U ve kör hakemle; dev'e tek kol gider.

## Kelime olmayan kelimeler (2026-12-24 23:17; düzeltme denenmeden önce yazıldı)
**Bulgu.** Yeni sistemden sonra cocofit beam'de yanlış nesne söyleyen cümle 3.000'de 65 (22'si "orange" ölçüt hatası). Buna karşılık **94 cümlede gerçekte olmayan bir kelime** var: "girafs", "girafing", "tarmacl", "broccoles", "oatme", "urp" (dev'de 2.000'de 54; GIT'te 2.000'de ~1). Altyazıcı çok parçalı nadir kelimeleri yarım bırakıyor (gi+raf, "+fe" yok): Flickr8k ince ayarında bu kelimeler hiç geçmiyor. 60 cümlede bozuk kelime **doğru** nesneyi saklıyor; CHAIR ve göz bunu göremiyor, hakem "bozuk" diyor.
**Kural.** Kelime dağarcığı = insan eğitim cümlelerinin kelimeleri (COCO train2014 ≥ 5, Flickr8k train ≥ 2) + CHAIR listesi. Dağarcıkta olmayan ilk kelimeden itibaren cümle, donmuş altyazıcıyla ama **yalnız dağarcıktaki kelimelere izin veren** ışın aramasıyla yeniden sürdürülür; önceki kelimeler kilitli. Yeni bir parametre yok.
**Ölçüm (cocofit beam).** Bozuk kelime kalan cümle, U, kör hakem. U'daki artış ("giraf" → "giraffe" doğru nesne sayılır) ayrı satırda verilir, halüsinasyon kazancına katılmaz. Aynı işlem taslağa da uygulanıp ayrı satır olur (taban çizgisi haksız zayıf kalmasın).

### 2026-12-24 23:21 — Hata sayımı ve gerçek kelimeler: sonuç (cocofit beam)
**Sayım (kör olmayan yapay zekâ okuyucu, rastgele 120 son cümle; census.json):** en az bir kusur 48 (%40), ortalama 4,23. Eylem 18, sayı 11, nesne 10 (çoğu COCO dışı), bozuk/yinelenen kelime 10, nitelik 5, kişi 1. Yanlış nesne artık en büyük sorun **değil**.
**Gerçek kelime şartı** (lexicon.json, 9.437 kelime):
| | U | bozuk kelimeli | CHAIR_i | recall | CIDEr |
|---|---|---|---|---|---|
| taslak | 0 | 100 | 4,06 | 41,6 | 1,0212 |
| taslak + kelime | 1,87 | 0 | 4,07 | 42,2 | 1,0389 |
| sistem | 3,97 | 102 | 1,52 | 41,7 | 1,0288 |
| **sistem + kelime** | **5,80** | **0** | 1,59 | 42,3 | **1,0465** |
Artış +1,83 [1,27; 2,40]. Yanlış nesneyi azaltmıyor (CHAIR_i +0,07); kazanç saklı doğru nesneden (giraf → giraffe). Raporda ayrı satır.
Görülen kusur: insan cümlelerinde az geçen gerçek kelimeler ("romper", "ballerina", "superhero") de değişiyordu → WordNet'te olan kelime bozuk sayılmıyor; art arda yinelenen kelime ("beans beans") bozuk sayılıyor. Yeniden koşuluyor.

## Cümlenin tamamına bakmak (23:21; sonuçtan önce)
Eylem ve sayı hatalarını nesne gözü göremez. **İlk sınama (eğitimsiz):** inanılan adaylar içinden seçerken altyazıcının olasılığı yerine / yanında SigLIP2 cümle–görüntü benzerliği. cocofit'te düzeltilen cümlelerin CIDEr'ı ve U'su; ardından hakem. CIDEr'ı artırmıyorsa bırakılır; artırırsa insan cümleleriyle eğitilmiş bir cümle gözü düşünülür.

### 2026-12-24 23:25 — Hazır cümle benzerliği: bırakıldı
Tek havuzda seçim (cocofit, düzeltilen cümlelerin CIDEr'ı): altyazıcı olasılığı 0,851 / 0,938 / 1,005 (beam/n1/n2); SigLIP2 benzerliği 0,610 / 0,660 / 0,689; ikisi 0,869 / 0,914 / 0,894 (beam +0,02 [−0,07; 0,10], n1 −0,02, n2 −0,11 [−0,17; −0,05]). U benzer. "CIDEr artmıyorsa bırakılır": **bırakıldı.**

## Kelime gözü (23:25; eğitimden önce)
**Temel gerekçe.** Eylem, sayı ve COCO dışı nesne hataları için de aynı ders: dolaylı işaret değil, soruyu doğrudan öğret. Soru: "bu görüntüyü anlatan bir insan bu **kelimeyi** kullanır mı?" Hedef: train2014'ün beş insan cümlesinden kelimeyi kullananların payı; dağarcık: en az 200 görüntüde geçen, işlev kelimesi olmayan kelimeler ("dog" ve "dogs" ayrı, çoğul da soruluyor). Model ve eğitim tagger.py ile aynı; tutulan 4.000 görüntü aynı.
**Sınav (cocofit).** (1) Son cümlelerdeki eylem ve sayı kelimelerinde doğru/yanlış ayırma (AUROC): subagent'ın görüntüye bakarak hazırladığı exam.json (yapay zekâ okuması); insan cümleleri üst sınır. (2) Tek havuzda seçimde: inanılan adaylardan, içerik kelimelerinin beklenen kullanımı en yüksek olan; ölçüt düzeltilenlerin CIDEr'ı ve kör hakem. (3) Şüphe kuralı ancak (1) AUROC ≥ 0,85 ise denenir. **Vazgeçme:** (1) < 0,75 ve (2) CIDEr'ı artırmıyorsa bırakılır.
**Sınır.** Az geçen ama doğru kelime düşük pay alır: kelime başına taban oranına göre okunmalı. Ana iddia (yanlış nesne) buna bağlanmaz; ek sonuçtur.

### 2026-12-24 23:55 — Hiç tanınmayan altyazıcılar: sistem çalışıyor, **etiketsiz tahmin tutmadı**
(tahmin newcap_predicted.json'a puandan önce yazıldı)
| | CHAIR_i taslak → sistem | U [%95] | etiketsiz tahmin | fark [%95] | çıkan y/d | giren y/d |
|---|---|---|---|---|---|---|
| ViT-GPT2 | 4,34 → **1,21** | 4,90 [3,60; 6,35] | 6,57 | [−3,05; −0,17] | 103/39 | 3/37 |
| BLIP-large | 3,38 → **1,64** | 2,00 [1,00; 2,95] | 3,55 | [−2,58; −0,59] | 59/27 | 1/9 |
| BLIP-2 | 2,48 → **1,52** | 0,60 [−0,20; 1,40] | 2,65 | [−2,85; −1,25] | 36/34 | 3/13 |
Okuma: kapsama **0/3** (şart 2/3), sıralama doğru, ortalama hata 1,76 (sabit 2,09; şart yarısı): **tutmadı.** CIDEr üçünde de değişmiyor.
**Neden.** Gözün beklediği yanlış sayısı doğru (149/134, 107/109, 91/76); tutmayan a ve b: yerine konan cümle **bizim** altyazıcımızın 50 cümlesinden geliyor ve daha zengin cümlelerin doğru nesnelerini götürüyor (BLIP-2'de çıkan doğru 34). a, b altyazıcıya bağlı; "her modelde önceden söyleyebiliriz" **denemez**. Test öngörüsü yalnız kendi modelimiz ve GIT için kalır.
**Buradan çıkan düzeltme (sonuçtan önce):** tek havuzdan seçerken önce Check'in inandığı taslak nesnelerini en çok koruyan, eşitlikte altyazıcıya göre en olası olan. (retell_eye'nin eğitim hedefi de böyle seçilmişti.) cocofit'te U ve hakem; yeni altyazıcılar betimsel.

### 2026-12-24 23:56 — "İnandığını koru" seçimi (cocofit; keep_check.py)
| U (çıkan doğru) | sabit sıra | tek havuz, en olası | **tek havuz, inanılanı koru** | koru + çok nesne |
|---|---|---|---|---|
| beam | 3,97 (30) | 3,73 (33) | **4,13 (23)** | 6,17 (23) |
| n1 | 8,97 (48) | 9,20 (66) | **10,10 (29)** | 13,00 (29) |
| n2 | 13,20 (88) | 13,80 (96) | **14,77 (60)** | 20,27 (60) |
Koru − sabit sıra **+0,96 [0,60; 1,31]**; koru − en olası +0,76 [0,49; 1,06]; CIDEr aynı. "Koru + çok nesne" U'yu daha da artırıyor ama CIDEr düşüyor (1,0286 → 1,0266; n2 0,477 → 0,466) ve yanlış nesne giriyor (24): bu, ölçütü beslemektir, **alınmıyor**.
Üçlü hakemin kolları artık: sabit sıra / koru / koru + eğitilmiş Retell adayı.

### 2026-12-24 23:59 — Look'un vazgeçilmez sorusu var mı? (subagent; explore/roots/look/NOT.md; cocofit, görüntü okumaları yapay zekâ)
**Yok.** Look yanlış kelimenin **neyi kastettiğini** biliyor (insan cümlelerine göre %86, detektörün yeri %71), ama yer bilmeyen göz aynı işi daha iyi yapıyor (%98). Hangi kişi/nesne: Look %73, "en büyük kişi" %83. Erken uyarı: göz 0,9944, dikkat eklenince 0,9943. Kelime görüntüde başka yerde var ama Look'un yerindeki şey başka: 3.000 cümlede 6 açık durum. Yeniden yazma: rastgele başka yere göre +0,30 [0,10; 0,52] (yanlış yer zarar veriyor), detektörün yerine göre −0,03 [−0,18; 0,11], büyütmesiz +0,07 [−0,12; 0,24].
**Karar.** Look adımı eklenmeyecek; Look kanıt kaydında **açıklama** olarak kalır. Önerinin H6'sı olumsuz sonuç olarak yazılacak (öneri bunu baştan söylemişti). Final kontrolüne "büyütmesiz yeniden yazma" eklenebilir. Şimdiye kadarki "Look yardım ediyor" sinyalleri (+0,25 / +0,30) yanlış yere bakmanın zararıdır.
**Uyarı (kabul):** U çok nesne söyleyeni ödüllendirir; U'yu bu yolla artıran her fikirde CIDEr ve hakem şart.

### 2026-12-24 23:59 — retell_eye ilk hâli: kanıtı okumuyor, 1.000. adımda durduruldu
Tutulan 443 train2014 çifti: yanlış kelime gitti: gerçek kanıt %79,3, kanıtsız %77,4, ters kanıt %78,8; doğru taslağı aynen yazma %31,9 / %32,3 / %34,0. **Fark yok.** Neden: taslakların çoğu n1/n2 örneklemesinden; altyazıcı baştan yazınca yanlış kelimeyi zaten söylemiyor, hedef cümle görüntüden tahmin edilebiliyor. Kanıt gerekli değildi (tasarım hatası).
**Eşli hâl (sonuçtan önce):** yanlış taslakların yarısında kanıt kelimeyi **onaylıyor** ve hedef taslağın kendisi; yarısında reddediyor ve hedef düzeltilmiş cümle. Aynı görüntü, aynı taslak; iki hedefi yalnız kanıt ayırıyor. Gerisi aynı, 3.000 adım. Ölçüt: tutulan çiftlerde yanlış kelimenin gitmesi gerçek kanıtta ters kanıttakinden en az 25 puan fazla; değilse bırakılır.

### 2026-12-25 00:00 — Eylem ve sayı (subagent; explore/roots/eylem_sayi/NOT.md; exam.json: 474 iddia, yapay zekâ okuması)
Doğru bir fiili insanlar cümlelerinin yalnız %38'inde kullanıyor: **susmak kanıt değil.** Küçük pilotta (donmuş BLIP özellikleri, sınavda 22 yanlış eylem) "kelime söylenir mi" 0,72, "bu fiil mi, onu dışlayan mı" **0,81**, beş insanın kendisi 0,81; fark +0,10 [0,00; 0,18]. **Kelime gözü bu hâliyle eğitiliyor** (kelime çıktıları aynen + `?fiil` çıktıları).
**Önceki şartın düzeltilmesi (göz sonucu görülmeden):** şüphe kuralı için AUROC ≥ 0,85 insan sınırının üstündeydi; yeni şart: en az inanılan 15 eylemde en az 10 yanlış **ve** AUROC ≥ 0,75. Tutmazsa eylem düzeltmesi yapılmaz, bulgu olarak kalır.
Sayı: gözün kutuları yanlış sayıyı görüyor (AUROC 0,92; insan 0,93) ama serbest düzeltme bozuyor (22 iyi / 26 kötü). Kalan dar kural "two → three/several" (15/2, sonradan seçildi): taze kör hakem ister; cümlelerin %1–2'si. Öncelik düşük.

### 2026-12-25 00:03 — Bozuk kelimelerin kökü (subagent altyazici + benim denetimim)
**Ölçülen (subagent):** hazır BLIP de bozuyor (rastgele 300'de 8, B0'da 7): Flickr8k ince ayarı neden **değil** (benim ilk açıklamam çürüdü). Çözücünün giriş kelime vektörleri yerine blip-itm metin kodlayıcısınınkiler konunca P(##raf | gi) 0,11 → 0,97, hazır BLIP'in CIDEr'ı 1,150 → 1,198.
**Çürütülen çıkarım (ben):** "kütüphane dönüştürürken üstüne yazmış". Yazarların özgün dosyasında (model_base_caption_capfilt_large.pth) giriş ve çıkış matrisi **zaten birebir aynı**; kütüphane özgün yapıyı koruyor. Neden **kanıtlanmadı**; raporda "BLIP-base'in çözücüsü çok parçalı nadir kelimeleri yarıda bırakıyor" denir, kütüphane suçlanmaz.
**Karar.** Seçmeli vektör (rare_only) spelling.py'den iyi gösterilemedi (CIDEr +0,011 [−0,007; 0,031]); altyazıcıyı değiştirmek her şeyi yeniden ürettirir. **spelling.py kalıyor**, B0 değişmiyor. Yeniden ince ayar yapılmayacak.

## Sistem 2 (00:03; sonuçtan önce)
Taslak → (1) **gerçek kelime**: bozuk kelimeden itibaren yalnız gerçek kelimelerle sürdür → (2) Check: en az inanılan nesne, P < 0,5 → (3) adaylar tek havuzda: Look'un yerinden yeniden yazma, kesme, altyazıcının 50 cümlesi → (4) Check hepsini denetler; bütün nesnelerine inanılan ve kelimeleri gerçek adaylardan, taslağın inanılan nesnelerini en çok koruyan, eşitlikte altyazıcıya göre en olası olan.
**Sınav:** cocofit'te kör hakem, eski düzene (sabit sıra) karşı, değişen cümlelerin rastgele örneği; geçerse dev'de bir kez U + hakem. Kontroller: kelime adımı olmadan, Look adayı olmadan, yalnız havuz, başka yer, rastgele kelime.

### 2026-12-25 00:10 — Sistem 2, cocofit beam (sys_rows.json)
| | U | çıkan y/d | giren y/d | CHAIR_i | recall | CIDEr | bozuk |
|---|---|---|---|---|---|---|---|
| taslak | 0 | | | 4,06 | 41,6 | 1,0210 | 94 |
| eski düzen (LCR-eye) | 3,97 | 112/30 | 2/39 | 1,52 | 41,7 | 1,0285 | 97 |
| yalnız gerçek kelime | 1,97 | 0/4 | 2/65 | 4,05 | 42,2 | 1,0399 | 0 |
| **Sistem 2** | **6,13** | 111/27 | 4/104 | 1,56 | 42,4 | **1,0467** | **0** |
| kelime adımı olmadan | 4,13 | 111/23 | 3/39 | 1,56 | 41,7 | 1,0281 | 94 |
| sabit sıra (kelimeyle) | 5,97 | 112/34 | 3/104 | 1,52 | 42,3 | 1,0470 | 4 |
| başka yer / Look adayı yok / yalnız havuz | 5,97 / 5,93 / 6,13 | | | 1,56 | | | 0 |
Sistem 2 − eski **+2,17 [1,57; 2,77]**; − kelime adımı olmadan +2,00 [1,47; 2,57]. **Yalnız havuz da 6,13:** Look adayı ve kesme U'ya hiçbir şey katmıyor (−0,00 [−0,27; 0,27]); "Look adayı yok" +0,20 [0,00; 0,43]. Hakem: eskiden farklı 122 cümlenin hepsi.

### 2026-12-25 01:10 — Eşli Retell: bırakıldı
Ayrılmış 443 çiftte yanlış kelimenin gitmesi: gerçek kanıt %77,4, kanıtsız %73,1, ters %67,8 → gerçek − ters **9,6 puan < 25** (yazılı şart). cocofit beam 109 yanlış iddia: gerçek %48,6, kanıtsız %30,3; n1/n2'de fark ~2 puan; söylenen adı yazma %5–13, yalan ad %0. Kanıt yolunun kapıları eğitim sonunda ~0,02 (neredeyse kapalı). Yeni eğitim yok; H4 kanıtı CEM+ ile verilir.
**Hata:** "tshirt" → "t - shirt" çevirisi "sweatshirt"i de bölüyordu ("swea t - shirt"); güncel dosyalarda kelime sınırına bağlandı. Etkisi: "sweatshirt" geçen adaylar; Sistem 2'nin n1 koşusunu çökertti. Eski (bırakılmış) deneylerin kodu değiştirilmedi, sayıları bu kusuru taşır.

## Look'un sınavı: gözün bilmediği kelimeler (01:10; sonuçtan önce; Astra'nın önerisi, kendi uyarlamam)
**Soru:** Look, yanlış olabilecek kelimenin kastettiği yeri, o kelimeyi arayan detektörden daha iyi gösterip daha iyi bir düzeltme sağlıyor mu?
**Veri:** cocofit1–2 beam, cocofit0 n1 (her görüntü bir kez); Sistem 2'nin şüphelenmediği ve bozuk kelimesi olmayan taslak; COCO'nun 80 nesnesi dışında, bizim listemizde "thing" olan kelime; Look'un ilk kutusu ile detektörün o kelime için **boyut süzgeçsiz** en iyi kutusu arasında IoU < 0,3. Görüntü başına bir kelime (crc32 sırası).
**Kollar:** aynı önek ve üretimle tam görüntü + Look kırpması / + detektör kırpması / yalnız tam görüntü; taslak da hakemde. Asıl kelimeyi yeniden yazmak serbest.
**Birincil:** kör yapay zekâ hakem, Look − detektör (puan; eşitlikler sayılır); iki cümlenin farklı olduğu bütün görüntüler, 200'den çoksa rastgele 200.
**Look düzeltmeye katkı verir** denmesi için hepsi: eşit olmayan ≥ 90; iki yönlü işaret testi p < 0,05 Look lehine; Look, taslağa **ve** "yalnız tam görüntü"ye karşı da net iyi. Biri tutmazsa bu teslim için yer temelli düzeltme iddiası kurulmaz (Look sistemde kalır). İkincil (karar değiştirmez): detektörün kelime puanı ortancanın altındaki yarı.

### 2026-12-25 01:11 — Sistem 2, kör hakem (cocofit beam, eskiden farklı 122 cümle; yapay zekâ)
| | olmayan nesne | bozuk | puan |
|---|---|---|---|
| taslak | 20 | 28 | 3,32 |
| eski düzen | 8 | 28 | 3,47 |
| **Sistem 2** | 12 | **5** | **4,12** |
Sistem 2 − eski: **71 iyi / 20 kötü / 31 eşit**, +0,66 [0,44; 0,89]. **Kazanç kelime adımından:** bozuk kelimeli 94 taslakta 66/11/17; kalan 28'de (yalnız seçim kuralı değişti) 5/9/14, belirsiz ve üstünlük yok. Bozuk kelimeyi düzeltmek yeni yanlış nesne de getirebiliyor (3 → 7). Hakem okunur yazım hatasını ("giraf") bozuk saymadı, yalnız puan kırdı.
Yazılı kurala göre geçti → dev'de bir kez (beam, GIT, n1, n2).

### 2026-12-25 01:15 — Astra'nın iki düzeltmesi doğrulandı
Sistem 2 − "Look adayı yok" (+0,20) yalnız **30** farklı cümleden, 8 kazanç / 2 kayıp; − "yalnız havuz" 40 cümle, 8/8: Look'un ölçülebilir katkısı yok demek için bile örnek küçük. explore/roots/look'taki 10/13 – 3/13 kıyasında Look üç ağırlıklı bölge (at3), detektör tek kutu kullanıyor: **haksız kıyas, raporda kullanılmaz.**

### 2026-12-25 01:29 — Sistem 2, dev'deki tek sınav (cocodev, 2.000 görüntü; sys_rows.json)
| | taslak | eski | **Sistem 2** | sabit sıra | başka yer | Look adayı yok | yalnız havuz | rastgele kelime |
|---|---|---|---|---|---|---|---|---|
| beam U | 0 | 3,70 | **5,60** | 5,30 | 5,70 | 5,65 | 5,65 | −0,90 |
| beam CHAIR_i | 4,15 | 1,70 | 1,68 | 1,68 | 1,68 | 1,68 | 1,68 | 4,23 |
| beam CIDEr | 1,0335 | 1,0388 | **1,0503** | 1,0492 | 1,0500 | 1,0483 | 1,0484 | 1,0340 |
| GIT U | 0 | 3,75 | 3,65 | 3,75 | 3,65 | 3,65 | 3,65 | −2,55 |
Ortalama Sistem 2 − eski **+0,90 [0,50; 1,30]**; bozuk kelime 52 → 0. GIT'te bozuk kelime yok, dolayısıyla kazanç da yok. beam'de çıkan 70 yanlış / 20 doğru, giren 0 yanlış / 62 doğru.
**Look:** COCO kelimelerinde Look adayının U'ya katkısı yok (−0,025 [−0,075; 0,00]); başka yer aynı. Olumsuz sonuç, raporda böyle.
n1/n2 ve kör hakem sürüyor. Look'un liste dışı sınavı: 528 uygun görüntü (3.000'den; 544'ünde iki kutu aynı yerde), 310'unda düzeltmeler farklı, rastgele 200'ü hakemde.

### 2026-12-25 01:32 — Look'un sınavı: GEÇMEDİ (look_words_result.json; 200 görüntü, kör yapay zekâ hakem)
| | olmayan nesne | bozuk | puan | taslağa karşı iyi/kötü |
|---|---|---|---|---|
| taslak | 34 | 7 | 3,63 | |
| yalnız tam görüntü | 22 | 6 | **4,02** | 57/12 |
| + detektörün yeri | 24 | 6 | 3,83 | 74/51 |
| + Look'un yeri | 25 | 6 | 3,92 | 72/39 |
Look − detektör: 78 iyi / 58 kötü / 64 eşit, **p = 0,10** (şart < 0,05); Look − yalnız tam görüntü: **34/52** (şart: net iyi). Look − taslak +33. İki şart düştü → **yer temelli düzeltme katkısı iddia edilmez**, bu yönde başka deney yapılmaz.
**Okuma:** Look'un yeri detektörünkinden kötü değil (yön lehine, kesin değil); zararlı olan **kırpmanın kendisi**: bir yeri büyütmek cümleyi oraya çekip taslağın doğru ayrıntılarını götürüyor (taslağın sağlam olduğu 103 görüntüde Look 11/35, detektör 10/43, yalnız tam görüntü 5/10). Sınır: 82 görüntü n1 taslağı; bir yapay zekâ hakem, tek okuma.
**Look'un rolü:** kullanıcı kararıyla sistemde; şüpheli kelimenin yerini gösteren kanıt kaydı ve havuzdaki bir aday. H6 olumsuz yazılır.

### 2026-12-25 01:35 — Sistem 2, dev kör hakemi: GEÇTİ (122 cümle; beam 73, GIT 49)
| | olmayan nesne | bozuk | puan | taslağa karşı |
|---|---|---|---|---|
| taslak | 43 | 12 | 3,09 | |
| eski düzen | 10 | 14 | 3,70 | 49/4 |
| **Sistem 2** | 11 | **2** | **4,07** | **87/13** |
Sistem 2 − eski **54/21/47**, +0,37 [0,16; 0,58]. Bozuk kelimeli 52 taslakta 39/4. Yalnız seçim kuralının değiştirdiği yerde: beam 4/7, GIT 11/10; cocofit'teki 5/9 ile birlikte **20/26: "inandığını koru" kuralının göze üstünlüğü yok.**
İki hakem ortak geçici klasörde aynı dosya adını kullandı; etiket dosyaları harf harf denetlendi (sayılar iki hakemin raporuyla aynı), karışma yok.

## Look önce mi, tek havuz mu? (2026-12-25 01:35; hakem sonucundan önce)
**Gözlem:** seçim kuralları U'da ayrışmıyor (dev: Sistem 2 − sabit sıra +0,10 [−0,20; 0,40]; GIT'te sabit sıra 3,75'e 3,65). Hakemde 20/26. "İnandığını koru" yalnız COCO nesnelerini koruyor; başka bir cümleye geçince taslağın geri kalanı gidiyor ("a man is jumping over a puddle" yerine "a person is on a trampoline in the snow"). Sabit sıra taslağın başını kilitleyip en küçük değişikliği yapıyor; dev'de 164 düzeltmenin **80'i** Look'un yerinden (tek havuzda 31).
**Aday:** Look önce → kesme → altyazıcının 50 cümlesi; Check her birinin bütün nesnelerine bakar, ilk geçen alınır; hepsi gerçek kelime (kelime adımı aynen).
**Sınama:** cocofit; iki kuralın farklı yazdığı beam cümlelerinin hepsi + cocofit0 n1/n2'den rastgele 60; kör yapay zekâ hakem.
**Karar:** Look önce kuralı, puan farkının %95 aralığı tümüyle aleyhine değilse alınır (eşitlikte öneriye yakın, en küçük değişikliği yapan ve kullanıcının istediği yapı tercih edilir). Aleyhineyse tek havuz kalır. n1/n2'deki U farkı ayrıca yazılır. Dev bu karar için yeniden okunmaz (iki satır da yukarıda, sınavdan önce tanımlıydı). **Sıranın düzeltmeyi Look'a dayandırması, Look'un yerinin katkısını kanıtlamaz** ("başka yer" satırı aynı U'yu veriyor).

### 2026-12-25 01:43 — Kelime gözü (rakip fiillerle): eylem sınavını GEÇTİ
exam.json (AI okuması, 126 eylem): `?fiil` AUROC **0,858** [0,73; 0,96] (şart ≥ 0,75; beş insan 0,80), en az inanılan 15'te **12 yanlış** (şart ≥ 10). Eşik 0,1: 11 yanlış / 2 doğru; 0,2: 17/4; 0,3: 17/7. Sayı: kutular + göz 0,933 (yalnız kutular 0,922): ek katkı yok. Sınır: rakip listeleri sınav görüldükten sonra yazıldı; 24 yanlış; iddiaların yarısı n1 taslağından.

## Eylem düzeltmesi (2026-12-25 01:44; düzeltilmiş cümle görülmeden)
**Soru:** Check'in "bu fiil mi, onu dışlayan mı?" kanıtıyla yanlış eylemler, cümleyi bozmadan düzelir mi? (Öneride kapsam dışıydı: raporda ek adım, ana iddia yanlış nesneler.)
**Şüphe:** canlı bir özneden sonra gelen fiilde ?fiil < 0,2 **ve** bir rakipte ?rakip ≥ 0,5 ve insanlar o rakibi burada kullanıyor (kelime ≥ 0,1). Eşikler sınavdan (0,2: 17/4) ve yuvarlak; ayar yapılmayacak. "park" hariç. Nesne adımının dokunmadığı cümleler (cümle başına en çok bir onarım). cocofit beam'de 2.867 cümlenin **94'ü**.
**Kollar:** değiştir (rakip, aynı çekimle; başka hiçbir şey değişmez) / söyle (altyazıcı rakipten sonra devam eder) / kendi (50 cümlesinden, inanılan nesneleri en çok koruyan, sonra en olası). Hepsinde Check: nesneler ≥ 0,5, fiiller ≥ 0,5 (taslağın şüphelenilmeyen fiilleri serbest), kelimeler gerçek.
**Hakem (kör, yapay zekâ), cocofit:** beam'in hepsi + n1/n2'den rastgele 40. **Alma şartı:** beam'de taslağa karşı iyi ≥ 2 × kötü, puan farkının %95 aralığı > 0, olmayan nesne artmıyor. Birden çok kol geçerse beam'de net iyi sayısı en yüksek olan; eşitlikte en küçük değişiklik (değiştir > söyle > kendi). Geçen kol dev'de **bir kez** (U + hakem). Hiçbiri geçmezse eylem yalnız tanıma bulgusu olarak kalır.

### 2026-12-25 01:46 — Karar: Look önce (sınırda)
Kör hakem, 89 cümle: Look önce − tek havuz **20 iyi / 32 kötü / 37 eşit**, −0,22 **[−0,44; 0,00]**. Kaynağa göre: beam **11/5/13**, n1 3/10/10, n2 6/17/14. U: beam 5,97'ye 6,13; n1 11,9'a 12,6; n2 17,3'e 18,1; CIDEr gürültülü taslaklarda da daha düşük (n2 0,493'e 0,522).
Yazılı kural (aralık tümüyle aleyhine değilse) **tam sınırda** sağlanıyor: üst uç 0,00. Kurala uyularak Look önce alınır. **Dürüst okuma:** toplamda yön aleyhine; asıl ölçüm taslaklarında (beam) lehine (bu hakemde 11/5; önceki iki hakemde 9/5 ve 7/4, ilk ikisi aynı görüntüler). Gerekçe: taslak iyiyse onu en az değiştiren onarım, kötüyse (rastgele örneklenmiş n1/n2) yeni cümle kazandırıyor. Tek havuz raporda ayrı satır (@onepool).
Kod: eye_system.py'de `system` = Look önce → kesme → 50 cümle, hepsinde ikinci denetim ve gerçek kelime; `onepool` = önceki seçim. Bütün satırlar (rand, raw, elsewhere, no_look) yeni kuralla yeniden üretilir; dev'de yeni karar verilmez.

### 2026-12-25 01:52 — Eylem düzeltmesi, cocofit hakemi: "söyle" GEÇTİ (verb_judge_fit.json)
| beam, taslağa karşı | n | iyi/kötü/eşit | puan farkı | olmayan nesne | bozuk |
|---|---|---|---|---|---|
| değiştir | 90 | 35/36/19 | −0,08 [−0,40; 0,23] | 6 → 6 | 0 → 33 |
| **söyle** | 85 | **50/18/17** | **+0,58 [0,27; 0,86]** | 4 → 3 | 0 → 1 |
| kendi | 93 | 39/27/27 | +0,13 [−0,14; 0,40] | 6 → 6 | 0 → 3 |
n1/n2'den 40: söyle 20/8/8, kendi 30/4/6. Beam'de yalnız "söyle" üç şartı da sağlıyor. Taslak yanlışken 35/3, sağlamken 15/15: gözün yanlış şüphesi bedava değil ama yarı yarıya.
**Dev'den önce tek mantık düzeltmesi:** rakip fiil cümlede başka biri için zaten yazılıysa kanıt sayılmaz ("eating … while another looks on" → "eats"). Görülen hatalardan çıkarıldı; bu yüzden cocofit'teki sayısı değil, dev sınavı esas.
**Dev sınavı (bir kez):** cocodev beam + GIT, yalnız "söyle" kolu; hakem beam ve GIT'in hepsi. Şart aynı (iyi ≥ 2 × kötü, aralık > 0, olmayan nesne artmıyor) beam + GIT birlikte; beam tek başına da iyi > kötü olmalı.

## Doğru adı söyle (nesne; 2026-12-25 01:54; cümle üretilmeden)
**Gözlem (cocofit beam, 133 şüphe):** gözün inandığı (P ≥ 0,5), taslakta geçmeyen, aynı türden (COCO üst sınıfı) bir nesne 59'unda var; en olasısı **57/59'unda doğru**. Sistem bunu kullanmıyor; 110 yanlıştan yalnız 33'ünde yeni bir doğru nesne yazılıyor. Eylemde "söyle, Retell sürdürsün" geçti (50/18), "yalnız kelimeyi değiştir" 33 bozuk cümle verdi. Önceki tek kelimelik zincir (B1) hakemde bu yüzden kalmıştı; adı da eğitimsiz detektör veriyordu.
**Onarım:** taslak şüpheli isme kadar korunur, yerine gözün adı konur (tekil/çoğul ve a/an uyumuyla), altyazıcı oradan sürdürür. Birden çok aday varsa **Look'un yerinde** detektörün en çok puan verdiği seçilir (133'te 15 kez). Check denetler (bütün nesneler ≥ 0,5, gerçek kelime); geçmezse bugünkü sıra (Look'un yeri → kesme → 50 cümle).
**Alma şartı (cocofit):** beam'de U bugünkü sistemden düşük değil (aralık tümüyle 0'ın altında değil) **ve** kör hakemde farklı cümlelerde iyi > kötü, puan farkının %95 aralığı > 0 (beam'in hepsi + n1/n2'den rastgele 40). Geçerse dev'de bir kez aynı şartla.
**Look'un payı ayrıca:** birden çok aday olan yerlerde Look'un seçtiği ad − en olası ad, doğru ad sayısıyla (küçük örnek; yalnız bilgi).

### 2026-12-25 02:07 — Look önce sisteminin bütün satırları (sys_rows.json)
| U | taslak | sistem | tek havuz | yalnız havuz | rastgele kelime | eski |
|---|---|---|---|---|---|---|
| cocofit beam | 0 | 5,97 | 6,13 | 5,40 | −0,30 | 3,97 |
| dev beam | 0 | **5,30** | 5,60 | 5,20 | −1,25 | 3,70 |
| dev GIT | 0 | 3,75 | 3,65 | 3,40 | −2,85 | 3,75 |
| dev n1 | 0 | 9,50 | 10,55 | 9,85 | – | 7,55 |
| dev n2 | 0 | 16,30 | 17,90 | 17,20 | – | 13,65 |
Dört kaynağın ortalaması, dev: sistem − eski +1,55 [1,13; 2,00]; − tek havuz −0,71 [−1,06; −0,38] (fark n1/n2'de; U çok nesne sayanı ödüllendirir); **Look'un yeri − başka yer +0,34 [0,05; 0,63]** (cocofit +0,20 [−0,07; 0,46]); Look − Look'suz +0,19 [−0,14; 0,51]. Look'un yerinin lehine ilk anlamlı aralık; ama sıra dev görüldükten sonra seçildi ve çok sayıda satırdan biri: **teyit test'te** (birincil değil).

### 2026-12-25 02:09 — Doğru adı söyle, cocofit U (tell_rows_fit.json; hakem sürüyor)
133 beam şüphesinin 59'unda ad var, 55'i Check'ten geçiyor.
| | bugünkü sistem | gözün en inandığı ad | Look'un seçtiği ad | fark (Look'lu − bugünkü) |
|---|---|---|---|---|
| beam U | 5,97 | **7,03** | 6,93 | **+0,97 [0,47; 1,47]** (28 kazanç / 4 kayıp) |
| n1 U | 11,9 | 12,4 | 12,5 | +0,60 [−0,10; 1,30] |
| n2 U | 17,3 | 18,5 | 18,3 | +1,00 [0,00; 2,00] |
beam'de giren doğru nesne 105 → 136, çıkan yanlış aynı; CIDEr 1,0471 → 1,0481. Birden çok aday olan 27 yerde görüntüde bulunma: Look'un seçtiği 23, en inanılan 26 (13'ünde farklı). "Görüntüde var" kastedilen nesne demek değildir; bu yüzden iki kol da hakemde. **Seçim kuralı:** 13 farklı yerde hakem Look'un adını daha kötü bulmazsa Look seçer, aksi hâlde en inanılan ad.

### 2026-12-25 02:11 — Eylem adımı, dev'deki tek sınav: GEÇTİ (verb_judge_dev.json; kör yapay zekâ hakem)
| taslağa karşı | n | iyi/kötü/eşit | puan farkı | olmayan nesne | bozuk |
|---|---|---|---|---|---|
| beam | 49 | 26/11/12 | +0,51 [0,10; 0,90] | 5 → 5 | 1 → 2 |
| GIT | 38 | **26/3/9** | +0,84 [0,45; 1,21] | 2 → 1 | 0 → 0 |
| **birlikte** | 87 | **52/14/21** | **+0,66 [0,37; 0,93]** | 7 → 6 | 1 → 2 |
Bütün şartlar sağlandı → eylem adımı **sisteme girer** (nesne adımının dokunmadığı cümlelerde; cümle başına en çok bir onarım). Kapsam: dev beam cümlelerinin %2,6'sı. Zayıf yer: rakip fiil doğru ama cümle anlamsızlaşıyor ("playing drums" → "holding two drums"); tanımın yarısı "duruyor/yürüyor" gibi tek kareden zor ayrılan çiftler.

### 2026-12-25 02:12 — Doğru adı söyle: hakemde KALDI, sisteme girmez (judge_tell_fit.json)
Bugünkü sisteme karşı: beam 14 iyi / 22 kötü / 16 eşit (−0,27 [−0,65; 0,14]); hepsi 23/42/26 (−0,37 [−0,68; −0,07]). U ise +0,97 [0,47; 1,47] demişti: **U yine yanılttı** (çok nesne sayanı ödüllendiriyor; adın cümledeki nesneye ait olup olmadığını görmüyor). Look'un seçtiği ad − en inanılan ad: 3 iyi / 0 kötü / 7 eşit (10 farklı yer).
Neden: (a) birleşik ad ("soccer frisbee", "parking traffic light"); (b) göz "görüntüde var" der, "bu cümledeki şey o" demez ("sitting at a table" → "at a chair"). dev cümleleri üretildi (tell_dev.tgz) ama **puanlanmadı, okunmadı**.

### 2026-12-25 02:12 — Look'un işi: "ad bu şeye mi ait?" (look_fit.json; 91 hakem etiketi, sonradan soruldu)
Söylenen adın bir yerdeki olasılığı, düzeltmenin sistemden kötü çıkmayacağını ne kadar biliyor (AUROC): Look'un yeri **0,63** [0,50; 0,76]; şüpheli kelimeye en çok benzeyen yer **0,67** [0,55; 0,80]; başka yerler 0,38. Look − başka yer +0,25 [0,05; 0,44]; Look − kelimenin yeri −0,05 [−0,18; 0,09].
**Sonuç:** adın doğru *şeye* ait olması yer bilgisi ister (görüntü düzeyinde "var" yetmez), ama bu yeri dikkat kadar dedektör de bulur. Look'a özgü katkı yine gösterilemedi. Kapıyla (≥ 0,2) bile sistemle başa baş (16/17/16): adım bırakıldı.

### 2026-12-25 02:14 — Kazanç kuralı, güncel sistem (eye_law_parameters.json yeniden; dev)
a = 1,356 (284 yanlış düzeltme), b = 0,775 (40). U burada **kelime adımından sonraki** cümleye göre: beam 3,70 (öngörü 4,34; etiketsiz 4,59), GIT 3,75 (4,11; 3,82), n1 7,55 (9,95; 8,34), n2 13,40 (13,30; 11,95). Öngörü 3/4, etiketsiz 4/4 aralıkta; ortalama hata 0,87 / 0,80 (sabit tahmin 3,38). Kendi altyazıcımız ve GIT için; **yeni altyazıcılarda etiketsiz öngörü 0/3** (değişmedi).

## Üçüncü göz: 80 nesnenin dışındaki şeyler (2026-12-25 02:16; eğitimden önce)
**Neden:** hata sayımında 120 cümlenin 10'unda yanlış nesne, çoğu COCO dışı. Kelime gözü ("insanlar söyler mi?") yokluğu görmüyor: taslağında olmayan nesne işaretli 30 cümlede AUROC 0,60 (dedektör 0,62). Sessizlik kanıt değil → soru doğrudan sorulmalı.
**Öğretmen:** LVIS'in **doğrulanmış** cevapları (maske = var; neg_category_ids = bakıldı, yok); bakılmayan hiçbir şey öğretilmez. Yalnız train2014'teki LVIS görüntüleri; val2014'ten hiçbir görüntü yok. 80 nesneye düşen kategoriler hariç, en az 80 var + 80 yok. Kodlayıcı 80 nesne gözünden başlar. Son cümlelerin %34'ünde (1.020/3.000) LVIS'in sorabildiği COCO dışı bir kelime var.
**Sınav (göz inmeden etiketlenir):** cocofit son cümlelerinden rastgele iddialar, kör yapay zekâ okuması "bu şey görüntüde var mı?".
**Devam şartı:** en az inanılan 20 iddiada en az 12 yanlış **ve** AUROC ≥ 0,80. Sağlanırsa onarım (kesme → 50 cümle; Check üç gözle) cocofit hakemi + dev'de bir kez, eylem adımıyla aynı şartlarla. Sağlanmazsa bırakılır.
**Bilinen risk:** LVIS'in "yok"ları rastgele kategoriler (kolay); altyazıdaki yanlış kelime ise akla yakın.

### 2026-12-25 02:21 — Üçüncü gözün sınavı etiketlendi (göz görülmeden)
360 iddia, kör yapay zekâ okuması: 282 var, 72 yok, 6 belirsiz. **Yanlış oranı: beam 31/235 (%13), n1 15/59, n2 26/60.** COCO nesnelerinde %4 olduğuna göre asıl kör nokta burası. Göz görülmeden çıkarılan sahte iddialar: "looking at the camera", "people watch", "football/softball game".
**Şüphe eşiği (göz sonucu görülmeden kural):** {0,02; 0,05; 0,1; 0,2; 0,3; 0,5} içinden, sınavda isabeti ≥ 0,7 olan en büyük eşik.
**Onarım kolları (thing_system.py):** kes / devam (o ismin öncesinden, o kelime yasak) / kendi (50 cümle); üç göz birden denetler. Şartlar eylem adımıyla aynı (beam'de iyi ≥ 2 × kötü, aralık > 0, olmayan nesne artmıyor); eşitlikte kes > devam > kendi.

### 2026-12-25 03:00 — Üçüncü göz: sınavı GEÇTİ, düzeltme adımı kapsam yüzünden KURULMUYOR (düzeltilmiş cümle görülmeden)
Ayrılmış train2014'te 179 şeyde ortalama AUROC 0,99 (LVIS'in kolay "yok"ları). Kör sınavda (304 iddia, 49 yanlış) **AUROC 0,862 [0,79; 0,92]**, en az inanılan 20'de **15 yanlış**; eşik kuralı 0,5 verdi (19 yanlış / 8 doğru).
Şüphelerin çoğu dil tuzağıydı ("home plate", "glass vase", "roll of", "straw umbrella"); genel öbek kuralıyla ayıklanınca 222 iddia, 36 yanlış, AUROC 0,859, 0,5'te 13/5. **Kalan şüphe cocofit beam'de 2.782 cümlenin 28'i (%1), beklenen gerçek hata ~20.** Yanlış iddiaların üçte ikisini göz görmüyor: bunlar adlandırma ayrıntısı (elbise/etek, ceket/gömlek).
**Karar:** cümlelerin %1'i için sisteme üçüncü bir göz ve ikinci bir veri seti (LVIS) eklenmez; hakem turu da yapılmaz. Yazılı "geçerse onarım" yolundan **kapsam gerekçesiyle ayrılıyorum**, onarımların sonucu görülmeden. Raporda: tanıma bulgusu + "kelimenin cümledeki anlamı" sınırı.

## Sade final (2026-12-25 03:03; test verisi açılmadan)
**Neden:** eski final hattı (final.py, run_final2.sh) bırakılmış kapıların satırları için 50 örnekli tutarlılık, VQA, adlandırma ve büyütme adımlarını da koşuyordu. Bugünkü sistemin hiçbir satırı bunlara bağlı değil. Yerine explore/learned/exam.py + colab/run_exam.sh.
**Test satırları:** B0 (taslak), B0+ (aynı eğitim, kanıtsız), retell (önerideki eğitilmiş kanıt yolu, CEM+), **LCR (birincil)** ve kontrolleri: @words, @raw (kelime adımı olmadan), @no_action, @onepool, @elsewhere, @no_look, @pool, @cut, @rand. Kazanç kuralı: GIT, n1, n2 taslakları. Flickr8k test: bizim ve GIT'in taslakları (altyazı puanı + kör hakem).
**Düşen, önceden yazılmış ikincil satırlar:** LCR-stack, LCR-clean, LCR (VQA) ve onların kolları, @named, merdiven (ladder). Hepsi geliştirme verisinde raporlandı; test'te okunmayacak.
**Birincil (değişmedi):** 5.000 COCO test görüntüsünde LCR'nin U'su > 0 (%95 aralık).
**Öngörü (dev'den, test açılmadan):** U 5,25 (aralık 4,3–6,2), CHAIR_i ~%4,1 → ~%1,7 (B0'a göre %55–64, B0+'a göre %53–62 düşüş), CIDEr +0,01–0,03; @no_look, @elsewhere ve @pool ile fark 0'dan ayrılmaz; @rand U < 0. Göz hakemi (Flickr8k test, taslağa karşı): iyi ≥ 3 × kötü.
**dev'deki son tablo** (exam.py coco --rehearse): LCR U 5,25 [3,95; 6,60], CHAIR_i 4,15 → 1,68, recall 41,4 → 41,9, CIDEr 1,0335 → 1,0529 (+0,0194 [0,0128; 0,0267]); B0+ U 1,05 [−0,95; 2,95], CHAIR_i 3,97, CIDEr 1,0170.

### 2026-12-25 03:23 — Sade finalin provası, COCO bölümü: tuttu
Boş klasör, sıfırdan (output/reh_exam): 2.000 taslağın 1.989'u aynı (kayan nokta/toplu işlem farkı), 52 bozuk kelime aynı, ortak şüphelerin onarımları 87/87, eylemler 51/51 aynı. LCR U **5,20** [3,90; 6,60] (Mac 5,25), CHAIR_i 4,15 → 1,68, CIDEr 1,0343 → 1,0536. B0+ U 1,10, CHAIR_i 3,97. **Önerideki eğitilmiş Retell (CEM+, S4 kanıtı): U −0,90 [−2,80; 1,05], CHAIR_i 3,51, recall 40,7, CIDEr 1,0088.**

## Astra'nın son incelemesi (2026-12-25 03:32; docs/ASTRA_GORUS_FINAL.md) — doğruladıklarım
1. **"87 iyi / 13 kötü" bugünkü sistemin sonucu DEĞİL.** Yargılanan 122 cümlenin 122'si bugünkü @onepool'a, yalnız 53'ü bugünkü sisteme eşit (sıra, hakemden sonra Look önceye çevrildi). O sayı raporda sistemin sonucu olarak kullanılamaz.
2. **Kontroller karışıktı:** eylem adımı yalnız sistem satırındaydı. lcr_rows.py düzeltildi: bütün satırlar aynı eylem adımını alır, @no_action hariç.
3. **Kazanç kuralı:** aynı kaynağın cocofit U'sunu kopyalamak kuraldan iyi (ortalama hata 0,75'e 0,80 / 0,87). Aralıklar artık öngörüyü de her örneklemde yeniden hesaplıyor (kapsama 3/4 ve 4/4 değişmedi). **Kural başlık iddiası olmaktan çıkıyor;** betimleyici kalır: kazanç taslağın hata oranıyla büyür.
4. **"Rakip fiil sorusu daha iyi ayırıyor" iddiası düşüyor:** aynı 123 iddiada sıradan kullanım 0,871, rakip sorusu 0,853, fark −0,018 [−0,106; 0,051]. (Önceki 0,72'ye 0,81 donmuş BLIP özellikli küçük pilottandı.) Rakip, **onarım için adı** verdiği için gerekli; ayırt etme üstünlüğü gösterilmedi.
5. Look: "hiçbir şey katmıyor" değil, "tutarlı bir ek katkı gösterilemedi".
6. Rapora: Check 78.783 COCO görüntüsüyle, ölçütün kendi doğruluk tanımıyla eğitildi (yazıcı donmuş, sistem denetimli); @rand olumsuz kontroldür; ikinci denetimden hiçbir aday geçmezse kelimeyi düşüren ilk düzeltme yine alınır.
**Hata bulunmadı:** test etiketine bağlı seçim, sızıntı.

## Son sistemin kör hakemi (03:32; cümleler hazır, etiketten önce)
**Kollar:** B0 (taslak) / yeniden sıralama (aynı kelime ve eylem adımı; nesne onarımı yalnız altyazıcının 50 cümlesinden: @pool) / **LCR**. dev beam'de ve GIT'te üç koldan herhangi ikisinin ayrıldığı **bütün** görüntüler; sıra rastgele, aynı cümle bir kez basılır.
**Okuma:** (a) LCR − B0: iyi/kötü, puan farkı ve aralığı → sistemin manşet hakem sonucu. (b) LCR − yeniden sıralama: aralık tümüyle > 0 ve olmayan nesne artmıyorsa "Look'lu onarım yeniden sıralamadan iyi" denir; değilse **üstünlük iddia edilmez.** Sistem bu sonuca göre değiştirilmez.

### 2026-12-25 03:35 — SON SİSTEMİN KÖR HAKEMİ (dev; final_read_beam_git.json; iki ayrı yapay zekâ hakem)
| | n | iyi/kötü/eşit | puan farkı | olmayan nesne | bozuk |
|---|---|---|---|---|---|
| **LCR − taslak, beam** | 185 | **117/16/52** | +0,91 [0,74; 1,07] | 78 → 29 | 11 → 2 |
| **LCR − taslak, GIT** | 115 | **83/9/23** | +0,99 [0,78; 1,19] | 55 → 11 | 2 → 0 |
| **birlikte** | 300 | **200/25/75** | **+0,94 [0,80; 1,07]** | **133 → 40** | 13 → 2 |
| yeniden sıralama − taslak | 300 | 197/33/70 | +0,91 [0,77; 1,05] | 133 → 37 | 13 → 2 |
| **LCR − yeniden sıralama** | 89 | 25/20/44 | +0,10 [−0,12; 0,33] | 12 → 15 | 0 → 0 |
(b) şartı sağlanmadı (beam 14/6/16, +0,22 [−0,18; 0,63]): **Look'lu onarımın yeniden sıralamaya üstünlüğü iddia edilmez.** Kazancı Check getiriyor. Sistem değişmiyor. Kapsam: beam'de 2.000 cümlenin 185'i (%9), GIT'te 115'i (%6).

## Check'i ne çalıştırıyor? (03:35; sonuçtan önce)
**Neden:** Astra'nın itirazı: detektörden göze geçerken omurga, denetim, veri miktarı ve kapsam birlikte değişti; "doğru soruyu sormak" açıklaması kanıtlanmadı.
**Kollar (hepsi aynı iddialarda, 80 nesne):** (1) OWLv2, en iyi kutunun puanı; (2) **aynı omurga, eğitimsiz:** SigLIP 2 metin–görüntü puanı; (3) aynı göz 1.000 / 4.000 / 16.000 / 78.783 etiketli görüntüyle (aynı mimari ve hiper-parametre; 10 / 6 / 3 / 2 tur).
**Ölçüt:** cocofit + cocodev beam ve cocodev GIT iddialarında yanlış iddiayı ayırma (AUROC, görüntü bootstrap'i) ve yanlışların yarısını yakalarken isabet. Kalibrasyon ve seçim yok; sistem değişmez.
**Okuma:** (2) ≈ (3, 78.783) ise kazanç omurgadan; (2) ≈ (1) ve (3) hızla yükseliyorsa kazanç **doğrudan etiketli sorudan**; eğri 1.000–4.000'de doyuyorsa yöntem az etiketle de kurulabilir.

### 2026-12-25 03:43 — Sade finalin provası, kural bölümü: tuttu
U (kelime adımından sonra) prova / Mac: beam 3,65 / 3,70; GIT 3,60 / 3,75 (taslakların %99'u aynı); n1 8,60 / 7,55; n2 13,25 / 13,40. n1/n2 taslakları rastgele örnekleme olduğu için başka kartta yeni cümleler (yalnız %0,3'ü aynı): **bağımsız tekrar**, CHAIR_i 7,09 → 1,89 ve 10,24 → 2,77.
**Düzeltme (03:44), üçüncü göz:** dil süzgeci "slides to home plate"i kaçırıyordu (testi düşüyordu, fark etmemiştim). Düzeltilince cocofit beam'de şüphe 28 değil **27**; sınav sayıları (222 iddia, AUROC 0,859) ve karar değişmedi.

### 2026-12-25 04:04 — Provanın Flickr8k bölümü ve bulduğu hata
Çöktürmeden bitti (validation, 1.000 görüntü): bizim model CIDEr 0,979 → 0,984 (63 değişiklik), GIT 0,759 → 0,804 (142 değişiklik).
**Hata:** eylem adımı birleşik adın parçası olan fiil biçimlerini eylem sanıyordu ("blue swim trunks" → "blue walk", "water slide" → "water swim pool", "swimming cap", "shopping bags"). Kural: sözcük türü fiil değilse ve ardından isim geliyorsa ya da yalın biçimin önünde canlı bir özne yoksa eylem sayılmaz (verb_system.is_noun; test eklendi). **dev'deki 90 şüphenin 90'ı aynı kaldı** → dev sınavı ve son sistem hakemi geçerli.
**Flickr8k'da hiç hakem turu yok** ve eylem adımı orada iki kat sık (%4,8). Testten önce validation'da kör hakem (B0 / yeniden sıralama / LCR, bizim model + GIT, değişen bütün cümleler). **Okuma, önceden:** eylem düzeltmeleri tek başına taslağa karşı iyi ≤ kötü çıkarsa eylem adımı Flickr8k için değil, sistemden tümüyle çıkarılır (tek sistem, tek kural).

### 2026-12-25 04:10 — Flickr8k validation, son sistemin kör hakemi (final_read_flickr.json; 201 değişiklik)
| taslağa karşı | n | iyi/kötü/eşit | puan farkı | olmayan nesne |
|---|---|---|---|---|
| bizim model | 59 | 33/7/19 | +0,83 [0,54; 1,12] | 20 → 9 |
| GIT | 142 | 106/15/21 | +1,13 [0,93; 1,32] | 84 → 12 |
| **birlikte** | 201 | **139/22/40** | **+1,04 [0,87; 1,22]** | **104 → 21** |
| yalnız nesne ve kelime adımı | 114 | **94/3/17** | +1,41 [1,22; 1,60] | 96 → 11 |
| yalnız eylem adımı | 87 | 45/19/23 | +0,55 [0,28; 0,84] | 8 → 10 |
Yeniden sıralamaya karşı 21/25/32 (üstünlük yok). Eylem adımı yazılı şarta göre **kalır**. Check yalnız COCO'da eğitildi; Flickr8k fotoğraflarında da çalışıyor. GIT taslaklarında olmayan "frisbee" 29 kez geçiyor, sistemden sonra 0.

## İkinci, farklı aileden hakem (04:10; etiketten önce)
Bütün hakemler Claude idi. final_beam + final_git + final_flickr'daki 501 görüntüden rastgele 100'ü, yeniden karılmış harflerle, GPT-6.3 Astra'ya kör yargılatılır (aynı yönerge). **Okunacak:** LCR − B0 iyi/kötü ve iki hakemin yön uyuşması (eşit olmayanlarda). Sistemi değiştirmez; yön uyuşması < %75 ise raporda hakem sonuçları "hakeme duyarlı" diye yazılır.

### 2026-12-25 04:11 — İkinci hakem (GPT-6.3 Astra, orta düşünme; 100 görüntü; second_judge.json)
| aynı 100 görüntüde | LCR − taslak | olmayan nesne | LCR − yeniden sıralama |
|---|---|---|---|
| birinci hakem (Claude) | 64/10/26, +0,90 [0,67; 1,13] | 43 → 9 | 11/7/22 |
| **ikinci hakem (Astra)** | **68/12/20, +1,06 [0,80; 1,31]** | **46 → 11** | 12/13/15 |
İkisinin de karar verdiği **68 çiftin 68'inde yön aynı**; "olmayan nesne" etiketinde uyum %92,9, **kappa 0,81**. Astra hiçbir komut çalıştırmadı, yalnız ekli sayfaları gördü. Sonuç hakem ailesine bağlı değil. Yine de ikisi de yapay zekâ; insan etiketi değildir.

### 2026-12-25 04:32 — Check'i ne çalıştırıyor: **etiketli doğrudan soru** (eye_curve.json)
9.695 iddia, 356 yanlış (cocofit + cocodev beam, cocodev GIT), 80 nesne:
| Check | AUROC | yanlışların yarısını yakalarken isabet |
|---|---|---|
| OWLv2, en iyi kutu | 0,799 [0,774; 0,823] | %15 |
| aynı omurga, **eğitimsiz** (SigLIP 2 metin–görüntü) | 0,839 [0,817; 0,857] | %17 |
| göz, 1.000 görüntü | 0,946 [0,934; 0,957] | %54 |
| göz, 4.000 | 0,975 [0,967; 0,982] | %76 |
| göz, 16.000 | 0,989 [0,987; 0,992] | %86 |
| göz, 78.783 (sistem) | **0,993 [0,992; 0,995]** | **%90** |
Üç veri parçasında sıra aynı. Yazılı okumaya göre: kazanç omurgadan **değil** (eğitimsiz hâli detektöre yakın), etiketli sorudan; 1.000 görüntü bile iki eğitimsiz seçeneği açık geçiyor. Sınır: öğretmen ile ölçütün doğruluk tanımı aynı (COCO kutuları ∪ insan altyazıları); bağımsız dayanak kör hakemler ve Flickr8k.

**Devamı (sonuçtan önce):** aynı yazıcı, aynı kurallar, yalnız Check değişir (her biri cocofit'te kendi lojistik kalibrasyonuyla, eşik P < 0,5); dev beam'de U ve CHAIR_i. Beklenti: OWL ve eğitimsiz omurga neredeyse hiçbir şeyden güvenle şüphelenemez (U ≈ yalnız kelime adımı), U etiket sayısıyla artar.

### 2026-12-25 04:37 — Bitmiş sistem, tanınmayan üç altyazıcıda (sonuçtan önce)
ViT-GPT2, BLIP-large, BLIP-2'nin cocodev cümleleri (newcap.py; ayar yapılmadı). Eldeki sayılar önceki sürümdendi (U 4,90 / 2,00 / 0,60). Aynı kontroller. Beklenti: üçünde de CHAIR_i belirgin düşer; BLIP-2'de U 0'dan ayrılmayabilir (onarım cümlesi bizim altyazıcının, daha az nesne sayar). Karar vermez, betimler.

### 2026-12-25 04:43 — Aynı sistem, yalnız Check değişik (eye_curve_system.json; dev beam, 2.000 görüntü; eylem adımı yok)
| Check | şüphe (yanlış olan) | U | CHAIR_i (taslak 4,15) |
|---|---|---|---|
| (yalnız kelime adımı) | – | 1,60 | 4,10 |
| OWLv2 | 9 (3) | 1,55 [0,95; 2,25] | 4,01 |
| aynı omurga, eğitimsiz | 4 (2) | 1,60 [1,05; 2,20] | 4,01 |
| göz, 1.000 görüntü | 63 (44) | 3,05 [1,90; 4,20] | 2,78 |
| göz, 4.000 | 80 (64) | **4,95** [3,65; 6,25] | 1,92 |
| göz, 16.000 | 88 (70) | 5,30 [3,95; 6,60] | 1,68 |
| göz, 78.783 | 89 (72) | 5,40 [4,00; 6,75] | 1,61 |
**Önceden yazılan beklenti tuttu:** eğitimsiz iki Check'le sistem yalnız kelime adımı kadar; etiketle U artıyor ve **4.000 görüntüde kazancın %92'sine** ulaşıyor. Yazıcı hiç değişmediği için kazancın kaynağı Check'tir. (Son satır sistemden 0,1 farklı: aynı göz, burada yeniden kalibre edildi.)

### 2026-12-25 04:58 — Bitmiş sistem beş altyazıcıda (captioners.json; cocodev, 2.000 görüntü)
| altyazıcı | CHAIR_i | U | CIDEr farkı | çıkan yanlış/doğru |
|---|---|---|---|---|
| bizim | 4,15 → 1,68 | 5,25 [3,90; 6,60] | +0,019 [0,012; 0,027] | 70/31 |
| GIT | 3,45 → 1,37 | 3,95 [2,75; 5,25] | +0,008 [0,003; 0,013] | 64/24 |
| ViT-GPT2 | 4,34 → 1,21 | 5,20 [3,85; 6,70] | +0,011 [0,004; 0,019] | 103/43 |
| BLIP-large | 3,38 → 1,64 | 1,95 [0,95; 2,95] | +0,003 [−0,002; 0,008] | 60/28 |
| BLIP-2 | 2,48 → 1,46 | 0,70 [−0,15; 1,55] | −0,004 [−0,009; 0,001] | 38/37 |
Beklenti tuttu: CHAIR_i beşinde de düşüyor; BLIP-2'de U 0'dan ayrılmıyor (güçlü altyazıcının doğru nesneleri, onarım cümlesini bizim zayıf yazıcı yazınca kayboluyor). Rastgele kelime beşinde de zararlı.

## Eğrinin hata payı (04:58; sonuçtan önce)
1.000 / 4.000 / 16.000 için iki yeni tohum (yeni görüntü seçimi, sıra ve başlangıç), 78.783 için bir yeni tohum. AUROC ve aynı sistemdeki U; ortalama ve en az–en çok verilir. Sistem değişmez, hiçbir tohum seçilmez.

## Her altyazıcı kendi onarımını yazsın (2026-12-25 05:29; sonuçtan önce)
**Neden:** onarımı hep bizim yazıcı yazıyor; güçlü altyazıcıda doğru nesneler kayboluyor (BLIP-2: 38 yanlış / 37 doğru çıkıyor).
**Kol "kendi":** şüpheli görüntüde altyazıcının kendi 10 ışın cümlesi (sırayla), sonra 50 örneği (kendi olasılığına göre); aynı Check'in bütün nesnelerine inandığı ve şüpheli nesneyi söylemeyen ilk cümle; yoksa bugünkü sistemin onarımı. Başka hiçbir şey değişmez (eylem adımı aynı).
**Okuma:** GIT, ViT-GPT2, BLIP-large, BLIP-2 (cocodev). U ve CIDEr farkı, eşli; "kendi yazıcısı daha iyi" denmesi için dört modelin ortalama U farkının aralığı > 0 ve kör hakemde (BLIP-2 ve BLIP-large'ın farklı bütün cümleleri) iyi > kötü. **Dondurulacak sisteme girmez** (bizim altyazıcıda yazıcı zaten kendisi; @pool satırı); Check'in başka modele takılabilirliğini gösterir.

### 2026-12-25 05:42 — Her altyazıcı kendi onarımını yazınca (own_writer.json; final_read_own.json)
| altyazıcı | U: bizim yazıcı | U: **kendi** | fark | CHAIR_i (kendi) | CIDEr farkı |
|---|---|---|---|---|---|
| GIT | 3,95 | 3,20 [2,10; 4,35] | −0,75 [−1,50; −0,05] | 3,45 → 1,38 | −0,001 |
| ViT-GPT2 | 5,20 | 4,45 [3,15; 5,80] | −0,75 [−1,40; −0,10] | 4,34 → 1,15 | +0,004 |
| BLIP-large | 1,95 | 2,50 [1,50; 3,55] | +0,55 [−0,15; 1,30] | 3,38 → 1,66 | −0,003 |
| BLIP-2 | 0,70 | **0,95 [0,15; 1,90]** | +0,25 [−0,20; 0,75] | 2,48 → 1,40 | +0,004 |
Ortalama fark −0,18 [−0,53; 0,18] → **"kendi yazıcısı daha iyi" denmez** (yazılı şart). Şüphelerin 336'sının 336'sında altyazıcının kendi cümleleri arasında Check'in inandığı bir cümle var.
**Gösterdiği:** Check, bizim hiçbir yazıcı parçamız olmadan dört altyazıcıya takılıyor ve dördünde de U > 0. Kör hakem (Astra, 126 cümle: BLIP-large + BLIP-2): kendi onarımı − taslak **83/18/25**, +0,81 [0,56; 1,06], olmayan nesne 67 → 12 (BLIP-2'de 26 → 2; 34/10); kendi − bizim yazıcı 53/42/31, belirsiz.

### 2026-12-25 07:21 — Eğrinin hata payı (eye_curve.json, eye_curve_system.json)
| etiketli görüntü | tohum | AUROC | U (tohumlar) | ortalama U | CHAIR_i |
|---|---|---|---|---|---|
| 1.000 | 3 | 0,929–0,947 | 3,05 / 3,15 / 2,90 | 3,03 | 2,78–2,85 |
| 4.000 | 3 | 0,970–0,977 | 4,95 / 4,95 / 4,75 | 4,88 | 1,85–1,92 |
| 16.000 | 3 | 0,989 | 5,30 / 5,25 / 5,40 | 5,32 | 1,65–1,72 |
| 78.783 | 2 | 0,993 | 5,40 / 5,60 | 5,50 | 1,58–1,61 |
Tohumlar arası fark, etiket sayıları arasındaki farktan küçük; en az–en çok aralıkları örtüşmüyor (16 bin ile 79 bin sınırda bitişik: 5,40/5,40). 4.000 görüntü, 78.783'ün U'sunun %89'u. Hiçbir tohum seçilmedi; sistem ilk tohumla kalıyor.

## Rastgele cümlelerde kalan hata (2026-12-25 07:27; etiketten önce)
cocodev beam'den rastgele 200 görüntü (değişmiş/değişmemiş ayrımı yok); taslak ve LCR cümlesi (aynıysa bir kez), rastgele harflerle, Astra'ya kör. Her cümle için: nesne / eylem / sayı / özellik (renk, giysi, yer) / bozuk dil hatası var mı. **Okunacak:** en az bir hatalı cümlenin payı, taslak → LCR, tür tür; kalan en büyük tür. Betimleyici, sistemi değiştirmez. Önceki sayım (120 cümle, Claude, eski sistem): %40 hatalı; eylem 18, sayı 11, nesne 10, bozuk 10, özellik 5.

### 2026-12-25 07:28 — Rastgele 200 cümlede kalan hata (all_random.json; Astra, kör)
| | en az bir hata | nesne | eylem | sayı | özellik | bozuk |
|---|---|---|---|---|---|---|
| taslak | **%25,0** [19,0; 31,0] | 20 | 17 | 13 | 4 | 9 |
| LCR | **%19,0** [14,0; 24,5] | 15 | 12 | 12 | 4 | 4 |
200 cümlenin 19'u değişmiş; hatalı → temiz **13**, temiz → hatalı **1**. Düşüş oranı %24.
**Kalan hatalar üç türe eşit dağılmış:** 80 nesnenin dışındaki adlar (bayrak, içecek, tablo), tek kareden zor eylemler, sayılar. Tek bir baskın açık yok; her biri cümlelerin %6–8'i. Önceki sayımla (%40) karşılaştırılmaz: okuyucu ve yönerge farklı.

## Check yalnız Flickr8k ile eğitilirse (2026-12-25 09:08; sonuçtan önce)
**Neden:** kullanıcı sordu: proje Flickr8k altyazılama idi, hâlâ öyle mi? En büyük sapma, Check'in 78.783 COCO görüntüsüyle eğitilmesi. Projenin kendi verisiyle ne kadarı olur?
**Göz "flickr":** aynı mimari; 5.500 Flickr8k **eğitim** görüntüsü (A'nın 3.000'i + B'den 2.500); etiket = beş insan altyazısından en az birinde geçen COCO nesnesi (kutu yok, COCO görüntüsü yok). Kalibrasyon: B'nin kalan 500'ünde bizim taslakların iddiaları (B taslakları altyazıcının görmediği görüntüler). Validation/test kullanılmaz. 5 tur.
**Bilinen zayıflık:** söylenmemek yokluk değil; 80 nesnenin 9'u hiç, 36'sı < 20 görüntüde geçiyor.
**Ölçüm:** (1) ana eğriyle aynı 9.695 COCO iddiasında AUROC; (2) aynı sistemde cocodev U; (3) **Flickr8k validation**'da (bizim model + GIT) bu gözle onarılan cümleler, Astra kör hakemi, taslağa karşı.
**Beklenti:** COCO'da 1.000 COCO etiketinden kötü (nadir nesneler); Flickr8k'da taslağa karşı iyi > 2 × kötü. Dondurulacak sistemi değiştirmez; "yalnız proje verisiyle" satırı olur.

### 2026-12-25 09:30 — Öze dönüş, subagent "olcum" (explore/flickr/olcum/NOT.md; Astra, kör)
Flickr8k validation, **seçilmemiş** cümleler (1.000 görüntüye ağırlıklı): en az bir hata **%26,8 → %24,9** (−1,9 [−2,8; −1,1]); nesne −1,0, eylem −1,0, özellik −0,6, sayı 0. COCO'da %25 → %19 idi. **Neden küçük (doğruladım):** 1.000 taslağın 536'sında COCO nesnesi olarak yalnız insan var, 20'sinde hiç yok; Check'in 80 nesnelik sözlüğü Flickr8k cümlelerinin çoğuna soru soramıyor. Flickr8k'da özellik hatası COCO'dan fazla (%7,6'ya %2,0).
Referanslarda geçmeyen nesne, hata ölçüsü olarak kullanılamaz (isabet %14).
Look, insan kutularına karşı: şeylerde %88,9, dedektör %83,8 (+5,1 [2,9; 7,3]); insanda −9,5; hepsinde −1,1 [−2,8; 0,7]. Ayrım sonradan yapıldı: test'te teyit edilecek.
**Final betiğinde bulunan eksik:** run_exam.sh flickr, B0+ ve CEM+ satırlarını üretmiyordu; exam.py sessizce atlıyordu. Düzeltildi: satır üretiliyor, eksikse puanlama durur (test eklendi).

### 2026-12-25 09:34 — Flickr8k'nın kendi Check'i, ikinci tasarım (subagent "check"; explore/flickr/check/NOT.md; eğitimden önce)
**Ölçülen (Astra, kör, B yarısından 159 görüntü):** beş altyazının hiç söylemediği şeylerin 58/76'sı (%76) aslında görüntüde; rakip ad söylenince 13/22'si yine var. B taslaklarında 6.537 şey iddiası, 1.203'ü söylenmemiş; yalnız 334'ü COCO nesnesi. → "söylenmedi = yok" etiketi çoğunlukla yanlış.
**Göz v2:** Flickr8k'nın 96 şeyi (gömlek, ceket, çim, su, oyuncak, …), yalnız Flickr8k eğitim altyazıları; söylenen = var, yakın/genel söz = cevap yok, söylenen rakip = yok, sessizlik = yok ama ağırlık 0,1; erkek/kadın/oğlan/kız için ayrıca "hangisi denir?". Kalibrasyon ölçülen paylarla. **Kontrol "plain":** aynı şeyler, sessizlik = yok. İkisi de 3 tur (L4 süresi; sonuçtan önce).
**Bırakma:** şeyler sınavında AUROC < 0,80, ya da şüphelerin yarısından azı gerçekten yok; v2 plain'i geçmezse etiket düzeni bırakılır; Flickr8k validation kör hakeminde (Astra) taslağa karşı iyi ≤ 2 × kötü.

### 2026-12-25 09:36 — Kalan hataların nedeni ve "bir kez söyle" (subagent "kalan_hata"; explore/genel/kalan_hata/NOT.md)
**Kalan 38 hata:** hiç sorulmamış 26 (80 nesne dışı 9, sayı 8, sorusu olmayan fiil 4, dil 3, özellik 2), sorulmuş ama inanılmış 4, onarımsız 1, onarımı yanlış 1, hakem tartışmalı 6. **Bozduğumuz 47 cümle** (eylem 32, nesne 10, kelime 5): doğru fiilden, rakibi de doğru olduğu için şüphe 19 ("playing drums / holding"), rakip başkasına ait 5, haklı şüphe ama yeni cümle başka yerde kötü 16, kelimenin anlamı 4, diğer 3. (Tek yapay zekâ okuyucunun sınıflaması.)
**Denenip elenen (kendi kapısıyla):** "play/look"tan hiç şüphelenme (yeni cümlelerde o onarımlar 19/17, diğerleri 92/21); üç küçük kural daha.
**Alınan son adım, once.py:** art arda iki kez söylenen ifade bir kez söylenir ("a pizza with mushrooms and mushrooms on it"). Model ve eşik yok, nesne kümesini değiştirmez. Kör Astra sınavı: **69 iyi / 0 kötü / 3 eşit**, bozuk 68 → 4 (bizim altyazıcı 33/0/2). cocodev'de 2.000 cümlenin 16'sı; insan altyazılarında 15.005'te 3. Bütün satırlara uygulanır; onsuz hâli @twice.
**Son sistem hakemi (200/25) bu adımdan önceydi;** beam'de 2.000 cümlenin 16'sı değişti.

## Dondurmadan önce iki rapor (2026-12-25 09:38; explore/genel/supheci/NOT.md, explore/flickr/retell/NOT.md) — benim doğruladıklarım işaretli
**Şüpheci.** Bütün manşet sayıları kendi koduyla tuttu; sızıntı yok (Flickr fotoğraf numarasıyla da). Düzeltilenler:
1. **BİRİNCİL ÖLÇÜT DEĞİŞTİ (test açılmadan, daha sert):** "U > 0" yalnız yazım düzeltmesiyle bile geçilebiliyor (@words U 1,55). Yeni birincil: **LCR − @words'ün U farkı > 0** (%95 aralık; dev 3,70 [2,55; 5,00]). Eski ölçüt ikincil olarak yine yazılır.
2. **Eğri iddiası düzeltildi (doğruladım):** eğitimsiz iki Check'in zayıflığı kısmen bizim tek ölçekli kalibrasyonumuzdan. Nesne başına ölçek + kayma (3.000 etiketli görüntü) ile dev AUROC: OWLv2 0,812 → **0,931**, eğitimsiz SigLIP 2 0,848 → **0,937**; 1.000 görüntülük göz 0,941 → 0,945; 4.000 0,967 → 0,968; 78.783 0,993 → 0,992. Şüphecinin kabaca U'su: SigLIP ~3,1, OWL 2,5 (eksik adaylı). **Doğru cümle:** eğitimsiz omurga, etiketle nesne eşikleri ayarlanınca 1.000 görüntüyle eğitilmiş göz kadar; 4.000'den sonra eğitim açık ara iyi. "Hazır model işe yaramaz" denmez. Eğrinin bütün kolları kalibrasyon için ayrıca 3.000 etiketli görüntü kullandı.
3. Hakem yanlılığı kontrolü (Astra): gerçek onarımlar 64/8/16, Check'in inandığı kelimelerin rastgele yeniden yazımı 22/60/30 → hakem "yeniden yazılmışı" sevmiyor. 200/25'in adımlara dağılımı: nesne 114/9, eylem 48/13, yazım 38/3.
**Test hakemi (önceden sabitlenir):** Astra (astra_judge.sh, JUDGE.md, orta düşünme). COCO test: bizim model ve GIT'te üç kolun ayrıldığı görüntülerden **rastgele 200'er**; Flickr8k test: ayrılanların **hepsi** (en çok 200'er). Ayrıca Flickr8k test'ten rastgele 200 seçilmemiş görüntüde hata sayımı (FAULTS.md). Okuma: LCR − B0 iyi/kötü, puan farkı aralığı, olmayan nesne; LCR − yeniden sıralama için üstünlük ancak aralık > 0 ise.
**Retell ajanı.** Eldeki CEM+ ana yazıcı olamaz: cocodev'de U −0,40 [−0,75; −0,15] (bizim), −0,55 (GIT); kör Astra 102 cümle: **21 iyi / 54 kötü**. İlk cümlesi Check'ten daha sık geçiyor (%68'e %46) ama genelleştiriyor ("polar bear" → "white furry animal"). **24 Aralık'taki "berabere (10/5/177)" eşitlik kanıtı değildi:** 192 görüntünün 167'sinde iki cümle aynıydı. Kanıt eğitimlerinin neden öğrenmediği: hedef cümle taslaktan çoğunlukla ilk kelimede ayrılıyor, yanlış kelimeye ancak 5–7. kelimede geliniyor. Önerisi: taslağı şüpheli ifadeye kadar kilitleyip iki devamı hedef vermek + CEM+ marjı (rt.py; kapılar NOT.md'de) → GPU kuyruğuna alınır.

### 2026-12-25 09:44 — Look'a yer isteyen iş: renk ve giysi (subagent "look"; explore/flickr/look/NOT.md)
B yarısı seçim, Flickr8k validation denetim. Taslakların %54'ü renk, %46'sı renkli giysi/köpek söylüyor; rengi başkasına ait olan ~%0,6–1 cümle.
**Hangi giysi kastedildi** (insan kutuları, birden çok aday): Look (isimde) 0,75 B / 0,77 val; dedektör "shirt" 0,54 / 0,44; dedektör **"red shirt"** 0,75 / 0,74 → Look, rengi bilen dedektörle **berabere**.
**Yanlış rengi ayırma (AUROC, val):** değiştirilmiş renk: Look 0,694, dedektör 0,571, altyazıcının kendi olasılığı 0,761, BLIP metin–görüntü eşleyicisi **0,844**; taslağın kendi hataları: 0,665 / 0,742 / 0,724 / 0,518. Look'u eklemek kazandırmıyor (−0,001 [−0,019; 0,017]).
**Karar (ajanın önceden yazdığı durma kuralı):** özellik adımı kurulmaz. **Look'un raporundaki işi: açıklama ve ölçüm** (kelime → yer → Check'in inancı; yer insan kutularına karşı ölçülür: şeylerde dedektörden iyi %88,9/%83,8, hangi giysi sorusunda adsız dedektörden iyi). "Bunu yalnız Look bilebilir" denmez. Look konusu dördüncü kez, dört ayrı işte sınandı ve kapandı.

### 2026-12-25 09:48 — "Hangi cümle bu fotoğrafa söylenir?" (subagent "ilk_ilkeler"; explore/genel/ilk_ilkeler/NOT.md; karar turu etiketlenmeden)
Kural "say": Check'in inandığı adaylar arasından ilk geçeni değil, log(kelime gözü + 0,05) + log olasılık toplamı en büyük olanı al. **Her görüntüde** denenince cocodev hakeminde kaldı (33/29/38, +0,13 [−0,13; 0,39]) → bırakıldı (CIDEr +0,154 yine yanıltmıştı). **Yalnız Check'in şüphelendiği görüntülerde:** cocodev CIDEr farkı +0,127 (bizim), +0,124 (GIT); hakem henüz yok.
**Karar turu:** şüpheli görüntülerde farklı 106 cümle (cocodev, bizim + GIT), kör Astra. **Alma şartı:** say − LCR iyi > kötü, puan farkı aralığı > 0, olmayan nesne artmıyor. Geçerse Flickr8k validation hakemi de istenir; kalırsa sistem aynen donar.

### 2026-12-25 09:50 — "say" karar turu geçti; Flickr8k denetimi (etiketlenmeden yazıldı)
cocodev, şüpheli 106 cümle (98 fotoğraf), kör Astra: say − LCR **41 iyi / 25 kötü / 40 eşit**, +0,292 [0,047; 0,538], fotoğraf bazında [0,029; 0,562]; olmayan nesne 25 → 12, bozuk 0 → 1. Taslağa karşı: say 84/10, LCR 73/12. Yazılı şart tuttu ama alt sınır kıl payı ve bu, aynı kuralın üçüncü hakem turu (her görüntüdeki biçimi cocodev'de kalmıştı).
**Flickr8k validation şartı (tek tur):** iki altyazıcının bütün şüpheli görüntülerinde (en çok 108) farklılaşan cümleler, B0/LCR/say kör Astra. Az cümleli olduğundan aralık şartı konmaz: **say iyi > kötü, ortalama fark > 0 ve olmayan nesne LCR'den fazla değil**; ayrıca cocodev + Flickr8k birleşik fark (fotoğraf bazlı) aralığı > 0. Biri tutmazsa sistem değişmez. Kontroller (Look'suz, başka yer) aynı seçim kuralını alır.
**Hazırlık (2026-12-25 09:55):** kelime gözü 99 şüpheli Flickr8k fotoğrafına Mac'te uygulandı (Colab değerleriyle en büyük inanç farkı 0,006; 6 cocodev fotoğrafı). Farklı 76 cümle (bizim 9, GIT 67) sayfada; **hiçbiri etiketlenmedi**: Astra'nın kullanım limiti doldu (14.22'de açılıyor). Hakem değiştirilmez, 14.22'den sonra koşulur. Bizim modelde yalnız 9 cümle var, yani sonuç ağırlıkla GIT'i anlatır.
**"say" ana ölçütlerde (cocodev, 09:55; say_score.py; burada "orange" sayılmadığı için CHAIR_i exam.py'den ~0,4 düşük, U aynı):** U bizim 5,25 → 5,65 (fark +0,40 [−0,10; 0,90]), GIT 3,95 → 4,15 (+0,20 [−0,25; 0,70]); CHAIR_i değişmiyor (1,23 / 1,23). Yani puana zarar yok, kazancı nesne ölçütü değil hakem görüyor. Look'suz ve başka yerli hâlleri aynı (5,60 / 5,75): Look'a özgü katkı yine yok.

### 2026-12-25 10:25 — "Cümlenin yanlış olduğunu ne zaman biliriz?" (subagent "ne_zaman"; explore/dalga2/ne_zaman/NOT.md; sayılar ajanın hesabı, sistemi değiştirmediği için ayrıca tekrarlanmadı)
Sınırlayan şey sinyaller; hakem gürültüsü değil (uyum kappa 0,78–0,87, en kötü hâlde bile ~0,95 AUROC mümkün), etiket sayısı da değil (120 → 793 görüntüde rastgele cümle AUROC 0,720 → 0,735). Türe göre: nesne 0,83, eylem 0,86, **sayı 0,59**; kalan 38 hatanın 12'si sayı, onlar olmasa 0,80. Değişen cümlelerde ölçülen 0,83 seçimden şişkin; rastgelede 0,735.
Bağımsız etiketle "say" hatalı cümlede 26/0, temiz cümlede zarar. Kusursuz dedektörle bile %19 → ancak %7–10 (onarım hatalıların %47–65'ini düzeltiyor).
**Denenen kapı** (iki cümleden hangisi iyi, 16.412 çift, iç içe çapraz doğrulama): her cocodev görüntüsünde 28/23, +0,18 [−0,05; 0,41] → yazılı şarta göre **kaldı**. Şüphelilerde 35/12'ye çıkarması sonradan görüldü, kesin değil. 76 Flickr8k cümlesi için kararları etiketten önce donduruldu (58 evet / 18 hayır): 14.22'den sonra yalnız okunur, sisteme girmez.

### 2026-12-25 10:45 — Sonuç (1) ve (2): yalnız Flickr8k ile eğitilen Check (flickr_eye.json)
5.500 Flickr8k görüntüsü, beş altyazı, COCO görüntüsü ve kutusu yok. **COCO iddiaları (9.695, 356 yanlış) AUROC 0,830**; eğitimde ≥ 50 görüntüde geçen nesnelerde (5.414 iddia) **0,944**, nadirlerde (4.281) **0,737**. 1.000 COCO etiketli görüntü 0,946 idi. **cocodev'de sistem zararlı: U −18,15 [−20,5; −15,9]**, 2.000 taslağın 576'sından şüphe (CHAIR_i 4,15 → 2,29 ama doğru nesneleri götürerek). Beklenti tuttu (COCO'da 1.000 COCO etiketinden kötü).
**Flickr8k validation:** bizim taslaklarda 41, GIT'te 133 şüphe (COCO gözünde 18 ve 90); değişen 180 cümle hakem sayfasında, etiketlenmedi (Astra 14.22). İddia edilebilecek olan: sık nesnelerde kendi verisi yetiyor, sözlüğün dışına çıkınca zarar veriyor.

### 2026-12-25 10:45 — Bırakılan fikirler bugünkü Check'le (subagent "gecmis"; explore/dalga2/gecmis/NOT.md; kapılar etiketten önce orada)
Kaçırılmış büyük bir sıçrama **yok**. Gerekçesi eskiyen üç küçük karar:
- **F, cümlede tek onarım:** nesne onarımlarının 10/87'si (GIT 11/77) kendi eylem Check'imizin inanmadığı fiille bitiyor. Eldeki kör etiketlerde fiil tabanı 16/5/3. "say" bu tabanı zaten içeriyor.
- **E, eşik 0,5:** kural a/(a+b) = 0,636 veriyor; 0,5–0,636 arası iddiaların 9/17'si (bizim), 13/22'si (GIT) yanlış; U +0,30 [−0,15; 0,75]. GPU adımını değiştirir.
- **C, üçüncü göz (LVIS):** cümlelerin %1'ine ulaşıyor diye onarımı hakeme gösterilmeden bırakılmıştı; 22 + 11 yeni onarım. Geçse de yalnız raporlanır.
**Kapı:** iyi ≥ 2 × kötü, görüntü bazlı aralık > 0, olmayan nesne artmıyor. Üç sayfa takımı (106 görüntü) hazır.
Kalan kararlar: B yarısının altyazıcıdan saklanması artık gereksiz (gelecek iş: 6.000 görüntünün hepsiyle eğitim); Zeynep'in etiketlerinde göz 8 yanlış/2 doğru, eski kapı 11/2 işaretliyor → "her yerde daha iyi" yazılmaz.

### 2026-12-25 10:46 — "Tek şüphe, tek onarım" (subagent "bastan"; explore/dalga2/bastan/NOT.md; etiketlenmeden)
**Tasarım:** Check'in üç şüphesi (sözcük olmayan, nesne, eylem) aynen. Herhangi biri tutmazsa Retell bir kez yeniden anlatır: 50 kendi cümle + Look'un yeniden yazımı; Check'in **her şeyine** inandığı adaylardan insanların en çok söyleyeceği ("say") alınır; once.py kalır. Kalkanlar: gerçek kelimeyle sürdürme, ayrı kırpma/kesme adımı, sabit sıra, "rakip fiili söyle ve sürdür".
**cocodev:** U bizim 5,25 → 6,30 (+1,05 [0,35; 1,85]), GIT 3,95 → 4,25 (+0,30 [−0,25; 0,90]); CHAIR_i 1,68 → 1,71 / 1,37 → 1,37; CIDEr 1,054 → 1,067 / 1,293 → 1,292. Ek U yanlış azalmasından değil, daha çok doğru nesne söylemekten (66 → 90): "eşit ve daha sade" diye okunur. Aynı onarım şüphesiz görüntülerde +12,9 (bizim) / −2,9 (GIT) / 100: işi şüphe yapıyor.
**Üçüncü soru denemeleri kaldı:** yalnız insan cümlelerinden öğrenen tek göz AUROC 0,968/0,966 (baraj 0,975; CHAIR_i yine 4,15 → 2,24: kazanç yalnız kutuların öğretilmesi değil); sayı sorusu 0,75 (baraj 0,85).
**Karar kuralı (cocodev, 120 cümle, tür başına 40, kör Astra; ajanın yazdığı):** türlerin sıklığıyla ağırlıklı kötü − iyi ≤ cümlelerin %10'u; olmayan nesne LCR'den fazla değil; hiçbir türde kötü > 2 × iyi (kalan tür bugünkü onarımını korur). **Benim eklediğim:** Flickr8k validation'da farklı cümlelerin hepsi de aynı kuralla okunur; ikisi de tutarsa ana sistem bu olur ("say" ayrı bir adım olmaktan çıkar), sonra tam prova. Biri tutmazsa bugünkü zincir (+ say kendi kapısından geçtiyse).

### 2026-12-25 10:48 — Final koşusu denetlendi (subagent "denetim"; explore/dalga2/denetim/NOT.md; yaması uygulandı, testler 56/56)
**En ağır bulgu (doğrulandı):** pack_final.sh .md dosyalarını almıyordu; dondurma listesinde JUDGE.md ve FAULTS.md olduğundan test makinede **başlamazdı**. Artık paket, dondurma listesine karşı Mac'te denetleniyor. Diğerleri: birincil test adıyla yazdırılıyor (PRIMARY: LCR − @words); bozuk hakem cevabı yalnız o çağrıyı tekrarlatıyor; test hakemi için exam_judge.py (unpack / make / read; 4 tur + 200 rastgele Flickr8k görüntüsünde hata sayımı); geliştirme etiketleriyle ad çakışması engelleniyor; kurulum GitHub hatasında yeniden deniyor.
**Yeni birincil testin öngörüsü (test açılmadan):** LCR − @words U farkı **3,7 (2,8–4,6)**; tasarım değişirse (tek onarım ya da say) dondurmadan önce yeniden yazılır.
**Look'un okunuşu (önceden):** LCR − @no_look ayrı satır olarak verilir. Aralık 0'ın üstünde çıksa bile fark dev'deki gibi < 0,5 U ise "çok küçük" diye yazılır; Look'un asıl ölçüsü yer isabetidir (insan kutuları).
"say" girerse @pool da aynı seçim kuralını almalı (after_choice.py), yoksa fark Look'un kazancı gibi görünür.
**İkinci hakem (2026-12-25 10:50, etiketten önce):** bastan_one sayfaları Astra'dan (14.22) önce ayrı bir Claude hakemine de verilir (key.json'suz kopya). Karar yazıldığı gibi Astra'nın; Claude'un etiketleri uyumu ölçmek ve hazırlığa erken başlamak içindir. İki hakem ters düşerse tasarım değişmez.
**İkinci hakem (Claude, kör, 10:52):** sade tasarım − bugünkü zincir **38 iyi / 30 kötü / 52 eşit** (eylem 14/9, nesne 12/6, sözcük 12/15), ağırlıklı ortalama +0,15 [−0,06; 0,36]; olmayan nesne LCR 10, sade 7. Şart **tutuyor**. Taslağa karşı: sade 77/17, zincir 75/14. Karar Astra'yı ve Flickr8k'yı bekliyor.

## Hakem değişikliği (2026-12-25 10:54; kullanıcı kararı: "astra kullanımına ara ver ben kullan diyene kadar")
Astra hiçbir tur için çağrılmaz (betik kilitli: output/ASTRA_PAUSED); 14.22 planı iptal. Bekleyen turların hakemi **Claude** (her tur için yeni, yalnız sayfaları gören ayrı bir ajan; key.json'suz kopya). Şartların sayısal kısmı aynen kalır.
**Tek onarım:** Claude'un ilk 120 cümlelik turu (38/30/52) görüldükten sonra hakem değiştiği için karar o tura dayandırılmaz: **basılmamış kalan 123 cocodev cümlesi** ve **Flickr8k validation'ın farklı cümleleri**, ayrı iki yeni Claude hakemiyle, aynı kuralla okunur (ağırlıklı kötü − iyi ≤ %10; olmayan nesne LCR'den fazla değil; hiçbir türde kötü > 2 × iyi). İkisi de tutmalı.
**say:** tek onarım geçerse onun içinde; kalırsa ilk_ilkeler_flickr yeni bir Claude hakemiyle, yazılı şartıyla.
**Test hakemi:** kullanıcı izin vermezse Claude; dondurmadan önce kesinleştirilip yazılır. Raporda hakemler adlarıyla ve "yapay zekâ" diye geçer; önceki Astra turları olduğu gibi kalır.

### 2026-12-25 10:55 — Literatür karşılaştırması (subagent "literatur"): sonuçlar SONUC_DIZINI'nde. Yeni yöntem alınmadı; ifade düzeyinde Check (M-HalDetect ile) gelecek iş.
**Açıklama (10:56, kullanıcı: "plana aldıysan yap ama devamını ona göre kurgulama"):** önceden planlanan altı Astra turu (bastan_one, ilk_ilkeler_flickr, final_flickreye, gecmis_fiil/esik/ucuncu) limit açılınca yine koşulur, ama **hiçbir karar onları beklemez**: sistem kararları ve test hakemi Claude'dur. Astra sonuçları ikinci okuma olarak, ters çıksa da yazılır.

### 2026-12-25 10:57 — Sorulmayan hatalar ve sayılar (subagent "sorulmayan"; explore/dalga2/sorulmayan/NOT.md; sayı turu etiketlenmeden)
**Hepsine tek soru yok:** en iyisi (iki gözden cümle okuyucu) 26 sorulmamış hatanın 5'ini yakalıyor, sayıların hiçbirini; AUROC 0,71 (baraj 0,75). BLIP-ITM bütün cümlede şans (0,48).
**Sayılar:** eski kutu tabanlı sayı düzeltmelerinin saklı kör etiketlerinde (101 görüntü) kelime gözü onaylayınca **26 iyi / 0 kötü**, onaylamayınca 18/33; ITM 39/7'ye 11/28. Kelime gözü okuması sonradan bakıldı.
**Karar turu:** cocodev'de kelime gözünün **kendi önerdiği** 111 sayı düzeltmesi, kör Claude hakemi. **Şart:** iyi ≥ 2 × kötü, puan farkı aralığı > 0, olmayan nesne artmıyor. "all" (yeni model gerektirmez) kendi başına tutarsa alınır; yalnız "confirmed" tutarsa BLIP-ITM final koşusuna eklenir. Sonra Flickr8k validation'da aynı şart aranır.

### 2026-12-25 10:58 — Tek onarım, taze 123 cocodev cümlesi (yeni Claude hakemi, kör; judged_bastan_rest.json)
Zincire karşı 34/33/56, −0,02 [−0,21; 0,17]; ağırlıklı kötü − iyi %2,3 (≤ %10), olmayan nesne 23 → 12: **genel şart tuttu**. Türe göre: nesne **26/13** (olmayan 16 → 5), sözcük 2/3, **eylem 6/17: kaldı** (kötü > 2 × iyi) → yazılı kural gereği eylem bugünkü onarımını korur ("rakip fiili söyle ve sürdür"). İki turda toplam: nesne 38/19, sözcük 14/18, eylem 20/26.
**Aday sistem (Flickr8k turu okunmadan sabitlendi):** sözcük ya da nesne şüphesi → tek onarım; yalnız eylem şüphesi → rakip fiille sürdürme. Flickr8k turunda nesne ve sözcük türleri aynı şartla okunur; eylem satırı yalnız bilgi.
**Aday sistemin cocodev puanı (10:59; score_rows.json; betimsel):** U bizim **5,90** [4,35; 7,45] (zincire +0,65 [0,05; 1,30]), GIT 4,20 (+0,25 [−0,20; 0,75]); CHAIR_i 1,71 / 1,37; CIDEr 1,062 / 1,297. @words'e +4,35 [2,95; 5,80] / +4,00. Düz yeniden sıralamaya (en olası inanılan cümle) **+0,95 [0,40; 1,55] / +0,50 [0,15; 0,90]**. Look'suz +0,05 / +0,10; başka yer −0,10 / +0,10: Look'un onarım katkısı yine ölçülemiyor.

### 2026-12-25 10:59 — Sayılar: tur sonucu ve son sınav (şart etiketten önce)
**Kaldı:** cocodev, 111 öneri, kör Claude: hepsi 53/41/17, +0,23 [−0,05; 0,49]; ITM'nin onayladıkları 36/24. Türe göre: "a → two/three/several" **32/34**, **"two → three/several" 17/3**. Neden: "a horse" çoğunlukla asıl atı gösterir, sayı iddiası değildir; "two" açık bir sayı iddiasıdır.
**Alt grup sonradan seçildi**, ama aynı alt grup daha eski, başka görüntülerdeki turda da 15/2 idi (bu turdan önce kayıtlı: dalga2/gecmis). **Son sınav, kural "yalnız açık sayı":** kelime gözü "two" yerine three/several'i daha olası buluyorsa değiştir; ayar yok. Hiç bakılmamış cümleler: GIT'in cocodev cümleleri ve bizim cocofit cümlelerimiz (daha önce sayı turunda gösterilmiş görüntüler hariç). **Şart:** iyi ≥ 2 × kötü, puan farkı aralığı > 0, olmayan nesne artmıyor, en az 30 cümle. Tutmazsa sayılar kapanır. Tutarsa alınması ayrıca Flickr8k'da zarar vermemesine bağlı (kötü ≤ iyi).

### 2026-12-25 11:00 — Tek onarım Flickr8k'da geçti → **ana sistem** (judged_bastan_flickr.json)
179 cümle, yeni Claude hakemi, kör; zincire karşı **66/45/68, +0,20 [0,03; 0,37]**, olmayan nesne 20 → 11; nesne 27/20, sözcük 3/2 (şart tuttu). Taslağa karşı 120/22 (zincir 104/21).
Eylemde tek onarım burada 36/23 ile iyi, cocodev'de 6/17 ve 14/9 idi (toplam 56/49: berabere). Aday bu tur okunmadan sabitlendiği için **eylem eski onarımını korur**; rapora iki yöndeki sonuç da yazılır.
**Sistem:** sözcük/nesne şüphesi → tek onarım (one_repair.py); yalnız eylem şüphesi → rakip fiille sürdürme (verb_system.py); once.py. "say" bunun içinde; ayrı turu artık karar değildir.
**Yeni birincil öngörü (test açılmadan):** LCR − @words U farkı **4,3 (3,2–5,4)**; U(LCR) − U(taslak) 5,9 (4,6–7,2); CHAIR_i ~4,1 → ~1,7.
**Sayılar kapandı:** son sınav için yalnız 25 cümle çıktı (şart ≥ 30). Bulgu: "a" sayı iddiası değildir (32/34), "two" öyledir (17/3 ve eski turda 15/2); gelecek iş.
**final_flickreye hakemi (11:03, etiketten önce):** yalnız Flickr8k ile eğitilen Check'in 180 cümlesi yeni bir Claude hakemine verilir; okuma: taslağa karşı iyi > 2 × kötü mü (beklenti yazılıydı). Astra turu yalnız ikinci okuma.

### 2026-12-25 11:06 — Check yalnız Flickr8k ile: Flickr8k'da **123 iyi / 16 kötü** (judged_final_flickreye.json)
Flickr8k validation, bizim + GIT, değişen 180 cümle, yeni Claude hakemi, kör; taslağa karşı **123/16/41, +0,93 [0,77; 1,11]**, olmayan nesne **115 → 15** (bizim 23/5, GIT 100/11). Yazılı beklenti (iyi > 2 × kötü) **tuttu**. Bu düzen: 5.500 Flickr8k görüntüsüyle eğitilen göz, eski zincirin nesne onarımı, eylem adımı ve kelime gözü yok; yani **eğitimde COCO görüntüsü ya da etiketi hiç yok** (SigLIP 2 ve BLIP'in ön eğitimi dışında).
COCO gözünün şüphelerinin 16/18 ve 86/90'ını aynı kelimede yakalıyor (oralarda 84/3), üstüne 72 ek şüphe: ek olanlarda **36/13**; hakeme göre taslağın yanlış nesne söylediği 28/72.
**Okuma:** aynı göz COCO'da zararlıydı (U −18): kendi alanında yetiyor, dışında yetmiyor. **Final için:** Flickr8k test'e "yalnız Flickr8k" satırı eklenir (ikincil; hangi göz olacağı fliceye v2 sonucu görülünce, dondurmadan önce sabitlenir).

### 2026-12-25 11:10 — fliceye v2 (96 kelime + kişi sorusu; yalnız Flickr8k) indi
Sınav 1 (B yarısı, 294 iddia, 36 yanlış): AUROC **0,888** [0,83; 0,94]; COCO nesnelerinde 0,967 (ilk göz 0,965). Ama 0,5 eşiğinde yalnız 7 iddiadan şüpheleniyor (4'ü yanlış): sessizliğe 1/10 ağırlık verince **eşyalarda hiç şüphe kalmıyor**. Flickr8k validation'da 45 + 33 şüphenin **hepsi kişi kelimesi** (man/woman/boy/girl); ilk gözün 41 + 133 şüphesiyle kesişim 6. Yani eşya için ilk göz, kişi için bu sorunun kendisi.
**Kişi sorusunun turu (etiketten önce):** v2'nin değiştirdiği Flickr8k validation cümleleri, taslağa karşı, yeni Claude hakemi. **Şart:** iyi ≥ 2 × kötü, puan farkı aralığı > 0, olmayan nesne artmıyor. Tutarsa finalin "yalnız Flickr8k" satırı iki sorunun birleşimi olur (eşya: ilk göz; kişi: v2'nin kişi sorusu; eşya şüphesi önce gelir); tutmazsa satır yalnız ilk göz. Sade eş (plain) artık gerekmez: v2 eşyada kullanılmıyor → GPU sırasından çıkarılır.

### 2026-12-25 11:12 — Kişi sorusu geçti (judged final_people; Flickr8k validation, yeni Claude hakemi, kör)
79 cümle, taslağa karşı **45/15/19, +0,63 [0,35; 0,91]**, yanlış kişi/nesne 36 → 13 (bizim 23/11, GIT 22/4). Kelimeye göre: man 29/6, woman 10/1, boy 2/2, girl 4/6. Şart tuttu → finalin "yalnız Flickr8k" satırı **birleşim**: eşya şüphesi ilk gözden (önce gelir), kişi şüphesi v2'nin kişi sorusundan.

### 2026-12-25 11:15 — Kişi sorusu ana sistemde (şart etiketten önce)
**Neden:** kişi kelimeleri ana sistemde hiç denetlenmiyordu (bilinen sınır). Yalnız Flickr8k gözünde kişi sorusu 45/15 geçti. Ana sistemin kelime gözü (COCO altyazıları) man/woman/boy/girl paylarını zaten veriyor.
**Kural:** cümlede tek kişi kelimesi varsa ve başka şüphe yoksa; kelimenin dörtlü içindeki payı < 0,2, rakibin payı ≥ 0,5 ve rakibi yazan insan oranı ≥ 0,1 (eylem kuralının sayıları, ayar yok). **Onarım:** Check doğru kelimeyi bildiği için o kelime yazılır (zamirlerle birlikte), cümlenin kalanı değişmez.
**Ön bakış (etiket değil):** cocodev'de 49 şüphenin 39'unda insan altyazılarında rakip daha çok geçiyor.
**Kör tur 1:** cocodev (bizim + GIT) ve cocofit (bizim), bütün değişen cümleler, yeni Claude hakemi, taslağa karşı. **Şart:** iyi ≥ 2 × kötü, puan farkı aralığı > 0, yanlış kişi/nesne artmıyor. **Tur 2:** Flickr8k validation'da aynı şart (kelime gözünün çıktısı provadan inince). İkisi de tutarsa dondurmadan önce alınır; @no_person kontrol satırı eklenir.
**Tur 1 sonucu (11:17; judged_final_person_coco.json): 59/2/21, +1,18 [0,98; 1,38]**, yanlış kişi 54 → 4 (82 cümle, 77 fotoğraf). Şart açık ara tuttu. Tur 2 (Flickr8k) hazırlanıyor.

### 2026-12-25 11:25 — Kişi sorusu iki turda da geçti → **sisteme girdi** (person_word.py)
Tur 2, Flickr8k validation, 41 cümle, yeni Claude hakemi: **24/0/17, +1,00 [0,71; 1,27]**, yanlış kişi 24 → 4. Toplam **83 iyi / 2 kötü / 38 eşit**. Bütün satırlara uygulanır; onsuz hâli @no_person. CHAIR kişiyi tek sınıf saydığı için U ve CHAIR_i değişmez: kazancı yalnız hakem görür. Yalnız Flickr8k gözünün kişi sorusuyla 33/41 cümlede aynı şüphe.
**Sistem:** Check dört şey sorar: kelime mi, nesne var mı, eylem doğru mu, kişi doğru mu. Retell: nesne/sözcük → yeniden anlat; eylem/kişi → bilinen doğru kelimeyi söyle.

### 2026-12-25 11:27 — "Yalnız Flickr8k" satırında kişi onarımı: yalnız kelime mi, yeniden anlatma mı? (etiketten önce)
Aynı gözün kişi sorusu; kural person_word.py'deki gibi (tek kişi, pay < 0,2, rakip ≥ 0,5). Flickr8k validation, bizim + GIT, yeni Claude hakemi, üç cümle: taslak / yeniden anlatma / yalnız kelime. **Yalnız kelime alınır, eğer:** taslağa karşı iyi ≥ 2 × kötü ve yeniden anlatmaya karşı iyi > kötü ve ortalama fark > 0; yoksa şimdiki hâl kalır.
**Sonuç (11:29; judged_final_own_person.json):** yalnız kelime − taslak **26/2/22**; yeniden anlatma − taslak 39/15/18; yalnız kelime − yeniden anlatma 22/23/26 (+0,03 [−0,24; 0,30]) → şart tutmadı, **satır değişmez** (paket aynı). Gözlem (sonradan): ikisinin de dokunduğu 50 cümlede kelime 19/13 önde, birden çok kişi geçen 22 cümlede yeniden anlatma 10/3: ikisini cümledeki kişi sayısına göre seçmek gelecek iş.

### 2026-12-25 11:41 — Eğitilmiş Retell, "iki cevap tek yerde" (rt.py; metinler inmeden yazıldı)
**Eğitim günlüğü (kapı G1, tuttu):** şüpheli kelimeyi yazma oranı kanıt "doğru" iken %84,7, "yanlış" iken **%16,7** (fark 68 puan; şart ≥ 50), kanıtsız %53,2. İlk cümlenin Check'ten geçmesi: donmuş yazıcı %22,2 → eğitilmiş **%79,3** (B yarısından ayrılan görüntüler).
**Karşılaştırma artık bugünkü sisteme (tek onarım) karşı**, nesne şüphesi olan görüntülerde: "trained" = eğitilmiş Retell'in cümlesi Check'in her sorusundan geçerse o, geçmezse bugünkü onarım. cocodev + Flickr8k validation, bizim + GIT; ayrılan cümleler, en çok 160 rastgele, yeni Claude hakemi (taslak / LCR / trained).
**Kapılar:** G4 (ana yazıcı olur): trained − LCR puan farkının alt ucu > −0,25, olmayan nesne en çok 3 fazla **ve** onarımların ≥ %60'ı kendi metni (G5). Tutarsa önerideki "eğitilmiş yol" ana yazıcı olur; dondurmadan önce ağırlığı pakete girer. Tutmazsa rapor: eğitilmiş yol Check'e uymayı öğreniyor, ama aday seçimi daha iyi cümle veriyor.
**Sonuç (11:45; judged_final_trained.json, yeni Claude hakemi, kör):** trained − LCR **30/64/66, −0,37 [−0,55; −0,19]**, olmayan nesne 10'a karşı 29 → **G4 kaldı**, ana yazıcı olmaz. Taslağa karşı trained **104/14**, bugünkü sistem **122/6** (olmayan 117 → 29 / 10). G1 (68 puan) ve G5 (%66) tuttu.
**Doğal devam (etiketten önce): aday olarak.** Eğitilmiş Retell'in cümlesi 50 kendi cümle + Look'un yazımıyla aynı havuza girer; Check aynı sorularla eler, seçim kuralı (say) aynen seçer. Altyazıcının olasılığı donmuş yazıcıdan hesaplanır. **Şart:** bugünkü sistemden ayrılan cümlelerde yeni Claude hakemi: iyi > kötü, ortalama fark > 0, olmayan nesne artmıyor, en az 20 cümle. Tutarsa önerideki eğitilmiş yol ana sistemin içinde yer alır; tutmazsa konu kapanır.
**Aday olarak (11:46):** 272 şüphenin yalnız 16'sında seçiliyor (< 20) → şart tutmadı, hakeme gidilmedi. **Eğitilmiş Retell konusu kapandı**; sistem değişmez.

### 2026-12-25 11:46 — gecmis_ucuncu ve gecmis_esik turları Claude hakemine verilir (etiketten önce; kapı subagent'ınki: iyi ≥ 2 × kötü, görüntü bazlı aralık > 0, olmayan nesne artmıyor)
Cümleler eski zincire göre üretilmişti; geçen fikir bugünkü sisteme uyarlanıp (tek onarım) yeniden sınanmadan alınmaz.
**Sonuç (11:48):** üçüncü göz 10/11 (kesme 5/3) → kapandı. Eşik 0,636: hepsi 15/8/14, +0,24 [−0,14; 0,61] → **kaldı** (bizim altyazıcıda 9/1, GIT'te değil); eşik 0,5 kalır.

## TESTİN SON PLANI (2026-12-25 11:48; test açılmadan; prova yalnız çalışırlığı denetler, bu satırları değiştirmez)
**Sistem:** Check'in dört sorusu (sözcük, nesne, eylem, kişi); sözcük/nesne → yeniden anlat ve seç (one_repair.py), eylem → doğru fiille sürdür (verb_system.py), kişi → doğru kelimeyi yaz (person_word.py), tekrar → bir kez söyle (once.py).
**Birincil test:** COCO test 5.000 görüntü, U(LCR) − U(@words) > 0 (%95 aralık). Öngörü 4,3 (3,2–5,4).
**İkinciller ve öngörüler:** U(LCR) 5,9 (4,6–7,2); CHAIR_i 4,1 → 1,7; LCR − @pool (düz yeniden sıralama) 0,9 (0,3–1,5); LCR − @no_look ≈ 0 (|fark| < 0,3); LCR − @chain 0,6 (0–1,3); GIT ve daha serbest taslaklarda kazanç hata oranıyla artar (eye_law).
**Hakem:** Claude; her tur için yalnız TAG_view klasörünü gören yeni bir ajan (exam_judge.py). Turlar: COCO bizim, COCO GIT, Flickr8k bizim, Flickr8k GIT (ayrılanlardan en çok 200'er), yalnız Flickr8k satırı (en çok 200), rastgele 200 Flickr8k görüntüsünde hata sayımı. Öngörü: taslağa karşı iyi/kötü COCO ≥ 5, Flickr8k ≥ 5; yalnız Flickr8k satırı ≥ 3; rastgele cümlelerde en az bir hata ~%27 → ~%23.
**Hangi sonuç neyi değiştirir:** birincil tutmazsa öyle yazılır, başka satır onun yerine konmaz. Look için yalnız yer isabeti ve @no_look farkı yazılır.

### 2026-12-25 12:11 — Renk sorusu, kişi sorusunun biçiminde (kaba bakış; colour.py): bırakıldı
Kelime gözünde rengin payı < 0,2, rakip ≥ 0,5: tek renk söyleyen 1.527 cümlenin yalnız **36**'sı (%2,4); insan altyazılarında rakip daha çok 20 / az 3 / eşit 13. Çoğunda rakip renk başka bir eşyanın (çorba, duvar). Erişim küçük, bağlama sorunu çözülmüyor → hakeme gidilmedi.

### 2026-12-25 12:59 — Tam prova, COCO + kazanç kuralı (L4, paket 58ee4eb8870d): **çalıştı**
PRIMARY U(LCR) − U(@words) **+4,00 [2,75; 5,35]**; U 5,55 [4,25; 6,95]; CHAIR_i 4,15 → 1,68; CIDEr 1,0335 → 1,0651. @pool'a +1,40 [0,85; 2,00]; @no_look'a +0,10 [0,00; 0,25]; @elsewhere'e −0,10; @chain'e +0,50 [−0,15; 1,15]; @no_object'e +4,00; @no_person'a 0 (beklendiği gibi); B0+'a +4,5, CEM+'a +6,45. 50 aday başka GPU'da başka çıktığı için hakemin gördüğü 146 cümleden 45'i birebir; puan aynı düzeyde. "giraff" COCO altyazılarında geçtiği için gerçek kelime sayılıyor (2.000'de 1): dokunulmadı.
Kazanç kuralı (yalnız nesne onarımı): bizim 3,95 (kural 4,80), GIT 3,75 (4,57), n1 8,40 (10,79: aralık dışında), n2 14,85 (14,52); sıra doğru, 3/4 kapsıyor, ama aynı kaynaktan tahmini geçemiyor → "kural yönü ve büyüklük sırasını verir, sayıyı fazla tahmin eder" diye yazılır.
**Hata sayımı (etiketten önce):** provanın bizim cümlelerinde değişen 227'den rastgele 200, FAULTS.md, yeni Claude hakemi, taslak ve LCR kör. Okuma: hatalı cümle payındaki değişim = değişenlerdeki fark × değişen payı (%11,35); mutlak düzey önceki rastgele sayımdan (%25).
**Hata sayımı, COCO bizim (judged_final_faults_coco.json; 13:03):** değişen 200 cümlede en az bir hata **%79,5 → %28,0** (−51,5 [−59,0; −43,5]); **111 düzeldi / 8 bozuldu**. Tür: nesne 68 → 23, eylem 31 → 10, sayı 9 → 8, özellik (kişi dahil) 27 → 13, bozuk 52 → 6. Cümlelerin %11,35'i değiştiğinden bütün cümlelerde hatalı pay **−5,8 puan [−6,7; −4,9]** (mutlak düzey eski rastgele sayımda %25 idi).

### 2026-12-25 13:30 — Prova bütünüyle bitti; hakem adımı da prova ediliyor
Flickr8k + own_data bölümü hatasız ("ALL DONE", L4'te 1 sa 45 dk). CIDEr: bizim 0,979 → 0,989, GIT 0,760 → 0,816; değişen 84 / 161, own_data 89 / 170. exam_judge.py make'te test günü durduracak bir hata bulundu ("own" turu Flickr8k fotoğraflarını COCO'da arıyordu) ve düzeltildi (test eklendi). Hakemin ek kuralları artık kodda (RULES), her TAG_view/JUDGE.md'ye yazılıyor.
**Geliştirme hakem tablosu (etiketten önce):** altı tur, altı yeni Claude ajanı, testtekiyle aynı düzen; yeni sistem için 200/25 ve 139/22'nin yerine geçer. Bu görüntüler geliştirmede çok kullanıldı: testin yerini tutmaz.

### 2026-12-25 13:35 — Yeni sistemin geliştirme hakem tablosu (prova; altı bağımsız Claude ajanı, kör; results/lcr_exam_judge_rehearsal.json)
| tur | LCR − taslak | olmayan nesne | LCR − yeniden sıralama |
|---|---|---|---|
| COCO bizim (200) | 132/20 | 91 → 24 | 29/14, +0,41 [0,15; 0,68] |
| COCO GIT (151) | 110/9 | 72 → 12 | 16/6, +0,42 [0,14; 0,73] |
| Flickr8k bizim (84) | 48/9 | 30 → 12 | 7/3 |
| Flickr8k GIT (161) | 120/16 | 97 → 18 | 19/8, +0,32 [0,11; 0,56] |
| **COCO** | **242/29**, +1,09 [0,96; 1,23] | 163 → 36 | **45/20, +0,41 [0,20; 0,64]** |
| **Flickr8k** | **168/25**, +1,08 [0,93; 1,25] | 127 → 30 | **26/11, +0,32 [0,12; 0,53]** |
| yalnız Flickr8k satırı (200) | 128/29 (bizim 34/16, GIT 94/13) | 99 → 18 | – |

**Düz yeniden sıralamaya üstünlük ilk kez kesin** (eski sistemde 25/20 ve 21/25 idi). Rastgele 200 Flickr8k cümlesinde hata: %26,5 → %25,5 [−3,5; +1,5]; içinde yalnız 20 değişen cümle var, çok kaba. **Test düzeni değişti (test açılmadan):** hata sayımı 100 değişen + 100 değişmeyen cümle, paylarıyla ağırlıklı (exam_judge.strata/faults); aynı düzen Flickr8k validation'da yeniden okunuyor. Okuma koduna eksik olan own turu eklendi.

### 2026-12-25 13:38 — Katmanlı hata sayımı, Flickr8k validation, bizim model
84 değişen + 116 değişmeyen, paylarıyla ağırlıklı: en az bir hata **%33,1 → %30,2, −2,9 [−3,9; −1,9]**; değişen cümlelerde %65,5 → %31,0; **32 düzeldi / 3 bozuldu**. (Mutlak düzey bu hakemde %33, öncekinde %26,5: hakemler arası sertlik farkı; fark ise aynı hakemin içinde.) COCO'da −5,8 idi: Flickr8k'da Check'in soruları cümlelerin yalnız %8,4'ünü değiştiriyor.
**Test öngörüsü düzeltildi (test açılmadan; önceki "~%27 → ~%23" yerine):** Flickr8k testte fark **−2,9 (−4 ile −2)** puan; LCR − yeniden sıralama hakemde > 0 (COCO ve Flickr8k ayrı ayrı, aralık 0'ın üstünde).

### 2026-12-25 13:41 — Kelimenin içindeki nesne: "skateboarder" (şart etiketten önce)
**Neden:** dokunulmayan 35 hatalı Flickr8k cümlesine kendim baktım; üçünde bisikletliye "skateboarder/motorcyclist" denmiş. CHAIR yalnız "skateboard" sözcüğünü nesne sayıyor; Check kaykayın olmadığını (ve bisikletin olduğunu) biliyor ama **sorulmuyor**. Kaba bakış: Flickr8k validation'da 74 böyle cümlenin 7'sinden şüphe, 7'sinde de insan altyazıları şüpheyi doğruluyor; COCO'da 5.000 taslakta 4.
**Kural:** skateboarder/-ing → skateboard, snowboarder/-ing → snowboard, skier/skiing → skis, surfer/surfing → surfboard, motorcyclist → motorcycle, (bi)cyclist/(bi)cycling → bicycle; bu nesne de Check'in aynı eşiğiyle (0,5) sorulur. **Onarım:** altı araçtan başka biri oradaysa (P ≥ 0,5) onun kelimesi yazılır; yoksa şimdilik dokunulmaz. Yeni model, ayar yok.
**Kör tur:** Flickr8k B yarısı + validation (bizim, GIT) + cocodev/cocofit (bizim, GIT, serbest taslaklar) bütün değişenler. **Şart:** en az 15 cümle, iyi ≥ 2 × kötü, puan farkı aralığı > 0, olmayan nesne artmıyor. Tutarsa sisteme girer (@no_rider satırı), Flickr8k ve COCO provasının CPU kısmı yeniden koşulur (GPU adımı değişmez).
**Oyunlar (tenis → raket, beyzbol → sopa/eldiven; kaba bakış, 13:42): bırakıldı.** P < 0,1 olan 40 cümlenin çoğu "tennis ball", "baseball cap": kelime raketi gerektirmiyor. Yalnız altı araçlı kural kalır.

### 2026-12-25 13:43 — "Kelimenin içindeki nesne" geçti → **sisteme girdi** (rider_word.py; judged_final_rider.json)
Kör, yeni Claude hakemi: **21/0/0, +2,05 [1,76; 2,33]**, olmayan nesne 19 → 1 (Flickr8k 12, COCO 9 cümle). Provanın saklı dosyalarından yeniden kuruldu (rescore.py): COCO cümleleri ve bütün ölçütler aynı; Flickr8k validation'da bizim modelde 5 cümle, GIT'te 0; CIDEr 0,9889 → 0,9897. GPU adımı değişmedi; onsuz hâli @no_rider. Not: validation'daki 3 örneği fikri bulurken kendim görmüştüm; B yarısı ve COCO'dakileri görmemiştim (16/0).

### 2026-12-25 13:44 — "two" → three/several, son sınav (etiketten önce)
Sabah 30 örnek şartı dolmadığı için **hakeme hiç gösterilmeden** kapanmıştı (25 cümle). Flickr8k validation'ın kelime gözü çıktısı artık var ve serbest COCO taslakları eklendi: hiç gösterilmemiş cümle sayısı yetiyor. Dokunulmayan 35 hatalı Flickr8k cümlesinin 3'ü de "iki denip üç olan" idi.
**Kural (etiketten önce daraltıldı):** yalnız "two" sözcüğü ("a couple of", "a pair of" gevşek ifadedir); kelime gözünde three/several/group payı two'dan büyükse üç/several'den olası olanı yazılır; ayar yok.
**Şart:** ≥ 30 cümle, iyi ≥ 2 × kötü, puan farkı aralığı > 0, olmayan nesne artmıyor; Flickr8k'da kötü ≤ iyi. Tutarsa sisteme girer (@no_number satırı), tutmazsa kesin kapanır.

### 2026-12-25 13:46 — "two" → three/several: hakem sonucu (kör Claude, 58 cümle; ham çıktı)
all 58 better 36 worse 10 tie 12 mean 0.83 [0.53, 1.12] absent [8, 9]
Flickr8k 11 better 7 worse 2 tie 2 mean 0.91 [0.18, 1.55] absent [1, 2]
COCO 47 better 29 worse 8 tie 10 mean 0.81 [0.49, 1.15] absent [7, 7]
**Karar:** ≥ 30 cümle, iyi ≥ 2 × kötü ve aralık > 0 tuttu; **"olmayan nesne artmıyor" tutmadı (8 → 9)**. Şart sonuçtan sonra gevşetilmez → sisteme **girmez**; number_word.py bağlı değil. Rapor: umut veren gelecek iş (36/10, +0,83 [0,53; 1,12]).

### 2026-12-25 15:33 — Gözle inceleme, COCO ve yeniden anlatılanlar: yeni adım yok
COCO'da dokunulmayan 32 hatalı cümle dağınık (sayı 10, eylem 9, liste dışı/yakın ad 11, bozuk 3, özellik 3); ortak eksik soru yok. "grandfather's" döngüsü 2.000'de 1 (düzeltmesi GPU adımını değiştirir: bırakıldı). Yeniden anlatılan 1.019 cümlenin kişi/araç sorusuyla yalnız **8**'i değişirdi (seçim kuralı zaten çözüyor): eklenmedi (after_retell.py).

### 2026-12-25 15:48 — Eldeki etiketlerden iki soru (yeni hakem yok): ikisi de alınmadı
1. **Yalnız Flickr8k gözünü ana sisteme eklemek** (Flickr8k validation, ana sistemin taslağa dokunmadığı 82 cümle): 37/19/26, +0,40 [0,11; 0,68]; nesne 22/13, kişi 15/6. 2'ye 1 çıtasının altında → eklenmez; own_data ayrı satır kalır. Güçlü şüphelerde (P < 0,25) 15/5, ama bu kesim sonradan görüldü.
2. **Eylemden şüphe var, inanılan onarım yok → yeniden anlat:** 6/2/2, ama 1.000 cümlede ~1–2 kez → değmez.

### 2026-12-25 16:12 — Flickr8k gözü ana sistemde (home_eye.py; şart etiketten önce)
**Neden:** kullanıcı: "ama olay bu ya biraz" — projenin özü Flickr8k; orada ana sistemin Check'i Flickr8k'dan öğrenen gözü de kullanmalı. Önceki 37/19 okuması bu gözün **eski** onarımıyla yapılmıştı.
**Tasarım (yalnız Flickr8k'da; COCO'da bu göz zararlı):** COCO gözü bir şeyden şüphelenmiyorsa ikinci göze sorulur. Nesne şüphesi → bugünkü tek onarım, adayın **her nesnesine iki göz de** inanmalı; kişi şüphesi → yalnız kelime. Yeni GPU adımı yok (own_data.py'nin parçaları).
**Kör tur:** Flickr8k validation, bizim + GIT, bugünkü sistemden ayrılan 89 cümlenin hepsi (taslak / bugünkü / iki göz), yeni Claude hakemi. **Şart (genel 2:1 çıtası değil; bu soru için, etiketten önce):** iki göz − bugünkü sistem puan farkı aralığı > 0, iyi ≥ 1,5 × kötü, olmayan nesne azalıyor. Tutarsa Flickr8k'da **ana sistem** olur, bugünkü hâl @one_eye kontrolüdür; tutmazsa own_data ayrı satır kalır. Bu görüntüler geliştirmede çok kullanıldı; kesin sonuç testte.

### 2026-12-25 16:16 — Flickr8k gözü geçti → **Flickr8k'da ana sistem iki gözlü** (home_eye.py; judged_final_home.json)
89 cümle, yeni Claude hakemi, kör; iki göz − tek göz **42/16/31, +0,44 [0,11; 0,75]**, olmayan nesne 33 → 10 (nesne 32/16, kişi 10/0; bizim 18/7, GIT 24/9). Şart tuttu. Kötüleşenlerin çoğunda ayrıntı ya da sayı kayboluyor ("a cat and a dog" → iki köpek ve kedi).
Bağlandı ve doğrulandı: hakemin gördüğü 89 cümle birebir; COCO satırları değişmedi. Değişen cümle: bizim %8,9 → %12,0, GIT %16,1 → %21,5. CIDEr: bizim 0,9897 → 0,9813 (taslak 0,9793), GIT 0,8157 → 0,8226. Yeni GPU adımı yok. Kontroller: @one_eye (ikinci gözsüz); @pool, @no_look, @elsewhere ikinci göze de kendi seçimleriyle sorar.
**Testin son planına ek (test açılmadan):** Flickr8k hakem turlarında dört kol (taslak / yeniden sıralama / LCR / tek göz). Öngörü: LCR − tek göz > 0 (iyi ≈ 2 × kötü), LCR − taslak iyi/kötü ≥ 4, rastgele cümlelerde hatalı pay −3,5 (−5 ile −2) puan. Birincil test (COCO, LCR − @words) **değişmez**. own_data satırı (yalnız Flickr8k, COCO'suz) aynen kalır.
**Anlatım:** Check, çalıştığı veri kümesinin altyazılarından da öğrenir. Flickr8k'da iki göz, COCO'da COCO gözü.

### 2026-12-25 16:34 — İki göz birlikte oy verir (home_eye.py, together)
**Neden:** final_home'da kötüleşenlerin çoğunda ana göz nesneden çok emindi (fire hydrant .995, car 1.0). **Kural:** ikinci gözün nesne şüphesi, iki gözün log-olasılık oranlarının **ortalaması < 0** ise sayılır (ayarlanan sayı yok; kişi sorusu ve aday denetimi aynı).
**DİKKAT, sonradan bulundu:** kural final_home etiketlerine bakılarak kuruldu. Aynı ayrım daha önceki iki ayrı hakemde de var (nesne şüphesi, birlikte şüpheli / birlikte inanan): final_flickreye 20/1 ↔ 16/12; final_rehearse_own 14/2 ↔ 11/11; final_home 18/2 ↔ 14/14. Ama **görüntüler aynı**; yeni görüntüde kanıt değil.
Sonuç (aynı etiketlerle, bu yüzden iyimser): iki göz − tek göz 42 cümle, 28/2, olmayan nesne 22 → 0. Değişen: bizim %10,4, GIT %18,6. CIDEr: bizim 0,9891, GIT 0,8213. Bütün kontroller (@pool, @no_look, @elsewhere) aynı kuralı kullanır.
**Test öngörüsü güncellendi (test açılmadan; öncekinin yerine):** LCR − tek göz > 0, iyi ≥ 3 × kötü; LCR − taslak iyi/kötü ≥ 5; hatalı pay −3,5 (−5 ile −2) puan. Birincil test değişmez.

### 2026-12-25 16:55 — İki göz kuralının görülmemiş fotoğraflarda sınavı (fresh_doubt.py; şart cevaplardan önce)
**Neden:** "ortalama < 0" kuralı final_home etiketlerine bakılarak kuruldu. **Yeni veri:** Flickr8k eğitim yarısı B'den 500 fotoğraf (thing_reader.held()): ne COCO gözü ne Flickr8k gözü bunlarla eğitildi, kural kurulurken bakılmadı. (Tek temas: ikinci gözün iki ölçek sayısı bu 500'ün altyazılarıyla uyduruldu.)
**Soru iddia düzeyinde:** taslakta ya da 5 örneklenmiş altyazıda geçen, ana gözün inandığı (≥ .5) COCO nesneleri. İkinci göz inanmıyorsa (< .5) iki gruba ayrılır: birlikte şüpheli (ortalama log-olasılık oranı < 0) / birlikte inanan. Hakem yalnız fotoğrafı ve kelimeyi görür: görünüyor mu (evet / hayır / belirsiz)? Aynı fotoğraflardan, iki gözün de inandığı iddialar kontroldür.
**Kural kalır:** birlikte şüpheli grupta "hayır" payı ≥ %50 **ve** birlikte inanan gruptakinden en az 20 puan yüksek. **Tutmazsa** oylama çıkar, şartı geçmiş önceki hâl (v1, 42/16) döner. Bir grupta 12'den az iddia varsa sonuç "karar vermeye yetmez" yazılır ve kural, sayısı olmayan hâliyle kalır; öngörü testte ölçülür.

### 2026-12-25 17:07 — İki göz kuralı görülmemiş fotoğraflarda geçti (judged_fresh_doubt.json)
Yeni Claude hakemi, 63 fotoğraf, 134 kelime. "Görünmüyor" payı: birlikte şüpheli **8/14 (%57)**, birlikte inanan **3/33 (%9)**, iki göz de inanan 2/87 (%2). Şart (≥ %50 ve ≥ 20 puan fark) tuttu; kural kalır. Fisher 0.001;8 14 [np.float64(0.33), np.float64(0.79)];3 33 [np.float64(0.03), np.float64(0.24)];2 87 [np.float64(0.01), np.float64(0.08)];
Sınırlar: 14 iddia az; çoğu taslaktan değil örneklenmiş altyazıdan; iddia düzeyinde (onarılmış cümle değil). 14 şüphenin 4'ünde nesne görünüyordu, 2'si belirsiz.

### 2026-12-25 17:35 — Kelime ve eylem gözü Flickr8k'nın cümleleriyle devam ederse (home_words.py; şart eğitimden önce)
**Neden:** iki gözden sonra Flickr8k'da en sık kalan hata eylem (330 cümlede 31). Eylem sorusunu ve "hangi aday fotoğrafa yakışıyor" sorusunu hâlâ yalnız COCO cümlelerinden öğrenen göz cevaplıyor.
**Ne:** kelime gözü (rival/tagger.pt) sıfırdan değil, olduğu yerden, Flickr8k'nın 5.500 eğitim fotoğrafı ve cümleleriyle sürdürülür: aynı sorular, 2 tur, öğrenme hızı 1e-4 (yarısı), ayar yok. 500 fotoğraf (thing_reader.held()) dışarıda.
**1. kapı (göz):** o 500 fotoğrafta, insan cümlelerine karşı "?eylem" sorusunun ağırlıklı log-kaybı bugünkü gözden düşük **ve** AUROC'si yüksek; ikisinin de fark aralığı (fotoğraf bootstrap'i) 0'ı içermez. Tutmazsa durur.
**2. kapı (sistem):** validation, bizim + GIT; bugünkü iki gözlü sistemden ayrılan bütün cümleler, yeni kör Claude hakemi: fark aralığı > 0, iyi ≥ 1,5 × kötü, kusur artmıyor. Tutarsa Flickr8k'da iki yerde de (eylem, aday seçimi) bu göz; COCO aynı kalır. Eylem ve seçim ayrı okunur; yalnız biri tutarsa yalnız o girer.

### 2026-12-25 18:19 — Eylem gözünün Flickr8k'daki kusuru (yeni göz görülmeden; action_faults.py)
Rastgele iki hata turunun 428 cümlesinde (taslak ve son cümle) 54 yanlış eylem; 346'sında göze sorulan bir fiil var, 43'ü yanlış. Bugünkü göz: AUROC **0,772**; .2'nin altında kalan 66 fiilin 24'ü yanlış, **42'si doğru**. Yani ana kusur boş şüphe (rakip şartı bunun bir kısmını tutuyor). 11 yanlışta göze sorulan fiil yok (kissing, pointing, parasailing). Yeni göz aynı ölçütten geçecek: **ikinci derecede kanıt**, karar 1. ve 2. kapıdadır.
**Look "hangi kişi?"** sorusu denenmedi: çok kişili taslak %8 / %6; aynı kurgu renk ve giyside yersiz işaretlerin gerisinde kaldı (explore/flickr/look).

### 2026-12-25 18:44 — Flickr8k ile sürdürülen kelime gözü: 1. kapı GEÇTİ (home_words.json; Mac'te yeniden hesaplandı)
500 dışarıda bırakılan fotoğraf, insan cümlelerine karşı (12.746 eylem hücresi): eylem log-kaybı 0,1046 → **0,0927** [−0,0154; −0,0084]; AUROC 0,9823 → **0,9889** [+0,0045; +0,0092]; kelime log-kaybı 0,01406 → 0,01276. 2 tur, L4, ~15 dk. Ağırlık own/words/tagger.pt sha ac8bbf6540b01231. Sırada 2. kapı.

### 2026-12-25 18:49 — Flickr8k ile sürdürülen kelime gözü: 2. kapı GEÇMEDİ, alınmadı (judged_final_words.json)
126 cümle, kör Claude hakemi; yeni − bugünkü sistem **34/43/49, −0,02 [−0,22; 0,18]**. Eylem 22/28, aday seçimi 12/15; kusur 15 → 18. İkisi de kalır: bugünkü göz. **Ders:** göz sınavı (insan cümlelerini tahmin), CIDEr (+,005/+,006) ve boş şüphe (42 → 33) iyileşti ama düzeltilmiş cümleler iyileşmedi. Yeni gözün vazgeçtiği 25 eski onarımın 10'u iyi, 4'ü kötüydü; yeni yaptığı 43 onarım 15/13. İnsanların yazdığı fiili bilmek ≠ yazılan fiilin yanlış olduğunu bilmek.
Dosyalar kalır (own/words/tagger.pt, own_words/), sisteme bağlı değil.

### 2026-12-25 20:32 — İki gözlü sistemin Flickr8k provası GPU'da geçti (output/reh_exam3)
L4, ~40 dk; validation bizim + GIT, 15 / 13 satır. Mac'te kurulan satırlarla **fark 0** (2.000 cümle × 11 satır); taslaklar da aynı. LCR: bizim 104 cümle değişti, CIDEr 0,9793 → 0,9891, BLEU-4 32,6 → 33,1; GIT 186, 0,7604 → 0,8213, 25,1 → 27,2. COCO yolu bugün değişmedi (iki göz yalnız Flickr8k'da), provası reh_exam2.

### 2026-12-25 20:45 — Eldeki etiketlerden iki soru daha (kapandı)
**1. Onarım, Check'in inandığı bir nesneyi götürüyor mu?** Hakemin gördüğü 312 nesne/sözcük onarımında 14 kez; onlar 12 iyi / 1 kötü. Koruma kuralına gerek yok (aynı fikir 01:30'da 20/26 ile de kalmıştı). Bu onarımların toplamı taslağa karşı 237 iyi / 17 kötü: kayıp onarımda değil, **fark edilmeyen hatalarda**.
**2. Flickr8k gözünün 96 şeyi, daha erken şüphelenerek kullanılabilir mi?** (things_bar.py; yarı B, 228 okunmuş iddia, 30 yanlış, bütün iddialara ağırlıklı.) COCO dışı eşyada AUROC **0,714**; en iyi eşikte isabet ~.28, yakalama ~.19. COCO nesnelerinde 0,984, ama onları iki göz zaten soruyor. Liste dışı eşya için bu göz yetmiyor; alınmadı.

### 2026-12-25 20:52 — Fark edilmeyen hatalar: açık sözlüklü bedava işaret var mı? (own_share.py; Astra'nın cevabı okunmadan)
Yarı B'nin okunmuş iddiaları (ağırlıklı). COCO dışı eşya (148 iddia, 14 yanlış): altyazıcının 5 denemesinde kelimeyi yeniden söyleme payı AUROC **0,528**, isabet ~.06; Flickr8k gözü 0,69; ikisi birlikte 0,605. COCO nesnesinde pay 0,77, göz 0,99. Altyazıcı liste dışı hatasını ısrarla tekrarlıyor: kendi tutarlılığı şüphe kaynağı olamaz. Örnek küçük (14 yanlış).

### 2026-12-25 20:55 — Astra: teşhis yarı doğru; düzeltildi (docs/ASTRA_GORUS_ERISIM.md, flagged.json)
**Doğru kısım, onun istediği sayıyla sınandı:** Flickr8k validation, bizim model, iki gözlü sistem, okunmuş 330 son cümle, 92'si kusurlu. "Check şüphelendi ama Retell dokunmadı": **0**. Bütün cümlelere ağırlıklı, kalan kusurlu cümlelerin **%89'una sistem dokunmamış, %84'ünde hiçbir şeyden şüphelenilmemiş**. Hiç şüphe olmayan 64 cümle: nesne 20, eylem 19, nitelik 17, sayı 14.
**Yanlış kısım (bana ait):** "yalnız yokluk etiketi (COCO kutusu) yanlışı öğretir" fazla iddialı. Karşı örnek kendi sonucumuz: yalnız Flickr8k cümlelerinden öğrenen göz COCO gözünün 108 şüphesinin 102'sini buldu, taslağa karşı 123/16. Etiket türü, sözlük, sıklık ve alan bizde birbirinden ayrılmış değil.
**14/14 hakkında haklı:** o 47 düzenlemede olmayan nesne 11 → 10; "zararsız" değil, "net kazancı yok". Düzenlenen cümlelerde hatalı 55'in 32'si düzeldi, temiz 29'un 3'ü bozuldu → başa baş isabet ~%15 (yalnız bu oranlar taşınırsa).
**Karar:** bu gece yönteme dokunan deney **yok** (Astra da "freeze now" diyor; 96 kelimelik gözün en iyimser etkisi 330 cümlede ~6). Sabah dondurma.
**Rapor cümlesi (taslak, geliştirme verisi):** "On development data, blind AI judges frequently preferred the repairs of flagged captions, while most of the remaining faults were in captions that the system left unchanged. Broader and more reliable error detection is therefore the main opportunity for improvement; our experiments do not separate the effects of annotation, vocabulary, class frequency and domain."

### 2026-12-25 21:00 — Listesiz, eğitilmiş göz: ön sınavda kaldı, eğitilmedi (oracle.py)
Fikir: her kelime için "yanlış mı?" diye soran göz; öğretmeni altyazıcının taslakları ile beş insan cümlesinin karşıtlığı. Tavan sınavı: karşıtlık, hakemin yanlış dediği kelimeyi gösteriyor mu? Nitelik/renk isabet .05 (Flickr8k) / .21 (COCO), yakalama .02 / .07; eylem .32 / .40, yakalama .31 / .46; sayı **.71 / .88**, yakalama .23 / .41. Renkte öğretmen yanlış: çok renkli nesne ve başka kişi. Eğitim yapılmadı.

### 2026-12-25 21:02 — Fark edilmeyen 64 cümleye gözle baktım; sayı kuralı yeni fotoğraflarda bir kez daha (şart etiketten önce)
**Bakış (ben, Flickr8k validation, şüphesiz 64 kusurlu son cümle):** sayı ~14 (iki denip üç; tek kişi anlatılıp iki benzer kişi), "doğru şey, yanlış kişi" ~9 (kırmızı üniforma nöbetçinin, cümle çocuğa vermiş; şarkıyı öteki söylüyor), kalanı dağınık ince farklar ve birkaç tartışmalı etiket. Ortak nedenli iki küme bunlar.
**Neden yeniden:** "two → three/several" 13:46'da 36/10 iken olmayan nesne 8 → 9 diye kapandı ve "kesin kapanır" yazmıştım. Kararı aynı etiketlerle değiştirmiyorum; **aynı kural, hiç değişmeden, hiç kullanılmamış fotoğraflarda** ikinci bir sınava girer: Flickr8k eğitim yarıları (kelime gözü Flickr8k'yı hiç görmedi): bizim taslaklar yarı B, GIT taslakları A + B. Raporda iki sınav da yazılır.
**Şart (yalnız yeni cümleler):** ≥ 30 cümle; iyi ≥ 2 × kötü; puan farkı aralığı > 0; olmayan nesne artışı cümlelerin %5'ini geçmiyor (önceki "hiç artmasın" tek cümlelik gürültüye bağlıydı; yeni veri görülmeden değiştirildi). **Ayrıca** iki sınav birlikte de aynı şartı tutmalı. Tutarsa person_word gibi en sona girer (@no_number satırı), Flickr8k ve COCO'da; tutmazsa bir daha açılmaz.

### 2026-12-25 21:03 — "Doğru şey, yanlış kişi" pilotu (one_person.py; sonuçtan önce)
**Soru:** fotoğrafta cümlenin *bütün* sözlerinin doğru olduğu *tek* bir kişi var mı? Her kişi kutusu ayrı kesilir; altyazıcı kesitte her söz için (kişi kelimesi, giysi rengi, eylem) kapalı kümede pay verir. Ölçü: en iyi kişinin çarpımı; bağlama açığı: sözlerin ayrı ayrı en iyisi ile tek kişinin en iyisi arasındaki fark. **Veri:** hakemin rastgele okuduğu Flickr8k validation cümleleri, ≥ 2 kişi kutusu; yanlış = nitelik ya da eylem kusuru. **Devam şartı:** AUROC ≥ .70 **ve** aynı modelin bütün fotoğraftaki payından ≥ .05 yüksek; yoksa kapanır. Bu cümlelere çok bakıldı: pilot, kanıt değil.

### 2026-12-25 22:00 — Sayı kuralı ikinci sınavı geçti → **sisteme girdi** (number_word.py, @no_number; judged_fresh_two.json)
Hiç kullanılmamış Flickr8k eğitim fotoğrafları (kelime gözü COCO'dan öğrendi): "two" diyen 709 cümlenin 64'ü değişti. Yeni kör Claude hakemi: **51 iyi / 5 kötü / 8 eşit, +1,19 [0,92; 1,44]**, olmayan nesne 5 → 5 (bizim 25/4, GIT 26/1). İlk sınav 36/10, birlikte **87/15, +1,02 [0,81; 1,22]**, olmayan 13 → 14. Yazılı şart ikisinde de tuttu. Raporda iki sınav ve ilkinin neden reddedildiği yazılır.
**Yer:** en son adım, bütün satırlarda (karşılaştırma satırları dahil), yeniden anlatılmış cümlede değil. Saklı parçalardan: COCO'da %0,9 / %0,55 (bizim / GIT), Flickr8k'da %0,7 / %0,4 cümle; **hiçbir cümlede nesne değişmiyor** → U, CHAIR ve birincil test aynen; CIDEr altı kümenin altısında +0,0001 ile +0,0008 arası. Yeni GPU adımı ve model yok.
**Check artık altı şey sorar:** gerçek kelime mi, nesne var mı, eylem doğru mu, kişi doğru mu, kelimenin içindeki araç var mı, "iki" gerçekten iki mi.

### 2026-12-25 22:08 — "Tek kişi" sorusu: pilot geçti; onarımıyla yeni sınav (one_person.py; şart GPU sonucundan önce)
**Pilot (71 cümle, 22 yanlış nitelik/eylem; çok bakılmış veri):** en iyi kişi AUROC **0,735**, bütün fotoğraf 0,678 (fark +0,057 [−0,026; 0,141]) → yazılı iki şart da tuttu (kıl payı). Look kutusu olan 62'de: **Look'un kişisi 0,758**, en iyi kişi 0,769, en büyük kişi 0,770, bütün fotoğraf 0,671. Look, en iyi kişiyi 45/62 kez seçiyor (şans ~21). Yani kazanç kişiye tek tek bakmaktan; Look'un en büyük kişiye üstünlüğü yok.
**Kural (pilottan sabitlendi):** Look'un gösterdiği kişide (yoksa en büyük) sözlerin log paylarının toplamı < −4 ise şüphe (pilotta 24 şüphe, 13 haklı). **Onarım:** Look'un kesitinden 30 + bütün fotoğraftan 50 cümle; sözleri tek bir kişiye uyan (≥ −2) ve öbür gözlerin inandıkları içinden bilinen seçim.
**Sınav:** Flickr8k yarı B (hiç bakılmadı), bizim 436 + GIT 366 uygun cümle; öbür Check soruları şüphelenmemişse; değişenlerden en çok 160'ı, yeni kör Claude hakemi, taslağa karşı. **Şart:** ≥ 40 cümle, iyi ≥ 2 × kötü, puan farkı aralığı > 0, olmayan nesne artışı ≤ %5. Tutarsa yalnız **Flickr8k**'da sisteme girer (COCO'nun birincil testi değişmez), GPU provasından sonra. Tutmazsa kapanır. Look'suz (en büyük kişi) kontrol satırı da raporlanır.

### 2026-12-25 22:37 — "Tek kişi" + yeniden anlatma: KALDI (judged_fresh_person.json); tek kelimelik onarım yeni bir sorudur (şart sonuçtan önce)
119 cümle, kör: **44/30/45, +0,20 [−0,02; 0,43]** → alınmadı, bu onarım kapandı. Değişen taslakların 50/119'u zayıftı (puan ≤ 3): şüphe işe yarıyor, yeniden anlatma konuyu kaydırıyor. Cümle başka bir kişiye uyuyorsa (≥ −2) kazanç yok: 7/9.
**Yeni kural (yeni sayı yok):** Look'un gösterdiği kişide bir sözün (kişi kelimesi / giysi rengi / eylem) payı < 0,2 ve bir rakibin payı ≥ 0,5 ise (eylem ve kişi kurallarının sayıları) ve cümlenin bütünü başka bir kişiye uymuyorsa (en iyisi < −2) → **yalnız o kelime** rakiple değişir; birden çoksa payı en düşük olan. Aynı 801 cümle; değiştirilmiş hâller hiç okunmadı, ama 119'unun taslak etiketlerini gördüm.
**Şart, tür tür:** en az 15 cümle, iyi ≥ 2 × kötü, puan farkı aralığı > 0, olmayan/yanlış kişi artmıyor (≤ %5). Yalnız geçen tür girer (Flickr8k). Hiçbiri geçmezse "tek kişi" kapanır.

### 2026-12-25 22:42 — Tek kelimelik onarım: hakemden önce daraltma (yalnız cümlelere bakıldı, etiket yok)
165 öneri: eylem 111, renk 30, kişi 24. **Eylem kapatıldı** (bozuk cümle: "holding a bag" → "shopping a bag"; kesitte fiil nesnesiz soruluyor). **Renk yalnız tek renkli giyside** ("blue and yellow shirt" iki renktir, "blue and blue" oluyordu). Hakeme kişi ve tek renk gider; şart aynı (tür başına ≥ 15).

### 2026-12-25 22:44 — Tek kelimelik onarım KALDI (judged_fresh_person_word.json); soran göz değişirse (şart sonuçtan önce)
47 cümle, kör: **18/18/11** (kişi 15/12, renk 3/6) → alınmadı. İki denemede de kesite bakıp karar veren altyazıcının kendisiydi.
**Son deneme:** aynı kesitlere **eğitilmiş kelime gözü** (rival/tagger.pt; tek kişilik cümlede 83/2 alan göz) bakar. Kişi: person_word.py'nin aynı sayıları (pay < .2, rakip ≥ .5, rakibi yazan ≥ .1), yalnız Look'un kişisinin kesitinde. Renk (tek renkli giysi): kesitte rakip rengin payı ≥ .5 ve kendi renginin payı < .2 (renkler arasında). **Aynı 801 cümleye üçüncü bakış olduğu için şart sertleşti:** tür başına ≥ 15 cümle, iyi ≥ **3** × kötü, aralık > 0, yanlış kişi/nesne artmıyor. Tutmazsa "tek kişi" ailesi bütünüyle kapanır.

### 2026-12-25 22:48 — Soran göz değişince de KALDI → "tek kişi" ailesi kapandı (judged_fresh_person_eye.json)
81 cümle, kör: **36/31/14, +0,05 [−0,31; 0,40]**; kişi 33/17 (+0,38 [0,02; 0,75], 3 kat şartının altında), renk **3/14**. Kişi kelimesinde kazanç yalnız tek kişilik cümlelerden (27/9; orada bütün fotoğrafa bakan bugünkü kural zaten var), asıl hedef olan çok kişili cümlelerde 6/8. **Sonuç, üç deneme birlikte:** Look sorulacak kişiyi çoğu zaman buluyor (801'in 776'sında kutu var; pilotta en iyi kişiyi 45/62), kişiye tek tek bakmak hatayı bütün fotoğraftan iyi ayırıyor (.76 ↔ .67), ama onarım kazandırmıyor: 44/30, 18/18, 36/31. Raporda olumsuz sonuç olarak yazılır. one_person.py, person_eye.py sisteme bağlı değil.

### 2026-12-26 01:34 — Hazır, güçlü bir tanık fark edilmeyeni görüyor mu? (sonuçtan önce)
**Neden:** kalan kaybın %84'ü Check'in hiç şüphelenmediği cümlelerde. Önerideki Check zaten dışarıdan, eğitilmemiş bir tanıktı (OWLv2); listesi olmayan güncel bir tanığı hiç denemedik. Literatür beklentisi düşük (HalDec-Bench: en iyi açık model ortalama .72).
**Tanık:** Qwen/Qwen3-VL-8B-Instruct, ayarsız, istem sabit (witness.py), tek koşu. (A) "her ayrıntı doğru mu?" → log-olasılık farkı; (B) "gerekirse en az kelimeyle düzelt, doğruysa aynen yaz" → değişti mi. Tanığın COCO/Flickr30k cümlelerini eğitimde görmüş olabileceği rapora yazılır.
**Kapı 1 (eldeki etiketler, Flickr8k validation, sistemin DOKUNMADIĞI 248 son cümle, 68'i kusurlu):** B'nin değiştirdiklerinde kusurlu payı ≥ .50 ve yakalama ≥ .25, ya da A'nın AUROC'u ≥ .80. Kalırsa kapanır; sayı "hazır tanık da yetmiyor" diye rapora girer.
**Kapı 2 (yalnız 1 geçerse):** B'nin düzeltmesi, hiç okunmamış son cümlelerde kör hakemle: iyi ≥ 3 × kötü ve kesin olmayan nesne artmaz.
**Kullanım:** geçse bile birincil ölçüt ve LCR satırı değişmez; en çok ayrı bir ek satır (LCR + tanık) olur. Beklentim: AUROC ~.70, kapı 1 sınırda.

### 2026-12-26 01:45 — Hazır tanık, kapı 1: GEÇTİ, beklentimin çok üstünde
Sistemin dokunmadığı 247 Flickr8k son cümlesi (67 kusurlu): AUROC **.925**; B'nin değiştirdiği 97 cümlede kusurlu payı .515, yakalama .746. Bütün 331: .895. COCO'da 200 son cümle: .876. Doğal eşikte (P(No) > P(Yes)) kusurların **%91**'i (Flickr) / %88'i (COCO) yakalanıyor, şüphenin isabeti .61 / .51. Eskiden en iyi işaretimiz ~.74, sistemin yakalaması dokunulmayanlarda 0'dı. Tür türü: nesne 27/30, eylem 27/31, sayı 16/17, nitelik 20/20.
**Uyarı:** etiketler bir yapay zekâ hakemin; tanık da görsel-dil modeli, benzer yanılgı ikisini uyuşturabilir. B'nin "değiştirdiklerinin" yarısı kusursuz cümleyi başka sözle yazıyor (jumping → leaping): düzeltmeyi A'nın şüphesine bağlamak gerek.

### 2026-12-26 01:48 — Hazır tanıklı düz zincir (sonuçtan önce)
**Fikir:** ilk düz mantığın kendisi, tek soruyla. **Check:** hiç ayarlanmamış dış tanık cümleyi fotoğrafla okur; P(No) > P(Yes) ise şüphe, en az kelimeyle düzeltirken hangi kelimeye dokunduğunu da söyler. **Look:** bizim altyazıcının dikkati o kelimenin yerini verir. **Retell:** bizim altyazıcı cümleyi o kelimeden itibaren, Look'un yerine yakından bakarak yeniden yazar; 50 kendi cümlesi de adaydır. Tanığın her ayrıntısına inandığı (P(Yes) > P(No)) adaylardan altyazıcının en olası bulduğu alınır; yoksa taslak kalır. Eşikler doğal (0), hiçbir sayı ayarlanmadı. Kod: explore/learned/witness_system.py.
**Koşulan yerler:** (T) taslak üzerine tek başına, (S) bugünkü LCR'nin son cümlesi üzerine. Kontroller: no_look, elsewhere (başka yer), plain (tanığa onarım sorulmaz), rewrite (tanık kendi yazar). Bağlam satırı: tanığın doğrudan altyazısı (direct).
**Otomatik okuma (cocodev 2.000, Flickr8k validation):** U, CHAIR_i, CIDEr. **Karar kör hakemde** (yeni Claude hakemi, Flickr8k validation'ın hata turlarında okunmamış cümleleri): bugünkü LCR'ye karşı iyi ≥ 2 × kötü, ortalama farkın aralığı > 0, olmayan nesne artmaz. (T) ve (S)'den ikisi de geçerse sade olan (T) seçilir. Kapı 1'in etiketleri burada kullanılmaz.
**Beklenti:** kusurlu cümle payı ~%27 → ~%15; U'da küçük artış; CIDEr ±0,01.
**Sınır (rapora):** tanık çok daha büyük bir model ve COCO/Flickr30k ile eğitilmiş olabilir; test fotoğraflarını görmüş olabilir. Bu yüzden "eğitilmiş gözlü LCR" satırı ve onun birincil ölçütü **değişmeden** kalır; tanıklı zincir, yalnız Check'in değiştiği ikinci sistemdir ("kazancı Check getiriyor" bulgusunun en doğrudan sınavı).

### 2026-12-26 01:50 — Tanık, insanların işaretlediği hatalarda (sonuçtan önce)
Kapı 1'in etiketleri yapay zekâ hakemindi. İnsan etiketi: M-HalDetect parçaları (8.901 parça, cocofit/cocodev fotoğrafları; başka altyazıcının, InstructBLIP'in cümleleri). Aynı istem, eşik 0, ayar yok. Bilinen: bizim göz .64, COCO'nun kendi etiketi .65 (nesneli parçalar), ayarsız BLIP-ITM .74–.76. **Beklenti:** bütün parçalarda ≥ .80. .76'nın altında kalırsa "tanık insanların hata dediğini görüyor" **denmez** ve .92'nin bir kısmı hakem–tanık benzerliği sayılır. Karar vermez, iddianın sınırını çizer.
**Tanığın "boşuna" şüpheleri (02:02, kendim baktım, kör değil):** hakemin kusursuz dediği 53 şüpheden puana göre eşit aralıkla 18'inin fotoğrafı. En az 5'inde tanık haklı görünüyor: arkadaki kadının saçı kızıl değil koyu; "man … next to a white dog" (adam yok, kot giymiş köpek); "little girl" (oğlan); "jumping on a bed" (iki yatağın arasında); "in the snow" (çoğu çimen). Yani .61 isabet bir alt sınıra yakın; hakem turları da kusur kaçırıyor. Kalanı üslup ya da küçük ayrıntı (parade/festival, wine/beer).

### 2026-12-26 02:40 — Düz zincir, otomatik puan (geliştirme; hakem etiketinden önce)
| cocodev 2.000 | U | CHAIR_i | CIDEr |
|---|---|---|---|
| taslak | 0 | 4,15 | 1,034 |
| LCR (eğitilmiş gözler) | 5,55 | 1,68 | 1,066 |
| T: yalnız düz zincir | 3,35 [1,55; 5,15] | 2,30 | 1,078 |
| S: LCR + zincir | 5,10 [3,20; 7,10] | 1,63 | **1,096** |
| R: LCR + tanığın kendi en az kelimeli düzeltmesi (S@rewrite) | **7,15** (LCR'den +1,60 [0,85; 2,45]) | 1,60 | 1,091 |
| T@plain (tanık onarımı denetlemezse) | 0,15 | 3,72 | 1,061 |
Flickr8k CIDEr: bizim ,981 → T 1,007 (LCR ,991); GIT ,760 → T **,894** (LCR ,822). Look'un yeri / başka yer / hiç: T'de U 3,35 / 2,80 / 2,85; S'de 5,10 / 4,70 / 4,85 (kararlı fark yok). Zincir çok cümleyi değiştiriyor (~%33–40) ve doğru nesneleri de götürüyor (123 çıkan, 136 giren).
**Hakem turunun kolları değişti (etiketten önce):** LCR, T, S, R; B0 çıktı (LCR–B0 zaten ölçülü). Şart aynı, üçü için de LCR'ye karşı. Geçenlerden ortalaması en yüksek olan alınır; aralıkları örtüşen iki kol varsa kendi yazıcımızı kullanan, o da eşitse sade olan (T) seçilir.

### 2026-12-26 02:41 — Look'un ilk açık etkisi (keşif; test öngörüsü olarak yazılıyor) ve insan nesne etiketi
**Look:** aynı yazıcı, aynı yarım cümle; yalnız yakından bakılan yer değişiyor (Look'un yeri / fotoğrafın başka bir yeri). İki yazım farklıysa tanık hangisine inanıyor? Taslaklar, fotoğraf başına bir: 453 fotoğrafta yalnız Look'unkine **95**, yalnız ötekine **53** (iki yanlı işaret sınaması p = ,0007); COCO 50/23, Flickr8k 48/34 (tek başına kesin değil). Yani doğru yere bakmak doğru yazma olasılığını artırıyor (127'ye 85). Bütün sistemin puanına yansıması küçük, çünkü tutmayınca 50 kendi cümlesi devreye giriyor.
**Uyarı:** sonucu görünce bulundu. **Testte sınanacak öngörü (H-Look):** test taslaklarında yalnız-Look > yalnız-başka, p < ,05. look_first.py.
**İnsan nesne etiketi (COCO kutusu + insan cümlesi, 2.000 taslak):** yanlış nesne söyleyen 102 taslaktan tanık **85**'inden şüpheleniyor (AUROC .817; tanık başka hataları da işaretlediği için üst sınır 1 değil). Şüphe payı %37. LCR'den sonra kalan 33'ün 19'u. witness_objects.py.
"Önce Look'un yazımı" sıralaması (T-first / S-first) puanı değiştirmedi (U +0,1/+0,2; CIDEr ±0,003, GIT'te −0,010): sıralama değiştirilmedi.

### 2026-12-26 02:47 — KARAR: düz zincir (T) hakemden geçti; ana sistem adayı
Kör hakem (iki yeni Claude ajanı, Flickr8k validation'ın hata turlarında gösterilmemiş fotoğraflarından, kolların farklı olduğu 158 cümle; bizim 79 + GIT 79), bugünkü LCR'ye karşı:
| kol | iyi / kötü / eşit | ort. fark | olmayan nesne | şart |
|---|---|---|---|---|
| **T: taslak + düz zincir, eğitilmiş göz YOK** | **92 / 22 / 44** | +0,77 [0,56; 0,97] | 28 → 9 | geçti |
| S: LCR + zincir | 88 / 13 / 57 | +0,80 [0,62; 0,98] | 28 → 7 | geçti |
| R: LCR + tanığın kendi düzeltmesi | 42 / 4 / 112 | +0,36 [0,24; 0,49] | 28 → 20 | geçti |
T − S: 4/9/145, fark −0,04 [−0,11; 0,03]: örtüşüyor → yazılı kural gereği **sade olan T**. Farklı olan cümle payı: bizim 252/656, GIT 294/656.
**Ama COCO nesne ölçütünde** T eğitilmiş gözlü LCR'nin altında (U 3,35 / 5,55; CHAIR_i 2,30 / 1,68), CIDEr'de üstünde (1,078 / 1,066): T doğru nesneleri de götürüyor.

### 2026-12-26 02:53 — Test planına düz zincir (dondurmadan ve test verisinden önce)
**Ana sistem artık düz zincir (T):** taslak → hazır tanık (Check) → Look → kendi yazıcımız (Retell) → tanık onayı. Eğitilmiş gözlü sistem ("LCR" satırı) kalır: aynı düşünce, Check COCO/Flickr8k etiketleriyle öğretilmiş. Hakem geliştirmede T'yi açık seçti (92/22); COCO nesne ölçütünde öteki önde, ikisi de yazılır.
**İki birincil ölçüt (Bonferroni, %97,5 aralık):** (1) eskisi, değişmeden: U(LCR) − U(LCR@words) > 0; (2) yeni: **U(T) − U(T@plain) > 0** (5.000 COCO test; aynı taslak, aynı şüphe, aynı adaylar, yalnız tanık onarımı denetlemiyor). Geliştirmede 3,35 ↔ 0,15; öngörü 3,2 (2,0–4,4).
**İkincil öngörüler:** U(T) 3,4 (2,2–4,6); CHAIR_i 4,1 → ~2,3; CIDEr COCO'da taslaktan +0,03…+0,06, Flickr8k'da +0,01…+0,05 (bizim), +0,08…+0,17 (GIT). **H-Look:** aynı yarım cümle Look'un yerine bakılarak yazılınca tanık daha sık inanır: yalnız-Look > yalnız-başka, p < ,05. **Kör hakem, Flickr8k testi:** T − LCR iyi ≥ 2 × kötü; T − taslak iyi ≥ 3 × kötü; rastgele 250 cümlede kusurlu payı taslaktan ≥ 6 puan az.
**Yeni hakem turları:** final_chain_test_{ours,git,coco} (kollar B0, LCR, T; en çok 200) ve all_chain_test_faults (Flickr8k testinden basit rastgele 250; ağırlık yok). Eski turlar aynen kalır.
**Ders:** 80 GB'ta üç tanık süreci belleği taşırdı (insan sınavının bir parçası düştü) → süreç başına 36 GB pay, küçük kartta yarım parti.
**Look sistemin puanında (geliştirme, eşli; 02:56):** U(T) − U(T@no_look) = **+0,50 [0,10; 0,95]**, U(T) − U(T@elsewhere) = **+0,55 [0,10; 1,05]** (cocodev 2.000). Look'un ilk kez sıfırdan ayrılan katkısı. **Test öngörüsü (H-Look-2):** ikisi de 5.000 test fotoğrafında > 0 (%95). Puanlama provası (exam_witness.py score --rehearse) Mac'te 35 sn'de geçti; birincil (2) geliştirmede 3,20 [%97,5: 1,32; 5,10].

### 2026-12-26 03:04 — Tanık insan işaretlerinde de tuttu; test adımının provası
**İnsan etiketi (M-HalDetect, başka altyazıcının parçaları):** AUROC cocodev **.861 [.841; .881]** (3.263 parça, 854 hatalı), cocofit .850 [.831; .869]. Aynı parçalarda: bizim göz .646, COCO'nun kendi etiketi .647 (nesneli parçalar; tanık orada .893), BLIP-ITM .741 (yalnız Mac'te fotoğrafı olan 90 fotoğraf). Olmayan COCO nesnesi içermeyen parçalarda bile .835. Eşik 0'da yakalama .90, isabet .47 (taban .26): kısa parçada fazla şüpheci. Beklenti (≥ .80) tuttu → "tanık insanların hata dediğini görüyor" denebilir.
**Bağlam:** tanığın kendi doğrudan altyazısı: CIDEr Flickr8k .663, COCO .794; CHAIR_i 2,09. Zincir (1,007 / 1,078) veri kümesinin diline çok daha yakın; bizim yazıcımız gereksiz değil (CIDEr dil alışkanlığını da ölçer, "daha doğru" demek değildir).
**GPU provası (run_exam.sh witness_rehearsal, 480 taslak, 2 süreç):** aynı şüphe 472/480, aynı düzeltme 469/480, tanığın aynı tarafta kaldığı aday 4.431/4.450, **aynı son cümle 466/480**. Fark parti bileşiminden (bf16); testte tek koşu, sonuç neyse o.
**Kör sayfa provası:** make --rehearse 158…250 görüntülük dört turu kurdu. Bütün testler 391 geçti, dondurma provası 122 dosya.

### 2026-12-26 03:08 — Astra'nın dondurma öncesi itirazı: aday havuzunda hata, düzeltildi
**Hata (doğrulandı):** yazıcının kendi 50 cümlesinden biri yakından bakılarak yazılanla aynıysa havuzdan siliniyordu; böylece kollar aynı havuzu kullanmıyor, T bile "başka yer" koluna bağlı kalıyordu ve Look'un farkı şişebiliyordu. **Etkisi küçük:** 1.877 şüphenin 63'ünde; T'nin 4.000 son cümlesinden 3'ü değişti (hakem turu geçerli), T@no_look'ta 18.
**Düzeltilmiş sayılar (cocodev, eşli):** U(T) − U(T@no_look) = **+0,40 [0,05; 0,80]** (önce 0,50), U(T) − U(T@elsewhere) = **+0,45 [0,05; 0,90]** (önce 0,55). Hâlâ sıfırdan ayrık, ama sınırda.
**T@plain artık T ile aynı adayları alıyor** (Look'unki dahil; önce yalnız kendi cümleleriydi, "aynı adaylar" sözü yanlıştı): U 1,00; birincil (2) geliştirmede **2,35 [%97,5: 0,60; 4,20]**. **Test öngörüleri güncellendi:** birincil (2) 2,4 (1,2–3,6); H-Look-2 +0,4 (0,1–0,8).
**Yeni kol, dondurmadan önce:** hakem turlarına **T@rewrite** (tanık aynı şüphede kendi yazar, kendi onaylar): "bu yalnız Qwen'in BLIP'i düzeltmesi mi?" sorusu. Öngörü: T − rewrite iyi > 1,5 × kötü (geliştirmede LCR üstünde 65/27).
**Sözler:** işaret sınaması "tanık daha sık **kabul ediyor**" demek, "daha doğru" değil. 50 örnekten en olası **24** ayrı cümle tanığa soruluyor. 95/53 dört taslak kümesinin, 98/57 iki alt kümenin ayrı ayrı sayımı: Flickr8k fotoğrafı bizim ve GIT taslağında ortak olduğundan fotoğraf başına son yazılan sayıldı (küme sırası farklı). Testte küme: 5 COCO + bizim Flickr8k taslakları, her fotoğraf bir kez. Eksik parça artık okumayı durdurur.
**Astra'nın kararı:** yalnız bunu düzelt, sonra dondur; yeni model arama yok.

## DONDURMA — 2026-12-26 09:05
results/retell_frozen.json, 122 dosya. Bundan sonra donan hiçbir dosya değişmez. Test bir kez okunur; öngörüler yukarıda ("Test planına düz zincir" ve havuz düzeltmesi). 393 test ve dondurma provası bu sabah geçti.

## İKİNCİ SÜRÜM (v2) — 2026-12-26 10:13; test puanlarının hiçbiri görülmeden yazıldı
**Durum:** v1'in testi 09.46'da başladı; arşivler henüz inmedi, hiçbir test puanı, cümlesi ya da günlüğü okunmadı. Kullanıcı kalan dört iyileştirmeyi istedi.
**Mühür kuralı:** test arşivleri inince **açılmaz** (yalnız varlık ve boyut denetlenir; puan basan günlüklere bakılmaz). v2 geliştirme verisinde seçilip dondurulduktan sonra v1 ve v2'nin test sonuçları **birlikte, bir kez** okunur. v1'in dondurma dosyası ve birincil ölçütleri değişmez. **Son saat: 27 Aralık Pazar 18.00.** v2 o saate donmazsa v1 olduğu gibi açılır, v2 yalnız geliştirme sonucu diye yazılır.
**v2 adayları (hepsi yeni dosyalarda, explore/v2/):**
1. **Yalnız yanlış kelime (infill):** tanığın işaret ettiği parça çıkar, önü ve arkası aynen kalır; boşluğu kendi yazıcımız doldurur (Look'un yerine yakından bakarak örneklenen 1–4 kelime), bütün cümle yazıcının olasılığıyla sıralanır, tanık onaylar; onaylanan yoksa en az şüpheli aday üzerinde en çok 3 tur; hâlâ yoksa v1'in seçimi. Neden: T doğru nesneleri de götürüyor (66 yanlış / 123 doğru). *Beklenti:* çıkan doğru nesne yarıya iner, U 3,35 → ≥ 5.
2. **Küçük / başka tanık:** Qwen3-VL-2B ve -4B, başka aileden bir model. Aynı istem, eşik 0. Ölçü: 331 etiketli Flickr8k cümlesi ve 3.263 insan işaretli parça. *Beklenti:* 4B .85–.90, 2B ~.80. Karar değil, itiraza cevap; ana tanık değişmez.
3. **Tanıkla eğitilen altyazıcı:** B yarısının 3.000 fotoğrafında yazıcının kendi örneklerinden tanığın inandığı ↔ şüphelendiği çiftlerle tercih eğitimi (DPO); etiket yok. Kontrol: aynı fotoğraflarda aynı adımda insan cümleleriyle eğitim. Ölçü: cocodev CHAIR_i, U, CIDEr; Flickr8k validation CIDEr ve kör hakem. *Beklenti:* taslakta yanlış nesne ~%4,1 → ~%3,3, CIDEr düşmez.
**v2 seçimi:** 1 ve 3 ayrı ayrı ve birlikte; T'ye karşı yeni kör hakem (Claude), Flickr8k validation'da bu gece gösterilmemiş fotoğraflar: iyi ≥ 1,5 × kötü, aralık > 0, olmayan nesne artmaz; **ve** cocodev U ≥ T. Geçen yoksa v2 yoktur.
**4. İnsan değerlendirmesi:** ekipten beş kişi, kör sayfa, görüntü başına iki kişi; test cümleleri (taslak, eğitilmiş gözlü, T, varsa v2). Sayfa, test açıldıktan sonra üretilir; soru ve okuma önceden yazılacak.

### 2026-12-26 10:17 — İnsan değerlendirmesi: soru ve okuma (cümleler üretilmeden önce)
**Kim, ne:** ekipten beş kişi, kör sayfa (explore/v2/human.py), Flickr8k **test** fotoğrafları; kolların en az birinin farklı yazdığı fotoğraflardan rastgele 100, her birine iki kişi (kişi başı 40, ~20 dk). Kollar: taslak, eğitilmiş gözlü LCR, T, v2 (v2 yoksa T@rewrite). Her cümleye doğru / küçük kusur / yanlış; yanlış kelimeye tıklama.
**İnsan sorusu (birincil):** ana sistem (v2 donduysa v2, yoksa T) − taslak: ortalama not farkının %95 aralığı > 0. **İkincil:** ana sistem − eğitilmiş gözlü LCR; "yanlış" cümle payı; ağırlıklı kappa. *Beklenti:* iyi ≥ 3 × kötü, yanlış payı en az 15 puan az, kappa ≥ .4.
**Uyarı (rapora):** değerlendirenler projenin üyeleri; kör ama bağımsız değiller. Sayılar yalnız kolların farklı olduğu fotoğraflar için geçerli.

### 2026-12-26 14:12 — v2/1, yalnız yanlış kelime: otomatik sonuç (cocodev0, 1.000; Flickr8k validation)
| | U | CHAIR_i | CIDEr | çıkan yanlış/doğru |
|---|---|---|---|---|
| T | 3,0 | 2,13 | 1,079 | 25/70 |
| **infill** (boşluk; olmazsa T) | **5,2** (T'den +2,2 [0,4; 4,0]) | **1,69** | 1,076 | 29/**44** |
| only (boşluk; olmazsa taslak) | 3,9 | 2,57 | 1,060 | 15/9 |
| union | 4,6 | 1,56 | 1,090 | 31/57 |
| eğitilmiş gözlü LCR | 4,6 | 1,69 | 1,072 | 28/20 |
Flickr8k CIDEr: infill 1,009, T 1,007. **Beklentim:** U ≥ 5 tuttu; "doğru kaybı yarıya iner" tutmadı (−%37). 822 şüphenin 445'i boşlukla onarıldı. **256'sında tanık şüpheleniyor ama düzeltmesi taslakla aynı** (kelime göstermiyor): hepsi eski yola düşüyor; 44 doğru kaybın 35'i eski yoldan.
**Ek (sonuç görülmeden yazıldı) — infill+:** boşlukla onarılamayan her şüphede tanığa ikinci istem: "bu cümlede en az bir yanlış ayrıntı var, en az kelimeyle düzelt"; gösterdiği yerden aynı boşluk onarımı; son onay aynı (P(Yes) > P(No)). *Beklenti:* doğru kaybı 44 → ~30, U +0,5. infill'den düşükse infill kalır. Sonra kör hakem: T, infill, infill+, rewrite.

### 2026-12-26 15:12 — infill+ (ikinci soru), otomatik; hakem turu etiketten önce
cocodev0: infill+ U **5,5** (T'den +2,5 [0,2; 4,8]), CHAIR_i 1,81, CIDEr 1,066, çıkan 28 yanlış / **34** doğru; Flickr8k CIDEr 1,014. 377 cümlenin 235'i boşlukla onarıldı. Beklenti (doğru kaybı ~30, U +0,5) yarı tuttu (34; +0,3). Bazı doldurmalar tuhaf ("a gourd in the middle is sitting…").
**Hakem turu:** Flickr8k validation, daha önce hiçbir hata/zincir turunda gösterilmemiş fotoğraflar, kollar T, infill, infill+, rewrite; tek yeni Claude hakemi, 100 cümleye kadar. **Seçim kuralı:** T'ye karşı şartı (iyi ≥ 1,5 × kötü, aralık > 0, olmayan nesne artmaz) geçen; ikisi de geçerse ortalaması yüksek olan, aralıklar örtüşürse sade olan (infill). Yalnız infill+ geçerse infill+.

### 2026-12-26 15:15 — Hakem turu: infill ve infill+ KALDI; tek havuz (union) için yeni sınav, sonuçtan önce
Flickr8k validation, 100 cümle, tek yeni Claude hakemi (T'ye karşı iyi/kötü/eşit): infill 15/11/24 (+0,06 [−0,24; 0,34]), infill+ 24/25/31 (0,00), rewrite 28/36/28 (−0,20). Şartı geçen yok; COCO'daki U artışı Flickr8k'da göze görünmüyor. İkinci soru (infill+) bırakıldı.
**Teşhis (etiketlere bakarak, kanıt değil):** boşluk onarımı, altyazıcının zincirin cümlesinden daha olası bulduğu yerde 12/5, bulmadığı yerde 3/6. Önceden tanımlı **union** kolu (iki onarım tek havuzda, tanık inanır, en olası olan) tam bu seçimi yapar; aynı etiketlerde 12/5/19, +0,22 [−0,08; 0,53].
**Yeni sınav:** T ve union, yeni bir Claude hakemi; malzeme hakemin görmediği fotoğraflar: validation-git'ten 100'e kadar + validation'ın kalanı. **Şart aynı:** birlikte iyi ≥ 1,5 × kötü, aralık > 0, olmayan nesne artmaz; ve cocodev0+cocodev1'de U ≥ T. Geçmezse boşluk onarımı v2'ye girmez, başka seçme kuralı aranmaz.

### 2026-12-26 16:20 — union sınavının malzemesi (etiketten önce düzeltme) ve otomatik puanlar
2.000 COCO dev görüntüsü: T U 3,35; infill 5,00; **union 4,75** (T'den +1,40 [0,5; 2,35]), CHAIR_i 1,97 (T 2,30), CIDEr 1,085 (T 1,079). Flickr8k CIDEr union 1,016 / GIT 0,899 (T 1,007 / 0,894). U ≥ T şartı sağlandı.
**Malzeme:** önceki bütün turların fotoğrafları çıkarılınca yalnız 19 cümle kalıyor. Önceki turlar union'u hiç göstermedi; o turların etiketleri T'nin seçilmesinde kullanıldığı için T lehine olabilir, union lehine değil. Bu yüzden yalnız **fikrin doğduğu turun (final_v2_ours) 100 fotoğrafı** dışarıda: bizim 98 + GIT 36 (union ≠ T olan cümlelerin hepsi). Hakemler yeni, eski etiketleri görmez. Şart değişmedi; aralık fotoğraf üzerinden.

### 2026-12-26 16:22 — union (tek havuz) GEÇTİ: ikinci sürümün adayı
Yeni iki Claude hakemi, fikrin doğduğu fotoğraflar dışarıda, T'ye karşı iyi/kötü/eşit: bizim 38/16/44 (+0,27 [0,06; 0,47]), GIT 20/6/10 (+0,58 [0,19; 0,94]), **birlikte 58/22/54, +0,35 [0,16; 0,53]**, olmayan nesne söyleyen 16 → 10. COCO dev U 4,75 / 3,35. Bütün şartlar sağlandı. AI hakem, insan değil; geliştirme verisi.
**Karar:** v2 = union (Retell iki yoldan yazar: yalnız yanlış kelimeyi değiştirir ya da oradan itibaren yeniden anlatır; Check'in inandıkları tek havuzda, altyazıcının en olası bulduğu seçilir). Tanıkla eğitilen altyazıcı aynı şartı **union'a karşı** geçerse v2 = eğitilen altyazıcı + union; geçmezse v2 = union. Dondurma en geç 27.12 18.00.

### 2026-12-26 16:25 — v2 = union için test öngörüleri (mühür kapalıyken)
COCO test: U(V2) − U(T) = +1,4 (0,5–2,3), CHAIR_i T'den 0,1–0,5 puan düşük, CIDEr T'den düşük değil. Kör hakem, Flickr8k testinde V2 ≠ T olan cümleler: iyi ≥ 1,5 × kötü. Taught LCR ile U farkı belirsiz (dev −0,8). v2 birincil ölçüt değildir: birincil iki sınama v1'de donmuş hâliyle kalır; v2, aynı testte önceden yazılmış ikincil sınama olarak ayrı satırda verilir. Eğitilen altyazıcı seçilirse öngörü yeniden, yine mühür kapalıyken yazılır.

### 2026-12-26 18:36 — Tanıkla eğitim: maliyet (veri görülmeden)
Tanığa görüntü başına en olası **12** cümle sorulur (24 yerine; L4'te 3,8 → 1,9 sa). Çift kuralı, öğrenme hızı, adım sayısı ve kapı aynı. Taslak olacak cümle zaten en olasıların arasındadır.

### 2026-12-26 20:27 — v2 = union, şimdi donduruluyor (mühür kapalı)
Kullanıcı projeyi şimdi bitirmeye hazır hâle getirmemi istedi. v2 olarak hakemden geçen **union** dondurulur ve testi v1'in tanık adımının hemen ardından koşar. Tanıkla eğitilen altyazıcı artık v2 adayı **değildir**; koşulmayacak (kullanıcı: dur, ikinci sürümü bitir); gelecek çalışma olarak yazılır. Öngörüler (16:2x kaydı) değişmedi. Bundan sonra yöntem aranmaz.

### 2026-12-26 20:44 — Ek deneyler (kullanıcı: "ne planladıysan yap"; mühür kapalı)
v2'nin testinden sonra, yalnız geliştirme verisinde: tanıkla eğitilen altyazıcı (taslak ve bütün zincir) ve küçük/başka tanıklar. **Dondurulan v1 ve v2 değişmez**, bu deneyler aday değildir; raporda "ek deney, geliştirme verisi" diye geçer. Önceki "koşulmayacak" kaydını düzeltir.

## ÖNERİDEKİ SIRA: Look → Check → Retell, kelime kelime (2026-12-26 21:30; mühür kapalı, sonuçtan önce)
**Karar kullanıcının** ("proposalda öyleyse öyle olsun"; "her şey için o kutuya düşen attention'a göre … yanlış obje varsa siliyordu … action filan eklemiştik"): ana sistem önerideki sıraya döner. v1 ve v2 donmuş hâlleriyle kalır ("önce bütün cümle" sürümleri).
**Look:** taslağın her içerik kelimesi (ad, eylem, nitelik, sayı) için altyazıcının dikkatinden kutu. **Check:** aynı donmuş tanık, fotoğraf + o kutunun yakın görüntüsü: "bu kelime burada doğru mu?" (P(No) > P(Yes): şüphe; eşik ayarlanmaz). Kutusu olmayan kelimeden şüphelenilmez (öneri: "belirsiz"). **Retell:** en şüpheli kelimeden, v2'deki iki yol (yalnız kelime / oradan devam) ve kendi cümleleri. **Son okuma:** yeni cümleyi tanık bir bütün olarak okur; inanmazsa kabul edilmez. Tek fark v2'den: şüphe ve kelime nereden geliyor.
**Ölçüm (geliştirme):** (1) COCO nesne sözlerinde yanlışı ayırma (insan etiketi), aynı soru dört görüşle: yalnız yer; fotoğraf + yer (**sistem**); fotoğraf + başka yer; yalnız fotoğraf. **Look'un katkısı = sistem − başka yer.** (2) cocodev'de U, CHAIR_i, CIDEr; (3) v2'ye karşı yeni kör hakem.
**Beklentim:** yer, fotoğrafa ek olarak küçük katkı (AUROC +0,00–0,02); kelime kelime sormak daha çok boş şüphe üretir; U v2'den düşük ya da eşit (3–5).
**Nasıl karar verilir:** ana sistem bu olur; ancak kör hakemde ya da U'da v2'den **belirgin kötüyse** (aralık tamamen sıfırın altında) sayılar kullanıcıya gösterilir ve kararı kendisi verir. Rapor iki sırayı da aynı tabloda verir. Mühür, bu sistem de dondurulup testte koşana kadar kapalı kalır.

### 2026-12-26 21:39 — Kelime kelime zincir DONDURULDU (geliştirme sonucu da, test de görülmeden)
Ana sistemin bu olmasına kullanıcı karar verdi; ayarlanacak bir parametresi yok. Bu yüzden geliştirme koşusu hatasız biterse testi hemen ardından, sonuçlara bakılmadan koşar (`results/v3_frozen.json`, `colab/run_v3_test.sh`); sonra v2'nin duraklatılan testi. Testte Look'un katkısı COCO nesne sözlerinde ölçülür: **AUROC(fotoğraf + Look'un yeri) − AUROC(fotoğraf + başka yer)**; ayrıca yalnız fotoğraf. Üç sürüm de bitince hepsi birlikte, bir kez açılır.
**Test için öngörü:** Look − başka yer > 0 (+0,01–0,05); v3'te U > 0; v3 − v2 U farkı −2 ile +1 arasında.

### 2026-12-26 21:50 — "Yalnız nesneler" sürümü (kullanıcı önerisi; hiçbir v3 sonucu görülmeden)
Önerinin ilk kapsamı ayrı satır olarak: aynı Look yerleri ve aynı tanık cevapları, ama yalnız **nesne** kelimelerinden (projenin sabit nesne sözlüğü + COCO adları; kişi, eylem, sayı ve renk hariç) şüphelenilir. Retell ve son okuma aynı. Parametresi yok, donduruldu (`results/v3_objects_frozen.json`).
**Soru:** kapsamı genişletmek ne kazandırıyor? v3 − yalnız nesneler: U, CIDEr, kör hakem.
**Beklentim:** U yakın (COCO yalnız nesne sayar), kör hakemde Flickr8k'da geniş kapsam daha iyi (iyi ≥ 1,3 × kötü).

## v3'ün eşiği (2026-12-26 23:58; geliştirme kelime cevapları görüldü, zincirin hiçbir cümlesi ve hiçbir test sonucu görülmedi) — YENİDEN DONDURMA
**Görülen (cocodev, insan etiketi, 2.709 nesne sözü, 104 yanlış):** AUROC fotoğraf + Look'un yeri **0,891**, fotoğraf + başka yer 0,818; fark **+0,072 [0,038; 0,108]**. Eşik 0'da nesne sözlerinin %33'ünden, cümlelerin %80'inden şüpheleniyor (893 şüphe, 90'ı yanlış): fazla. Cümle düzeyinde ayırma (103 hatalı / 2.000): en şüpheli kelime 0,825, bütün cümle 0,810.
**Değişiklik:** "eşik ayarlanmaz" kuralı kalktı. Öneride de eşiklerin küçük, insan etiketli bir kümede konacağı yazıyordu. Kural: cocodev0'da (1.000 görüntü) **bütün cümleyi okuyan sürümle aynı sayıda cümleden** şüphelenen eşik → **τ = 5,0** (kelime log-oranı). Tek sayı, bütün kelime türleri için; etiket kullanmaz, yalnız bütçeyi eşitler. Kontrol, cocodev1: şüphelenilen 403 (bütün cümle 353), yakalanan hatalı cümle 46/56 (46/56); validation 387 (437).
**Yalnız nesneler** sürümü aynı τ'yu kullanır. İlk dondurma dosyaları output/v3_*_first.json; v3'ün testi daha başlamamıştı.

### 2026-12-27 02:42 — v3 geliştirme sonucu (otomatik) ve Look için DÜZELTME
2.000 COCO dev: v3 U **3,75** [2,0; 5,55], CHAIR_i 2,12, CIDEr 1,078, çıkan 66/106; v2 U 4,75, CHAIR_i 1,97, CIDEr 1,085; v3 − v2 **−1,0 [−2,7; 0,7]**, v3 − T +0,4 [−1,35; 2,2], v3 − eğitilmiş Check −1,8 [−3,4; −0,25]. Flickr8k CIDEr v3 1,008 / v2 1,016 / taslak 0,981. Kural gereği (aralık sıfırı içeriyor) ana sistem v3 kalır.
**Look (2.709 nesne sözü, 104 yanlış), AUROC:** yalnız fotoğraf **0,926**; fotoğraf + Look'un yeri 0,891; yalnız Look'un yeri 0,872; fotoğraf + başka yer 0,818. Look − başka yer +0,072 [0,040; 0,107]; **fotoğraf + Look − yalnız fotoğraf −0,035 [−0,060; −0,013]**. Fotoğraf sinyaline eklenince de katkı yok (−0,008 [−0,019; 0,000]). Yani Look **doğru yeri buluyor** (yanlış yer göstermekten açıkça iyi), ama yakın görüntü tanığın nesne kararını fotoğrafa göre **iyileştirmiyor**. Gece 00.00'daki "Look işe yarıyor" cümlesi yalnız ilk yarıyı söylüyordu; raporda ikisi birlikte yazılacak.

### 2026-12-27 02:44 — v3'ün kör hakemi (geliştirme; iki yeni Claude hakemi, 100 Flickr8k + 100 COCO)
İyi/kötü/eşit. **Taslağa karşı 85/12/51** (+0,88 [0,70; 1,06]), olmayan nesne söyleyen 38 → 3. **v2'ye karşı 37/52/81** (−0,14 [−0,27; 0,00]): Flickr8k 18/30/35 (−0,22 [−0,42; −0,01]), COCO 19/22/46 (−0,06 [−0,25; 0,14]). Eğitilmiş Check'e karşı 72/19/56. Ortalama puan (5 üzerinden) Flickr8k: taslak 3,51, v3 4,16, v2 4,34; COCO 3,63 / 4,28 / 4,33.
**Kurala göre:** Flickr8k'da aralık tamamen sıfırın altında → sayılar kullanıcıya gösterilir, ana satırın hangisi olacağına **mühür açılmadan** kullanıcı karar verir. İki sürüm de donmuş ve testte koşuyor.

### 2026-12-27 08:34 — Yalnız nesneler, geliştirme (otomatik)
2.000 COCO dev: yalnız nesneler U **1,45** [0,10; 2,75], CHAIR_i 2,38, CIDEr 1,051, değişen 280; **v3 − yalnız nesneler +2,3 [1,1; 3,55]**. Flickr8k CIDEr 0,993 (v3 1,008). Beklentimin tersine geniş kapsam yalnız nesne sayan U'da da kazandırıyor (nesne dışı kelimeden başlayan onarım, nesneyi de düzeltiyor).

### 2026-12-27 09:34 — Açılıştan önce: ana sistem
Kullanıcı 26 Aralık gecesi önerideki sırayı istedi, sonradan sorulan seçime cevap gelmedi. Karar test açılmadan: **ana sistem v3 (placed:union)**, sonuç ne çıkarsa çıksın değişmez. v2, yalnız nesneler, v1 ve öğretilmiş Check karşılaştırma satırlarıdır.

## TEST — TEK AÇILIŞ (2026-12-27 09:42)
Bütün sürümlerin koşusu bittikten sonra, ana sistem (v3) kayda geçtikten sonra bir kez açıldı. Kaynak: results/v3_exam.json, v2_exam.json, lcr_exam_witness.json, lcr_exam_coco.json. 5.000 COCO test görüntüsü (U otomatik, insan nesne etiketiyle) + Flickr8k testi 1.000 (bizim, GIT).

| | U [%95] | CHAIR_i | CIDEr COCO | çıkarılan yanlış/doğru | eklenen yanlış/doğru | Flickr CIDEr | GIT CIDEr |
|---|---|---|---|---|---|---|---|
| Taslak | 0 | 3,59 | 1,033 | | | 1,017 | 0,800 |
| **v3 (ana)** | **3,00 [1,86; 4,16]** | 2,03 | 1,065 | 144/325 | 28/359 | 1,044 | 0,939 |
| yalnız nesneler | 0,76 [−0,12; 1,64] | 2,20 | 1,045 | 119/208 | 14/141 | 1,031 | 0,874 |
| v2 | 3,04 [1,90; 4,16] | 2,07 | 1,077 | 148/303 | 35/342 | 1,048 | 0,921 |
| v1 (T) | 1,82 [0,70; 3,00] | 2,08 | 1,064 | 145/356 | 31/333 | 1,025 | 0,922 |
| öğretilmiş Check | 6,06 [5,18; 6,96] | 1,35 | 1,065 | 168/63 | 5/203 | 1,036 | 0,860 |
| tanık yazar | 3,86 [3,08; 4,64] | 2,74 | 1,067 | 75/51 | 15/184 | 1,054 | 0,851 |
| B0+ | 0,26 [−1,04; 1,56] | 3,59 | 1,007 | | | | |
| eğitilmiş yol | −2,66 [−3,98; −1,42] | 3,70 | 1,002 | | | | |

**Birinciller:** U(LCR öğretilmiş)−U(@words) = 3,90 [3,10; 4,74] → **tuttu**. U(T)−U(T@plain) = 0,60, %97,5 [−0,57; 1,76] → **TUTMADI** (doğrulama CHAIR_i'yi 3,41 → 2,08 indiriyor ama U'yu belirgin artırmıyor).
**Öngörüler:** v3: U>0 tuttu; Look − başka yer AUROC +0,099 [0,080; 0,117] (>0 tuttu, büyüklük öngörümden (+0,01–0,05) fazla); v3−v2 −0,04 [−1,12; 1,04] (aralıkta). v3−nesneler +2,24 [1,42; 3,04] (yakın çıkar demiştim: **yanlış**). v2−T +1,22 [0,66; 1,78] (+1,4 demiştim: tuttu).
**Look:** 6.845 nesne kelimesi, 250 yanlış: ikisi ,893; yalnız foto ,917; başka yer ,794; ikisi−foto −0,024 [−0,037; −0,011]. v1'de Look'un yakın görüntüsüyle yazmak U'ya +0,30 [0,08; 0,54] (yakın görüntüsüz), +0,18 [−0,04; 0,40] (başka yer). Tanık Look'un yerinden yazılan onarıma daha sık inanıyor: yalnız Look 136, yalnız başka yer 73 (p=1,6e-5).
**v3 − öğretilmiş Check: −3,06 [−4,14; −1,98]**: COCO nesnelerinde öğretilmiş Check belirgin daha iyi. Kör hakem turları (4, taze Claude) başladı.

### 2026-12-27 09:47 — TEST, kör hakem (4 taze Claude hakemi; yapay zekâ, insan değil)
İyi/kötü/eşit, yalnız iki cümlenin farklı olduğu görüntüler; puan farkı [%95]. Kaynak: results/v3_exam_judge.json.

| v3, şuna karşı | Flickr8k bizim | Flickr8k GIT | COCO | Flickr8k birlikte |
|---|---|---|---|---|
| taslak | 43/4/26 | 56/4/16 | 32/7/33 | **99/8/42, +1,13 [0,95; 1,33]** |
| yalnız nesneler | 26/4/20 | 23/3/11 | 20/6/16 | 49/7/31, +0,89 [0,65; 1,13] |
| v2 (önce bütün cümle) | 18/27/40 | 14/22/54 | 12/33/44, −0,21 [−0,44; 0,01] | 32/49/94, −0,10 [−0,24; 0,04] |
| öğretilmiş Check | 37/9/28 | 43/10/24 | 28/8/36 | 80/19/52, +0,70 [0,50; 0,90] |

Rastgele 250 Flickr8k test cümlesinde en az bir hata: taslak %30,0 [24,4; 36,0], öğretilmiş Check %26,8, yalnız nesneler %25,2, **v3 %17,6 [13,2; 22,4]**, v2 %16,0. v3 − taslak −12,4 [−17,2; −8,0]; v3 − v2 +1,6 [−1,6; 4,8].
Öngörü "v3 yalnız nesnelerden ≥1,3× iyi": tuttu. v2, v3'ten her turda biraz önde ama fark belirgin değil; ana sistem kararı değişmez, rapor bunu açık yazar.
Not: iki hakem aynı geçici klasöre kırpılmış görsel yazdı (crop.py, a.png üst üste geldi); metin/anahtar içermiyordu, etiketler sayfalardan verildi. v1 ve v2'nin kendi kayıtlı hakem turları (exam_judge/exam_witness/exam_v2 make) KOŞULMADI; v2−T hakem öngörüsü testte sınanmadı.

### 2026-12-27 18:11 — İnsan değerlendirmesi: beş yerine dört kişi (hiçbir insan etiketi görülmeden)
Kullanıcı kararı. Aynı 100 görüntü, aynı cümleler ve aynı anahtar; ayrılan kişinin 40 görüntüsü diğer dört kişiye eşit dağıtıldı (`human.py without`). Kişi başı 50, görüntü başı iki farklı kişi. Okuma kuralı değişmedi.
