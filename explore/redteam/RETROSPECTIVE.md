# Geriye dönük inceleme: ilk günden 24 Aralık 2026'ya

Yalnız CPU. Test verisi (Flickr8k test, `coco0`..`coco4`) açılmadı, kilide dokunulmadı, bu dosya dışında proje dosyası değişmedi. REVIEW 1–3'ün denetledikleri tekrarlanmadı.

**Kaynak işaretleri.** **[H]** bu incelemede kayıtlı dosyalardan yeniden hesaplandı. **[O]** belgede ya da sonuç dosyasında okundu. **[Ç]** benim çıkarımım.
Hesap betikleri (`r1`..`r16`) oturumun geçici klasöründe: `/private/tmp/claude-501/s/657790406388/scratchpad/retro/`. Kalıcı değildir.
**Terimler.** y/d = yanlış/doğru nesne. U = 100 görüntüde net doğru düzenleme. π = yanlış iddia payı. Uygun iddia = kapının bakabildiği iddia. "Hakem" = kör yapay zekâ hakem, insan değil.

**Keşif sayımı.** Buradaki her yeni analiz keşiftir ve okunmuş veridedir. Sisteme alternatif olarak 5 şey denendi: detektör skorunun 3 başka biçimi, τ'suz kapı, 0,69 eşiği. **Hiçbiri sistem değişikliği olarak önerilmiyor.**

## 0. Kısa sonuç
1. **Dondurulacak sistemi değiştirmeyi gerektiren bir şey bulmadım.** Kodu değiştirecek iki aday çıktı (τ'yu atmak, eşiği gevşetmek); ikisi de sınandı ve karar noktasında kazandırmadı.
2. **Dondurmadan önce tek iş, protokole birkaç satır:** ilerleme raporunda söz verilen H1b (aynı COCO test'te CHAIR_i en az %10 göreli düşüş) bugünkü ölçütlerde yok. Tutma olasılığı yaklaşık yarı yarıya (A1).
3. **"Darboğaz Check" cümlesi eksik.** COCO'nun yanlış saydığı anmaların yalnız yarısı kapının önüne geliyor. Kalanı Kasım'daki kelime listesi ve kapsam kuralları dışarıda bırakıyor (A2).
4. **Rapordaki iki Look cümlesi fazla güçlü** (A3, A4). Look'un gerçek hatalardaki yeri ilk kez insan kutusuyla ölçüldü ve sentetik testteki üstünlük görülmedi.
5. **Unutulmuş iyi haber:** pilotun kullanılmamış etiketleri, dondurulacak kapının Flickr8k'de de isabetli olduğunu gösteriyor: 11 yanlış / 2 doğru (B1).

## 1. Karar zinciri
| Tarih | Karar | O günkü dayanak | Bugün bilinen | Hüküm |
|---|---|---|---|---|
| 13 Kas | BLIP decoder'ı Flickr8k A yarısında ince ayar; 1. epoch | val CIDEr 0,669 → 0,979 [O] | Seçilen epoch'un RUOR'u üçü içinde en yüksek (15,8 / 14,1 / 14,5) [O]. COCO'da "dog" iddialarının %11,7'si yanlış, GIT'te %3,9 [H] | Geçerli; COCO için hiç sınanmadı |
| 13 Kas | Kelime listesi: Flickr8k eğitiminde en az 30 kez geçen isimler | Flickr8k için makul | COCO'da yanlış anmaların %35'i listede yok [H] | **COCO için zayıfladı (A2)** |
| 13 Kas | Kişi sözcükleri düzeltilmez | Cinsiyet/yaş puanlanmasın | Kişi hatası %1,6–1,9, başabaşın altında; yalnız detektörlü deneme 3 yanlış / 5 doğru işaretledi [H] | **Geçerli** |
| 13–14 Kas | Dikkat haritasından cümle ortalamasını çıkar | Bölge doğruluğu 12,9 → 55,7 [O] | Aynı kutu kuralıyla ham harita 45,4, düzeltilmiş 71,9 [O] | Geçerli, payı abartılıyor (A3) |
| 14 Kas | Look v4: 4 başlık, kişide SAM | val 76,1 → 80,4 [O] | Ölçüm yalnız doğru kelimelerde; SAM düzeltmeyi etkilemiyor | Geçerli, kapsamı dar |
| 14 Kas | Küçük kutu filtresi kalktı | Küçük nesne %39,5 → %83,3 | Sayım hatalıydı; doğrusu %4,9 → %55,6 [O] | Geçerli, sayı düzeltildi |
| 14 Kas | "Kararı yalnız detektör verir"; Check v3 bırakıldı | İlke kararı, ölçüm değil | v3'ün en güçlü sinyali (örneklerde geçme payı) 23 Aralık'ta kapıya geri girdi | **Fiilen terk edildi, yazılmadı (A5)** |
| 15 Kas | S4 rakip terimi | Sentetik takaslar | REVIEW 1 kuşkuluydu; COCO insan etiketinde yardım ediyor [H] | **Geçerli, ilk kez insan etiketiyle (B2)** |
| 15 Kas | S4 sınıf eşikleri τ_c, λ = 2,5 | Referansta anılma | COCO'da sıralamayı bozuyor; karar noktasında zararı yok [H] | **Zayıfladı (A6)** |
| 15 Kas | Zemin (stuff) | S4 dokunuyordu | Pilotta doğru zemin silmesi 0/13 [O]; artık dokunulmuyor | Çürütüldü ve düzeltildi |
| 20 Kas | Look, yanlış kelimede de gerçek nesneyi bulur | Sentetik: 81,7'ye 22,3 | Gerçek hatalarda 6/16'ya 5/16 [H] | **Zayıfladı (A4)** |
| 23 Ara | Ölçüt: referans vekili yerine COCO nesne etiketi | Vekil yanıltıcıydı | Pilot doğruluyor: referansın anmadığı 61 iddianın 32'si doğru [H] | Geçerli |
| 23 Ara | Yalnız COCO'nun adlandırdığı sözcükler | Ölçülebilirlik | Pilot: COCO içi 11 y / 2 d, dışı 10 y / 9 d [H] | **Geçerli, insan etiketli destek (B1)** |
| 23 Ara | Eşik P(doğru) < 0,5 | Kesmede kazanç +1, kayıp −1 | Uygulayıcı değişti, gerekçe artık tam tutmuyor; değer yine de iyi [H] | Gerekçe zayıf, karar geçerli (A7) |
| 23–24 Ara | Görüntü başına tek iddia | Basitlik | cocofit, dev ve GIT'te iki şüpheli iddialı görüntü yok [H] | Geçerli, etkisiz |
| 24 Ara | Uygulayıcı: CEM+ yerine donmuş altyazıcı | Üç kümede U daha yüksek | REVIEW 3 doğruladı | Geçerli; bedeli A1'de |

## 2. Bulgular
### A. Yanlış ya da eskimiş varsayımlar (sonuca etkisine göre sıralı)

**A1. H1b sözü bugünkü ölçütlerde yok. Rapordaki bir iddiayı değiştirir.**
- `report/progress1/main.tex` (satır 367 ve sonrası): COCO Karpathy test'te CHAIR_i, B0'a **ve B0+'a** göre en az %10 düşecek [O]. Aynı metin, hata oranı %8 veya altındaysa H1b'nin ana doğruluk kanıtı olacağını söylüyor. Bugün π %5,4.
- Protokolde H1b yalnız erken planda geçiyor, %10 ölçütü hiç yok. `final.py` tablosunda B0+ satırı yok.
- Görülmüş veride göreli düşüş [H]: birincil sistem cocofit+dev'de %11,7 [8,0, 15,6]; CEM+ %15,4 [11,2, 19,8].
- Test benzetiminde (B0'a karşı, nokta tahmini) %10'u geçme olasılığı [H]: birincil 0,72; etkinin %15'i kaybolursa 0,47; %30'u kaybolursa 0,20. CEM+ için yaklaşık 0,96.
- **Tuzak [Ç]:** birincil sistem U'yu geçip %10'da kalabilir, ikinci satır CEM+ ise %10'u geçebilir. Önceden yazılmazsa CEM+'ı öne çıkarmak sonuca göre seçim olur.
- **Eylem, dondurmadan önce:** §6'daki satırları protokole ekle. Kod değişmez; oran kaydedilen CHAIR_i'lerden çıkar.

**A2. Kapı, yanlış sözcüklerin yarısını hiç görmüyor. Rapordaki bir iddiayı değiştirir.** [H]

| yanlış anma | cocofit | BLIP dev | GIT dev |
|---|---|---|---|
| toplam | 178 | 120 | 105 |
| kapının önüne gelen (uygun) | 93 (%52) | 61 (%51) | 74 (%70) |
| kelime listesinde yok | 62 | 41 | 23 |
| – bunun içinde "orange" rengi | 21 | 15 | 5 |
| kişi | 19 | 14 | 3 |
| öteki | 4 | 4 | 5 |

- Listede olmayanlar: bowl, knife, sandwich, laptop, bear, tv, toilet ve başka COCO sınıfları (`person` dışında 40 sınıf).
- "Orange" bir ölçüt kusuru: "orange shirt" CHAIR'de portakal sayılıyor. REVIEW 1 kusuru anmıştı, boyutunu vermemişti. Çıkarılınca taslak CHAIR_i 4,06 → 3,63, dev 4,15 → 3,68, GIT 3,45 → 3,31.
- Halka ayrıştırması tavanı 3,03 alıyor. Bütün yanlış anmalar sayılsa 5,93 olur. Yani kapıdan **önce** 100 görüntüde yaklaşık 2,9 yanlış kalıyor; bu, kapının kaybından (~2,1) büyük.
- Kapsamı genişletmek büyük kazanç vaat etmiyor: renk kusuru çıkınca liste dışı sözcüklerde hata %4,0, başabaş %3,5–3,8 [Ç].
- **Eylem, raporda:** "Check darboğazdır" yerine "uygun iddialar içinde darboğaz Check'tir; yanlış anmaların yaklaşık yarısı kapsam dışıdır". Halka tablosuna "kapsam" satırı ekle. **Gelecek iş:** COCO sınıflarıyla genişletilmiş liste.

**A3. "12,9 → 80,4" dikkat düzeltmesine mal ediliyor. Rapordaki bir iddiayı değiştirir.**
- Özet, artışı "correcting the attention maps" diye veriyor. Ama ilk değer hem ham haritayı hem kötü kutu kuralını içeriyor.
- Aynı 500 B görüntüsünde, **aynı kutu kuralıyla** ham harita %45,4, düzeltilmiş %71,9 (`results/look_e2.json`) [O]. Düzeltmenin payı yaklaşık 26 puan. Kalanı kutu sıralaması, başlık seçimi ve SAM.
- Aynı dosyada düzeltme yalnız kelimeden önceki adımlarla yapılınca %58,7. Harita bitmiş cümleden hesaplanıyor; "söylerken baktığı yer" sözü buna göre yumuşatılmalı.
- **Eylem, raporda:** "Dikkat düzeltmesi, kutu sıralaması ve başlık seçimi birlikte 12,9'dan 80,4'e; aynı sıralamayla ham harita 45,4."

**A4. Look'un yanlış kelimedeki üstünlüğü gerçek hatalarda görülmedi. Rapordaki bir iddiayı değiştirir.**
- Taslak rapor: sentetik takaslarda Look gerçek nesneyi %81,7, detektör kutusu %22,3 buluyor [O].
- Pilotun insan kutularıyla ilk ölçüm [H]: gerçekten yanlış adlandırılmış 16 nesnede Look'un ilk kutusu **6/16** [%18, 61], detektörün kutusu **5/16**; Look'un ilk üçü 11/16. Aday kutular 13/16'yı kapsıyor, yani koordinat hatası değil.
- Sınırlar: tek etiketleyici, 16 örnek, kartların çoğu S4'ün şüphelendiği iddialardan. Oran genellenmez, ama 81,7 aralığın dışında.
- Neden [Ç]: sentetik testte harita *doğru* kelimeden geliyor; gerçek hatada model zaten yanlış şeye bakıyor olabilir. Look kırpığının başka kırpığa üstünlüğünün oynaklığını da (eski uygulayıcıda dev 0,00, GIT +0,25) açıklar.
- **Eylem, raporda:** 81,7/22,3 cümlesinin yanına bu sayıyı koy ya da cümleyi çıkar.

**A5. "Kararı detektör verir" artık doğru değil. Raporda tanım düzeltmesi.**
- `docs/LCR.md` ve YOLCULUK §1: Check'te altyazıcı tutarlılığı yok [O]. Dondurulacak kapının ağırlıkları detektör payı 1,26, altyazıcının örnek payı 1,01 [H].
- Detektör tek başına kat dışı U +0,13 [−0,30, 0,53]; ikisi birlikte +0,50 [0,03, 0,93] (`cocofit_report`) [O]. Kazancın anlamlı hâle gelmesi altyazıcı sinyaline bağlı.
- **Eylem, raporda:** özet ve yöntem "ayrı bir detektör ile altyazıcının kendi tutarlılığı birlikte" demeli.

**A6. Sınıf eşikleri τ_c COCO'ya taşınmıyor. Rapordaki katkı cümlesini zayıflatır, sistemi değiştirmez.** [H]

| küme (yanlış iddia) | skor − τ (bugünkü) | aynı skor, τ'suz | fark [%95] |
|---|---|---|---|
| cocofit + dev (150) | 0,894 | 0,924 | +0,030 [0,015, 0,046] |
| GIT dev (74) | 0,901 | 0,929 | +0,027 [0,000, 0,050] |
| altı BLIP kümesi, n1/n2 dahil (666) | 0,922 | 0,944 | +0,022 [0,014, 0,029] |

- Değerler AUROC. Yön yedi kümenin yedisinde aynı; sınıf kümeli aralık da sıfırın üstünde (+0,030 [0,003, 0,051]).
- 21 sınıfta τ ile yanlış/doğru skorların orta noktası arasında sıra ilişkisi zayıf (0,26, p = 0,26).
- **Ama karar iyileşmiyor.** Aynı tarifle kurulan τ'suz kapının işaretlerinde U farkı: cocofit −0,09 [−0,31, 0,13], dev −0,35 [−0,70, 0,00], GIT 0,00 [−0,40, 0,40].
- **Eylem:** kapıya dokunma. **Raporda** "sınıfa özel eşik katkımızdır" yalnız Flickr8k vekil ölçümü için söylenmeli; COCO'da sıralamayı iyileştirmediği yazılmalı. Slayt 4'ün başlığı ("each class needs its own threshold") buna takılıyor.

**A7. 0,5 eşiğinin gerekçesi değişti, kendisi doğru kaldı. Bilmek yeter.** [H]
- 0,5, kesme için türetildi. Yeni uygulayıcıda şüphelenilen yanlış iddia ortalama +0,97, doğru iddia −0,44 getiriyor (cocofit). Kâğıt üzerinde eşik P(doğru) < 0,69 olurdu.
- Tek deneme, eski `re_look` metinleriyle: cocofit +0,07 [−0,20, 0,33], **dev −0,20 [−0,40, −0,05]**. Kazandırmıyor, 0,5 kalsın.
- **Eylem, raporda:** "0,5 ölçütün gereğidir" yerine "0,5 önceden sabitlendi".

**A8. "Kaçan hataların çoğu tür karıştırması" kabaca doğru, örnekleri dar.** [H]
- Hakemin "yok" dediği 35 kaçan hatanın 21'inde görüntüde aynı COCO üst sınıfından başka nesne var. Ama hayvan karışması yalnız 6.
- En kalabalık kaçan sınıf "table" (59'da 14); hakem bunların yalnız 4'ünde nesneye "yok" dedi.
- 3 örnekte doğru ad (bear, laptop) kelime listesinde olmadığı için rakip farkı sinyali onu göremezdi.
- **Eylem, raporda:** ayı→köpek örneğinin yanında dağılımı ver.

### B. Gözden kaçanlar
**B1. Pilotun etiketleri dondurulacak kapıyı destekliyor. Raporda yeni, ucuz insan kanıtı.** [H]
- Zeynep 101 kartta **bütün** isimleri etiketledi; şimdiye dek yalnız örneklenen iddialar puanlandı. Kartları isim dizisiyle taslaklara eşledim (78 kart tek eşleşti; saklı anahtar kullanılmadı, eşleme burada yok).

| uygun nesne iddiası | iddia (yanlış) | kapının işaretlediği y/d | AUROC |
|---|---|---|---|
| COCO'nun adlandırdığı | 37 (12) | **11/2** (%85 [58, 96]) | 0,950 |
| COCO dışı (çoğu giysi) | 68 (17) | 10/9 | 0,812 |

- Kapı COCO'da kuruldu, Flickr8k insan etiketini hiç görmedi. İkinci satır "COCO dışına dokunma" kararını destekliyor.
- Sınırlar: tek etiketleyici; örneklem S4'ün şüphelendiklerine ağırlıklı, bu yüzden yakalama oranı (11/12) genellenemez, **isabet** daha güvenilir. S4 eşikleri bu görüntülerin referanslarıyla uyduruldu.
- **Eylem, raporda:** bir cümle ve sınırlar. Yeni etiketleme gerekmez.

**B2. Rakip terimi insan etiketiyle doğrulandı.** [H] REVIEW 1 cocofit'te yeniden sınanmasını istemişti; kayıtlı sonuç bulamadım. Terim olmadan AUROC cocofit+dev'de −0,015 [−0,026, −0,006], altı BLIP kümesinde −0,012 [−0,019, −0,007]; yön yedi kümede de aynı. **Eylem, raporda:** S4'ün COCO'ya taşınan parçası diye yaz.

**B3. n1/n2 taslakları final kapısı için hiç kullanılmadı.** [H] Başabaş deneyi yalnız S-s4 ile yapıldı. Aynı görüntülerde kat dışı, dondurulacak kapı:

| taslak | π | yakalama / yanlış alarm | isabet | başabaş π* | işaretlerin U'su |
|---|---|---|---|---|---|
| cocofit ışın | %5,4 | 0,35 / %1,2 | 32/51 | %3,3 | +0,43 |
| dev ışın | %5,4 | 0,41 / %0,7 | 24/31 | %1,6 | +0,85 |
| GIT dev | %6,2 | 0,41 / %1,4 | 30/46 | %3,4 | +0,70 |
| cocofit n1 | %8,9 | 0,51 / %1,3 | 71/89 | %2,4 | +1,77 |
| cocofit n2 | %11,5 | 0,65 / %2,5 | 110/142 | %3,7 | +2,50 |

- Kazanç π ile artıyor, çünkü yakalama da artıyor. Bunlar **işaretlerin** değeri; n1/n2 için yeniden yazılmış cümle yok.
- **Eylem, raporda:** başabaş şekline final kapısının noktalarını ekle, "yalnız işaret" notuyla. GPU gerekmez.

**B4. Check v3 cevabı 14 Kasım'da vermişti.** [O] "Örneklerde geçme payı" orada en güçlü sinyaldi (katsayı +1,05; tek başına AUROC ~0,84, vekil). İlke gereği bırakıldı, 23 Aralık'ta geri geldi. Ders: ilkeyle elenen bileşen "ölçülmedi" diye listede kalmalı.

### C. Eldeki sonuçların söyledikleri
**C1. Ayırma gücü artışı karara dönüşmüyor.** Üç bağımsız örnek: SigLIP (0,933 → 0,948, U artmadı) [O], τ'suz skor (A6) [H], OWLv2-large (+0,007, aynı bütçede 53'e 53) [O]. Yanlış iddia az olduğu için U'yu eşik civarındaki birkaç iddia belirliyor. **Raporda** tek cümlelik yöntem dersi; **gelecek iş** AUROC ile değil sabit bütçede isabetle seçmek.

**C2. Tek kural eski kararları açıklıyor:** bir sözcük grubuna ancak hata oranı başabaşın üstündeyse dokun. Kişi (%1,6–1,9) ve zemin (yargılanan 37 iddiada 0 yanlış [O]) altında; uygun nesneler (%5,4) üstünde; liste dışı COCO sözcükleri (%4,0) sınırda. **Raporda** başabaş sonucunun yanına.

**C3. "Hatalar Flickr8k alışkanlığından" hipotezi tutmadı.** [H] Sınıfın hata oranı ile Flickr/COCO sıklık oranı arasında ilişki yok (−0,02, p = 0,92). Yalnız "dog" uyuyor: şüphelenilen 14 "dog"un 14'ü yanlış ve cocofit'teki U'nun +0,33'ü buradan. "dog" çıkınca cocofit +0,50, dev +0,75, GIT +1,40. **Raporda** cocofit kazancının beşte ikisinin tek sınıftan geldiği yazılabilir.

**C4. Flickr8k test'i B0 taslaklarıyla kesin sonuç veremez.** [H] Kapı B yarısının 3.000 görüntüsünde 46 iddiadan şüpheleniyor: 1.000 görüntüde ~15 şüphe, yaklaşık 8 değişen cümle. REVIEW 2–3 bunu "maruziyetten uzak en iyi kanıt" diye öneriyordu; yönü gösterebilir, aralığı daraltamaz. **Raporda** baştan betimsel de; B0 ve GIT'i ayrı ver.

**C5. Gelecek iş, öncelik sırasıyla [Ç]:** (1) COCO sınıflarıyla genişletilmiş kelime listesi; (2) hata oranı yüksek altyazıcılarda aynı kapı; (3) gerçek hatalarda insan kutulu Look ölçümü, en az 100 yanlış adlandırma; (4) CEM+'ı kullanıcının işaretlediği kelimeyle kullanmak (kusursuz kapıda 82/91 onarım [O]).

## 3. Final testi için yazılı öngörüler (COCO test, 5.000 görüntü)
**Yöntem.** cocofit (kat dışı) + dev = 5.000 görülmüş görüntü; iki düzeyli yeniden örnekleme (ana kitle belirsizliği + yeni 5.000 görüntü). Dev defalarca okunduğu için merkez, yararlı düzenlemelerin %15'i kaybolmuş varsayılarak çekildi. Aralıklar yaklaşık %95; olasılıklar yargı içerir.

| # | nicelik | merkez | aralık | çürütür |
|---|---|---|---|---|
| 1 | U, birincil | +0,65 | +0,2 … +1,2 | aralık dışı |
| 2 | U'nun %95 aralığı > 0 | olasılık 0,85 | – | – |
| 3 | uygun iddialarda π | %5,4 | %4,3 – 6,5 | aralık dışı |
| 4 | şüphelenilen görüntü | 80 | 57 – 106 | aralık dışı |
| 5 | şüphelerin yanlış çıkma payı | %71 | %58 – 82 | %55'in altı: kapı taşınmadı |
| 6 | değişen cümle | 38 | 23 – 57 | aralık dışı |
| 7 | çıkan y / d | 31 / 9 | 16–50 / 2–18 | çıkan doğru ≥ çıkan yanlış |
| 8 | giren y / d | 2 / 14 | 0–8 / 5–27 | giren yanlış > 10 |
| 9 | taslak CHAIR_i | 4,1 | 3,5 – 4,8 | aralık dışı |
| 10 | CHAIR_i farkı | −0,42 | −0,70 … −0,20 | sıfırı içeren aralık |
| 11 | göreli CHAIR_i düşüşü | %10 | %5 – 16 | – |
| 12 | H1b nokta ölçütü (≥ %10): birincil / CEM+ | olasılık 0,5 / 0,9 | – | – |
| 13 | U: CEM+ − birincil | −0,15 | −0,6 … +0,3 | CEM+ anlamlı biçimde önde |
| 14 | U: yalnız kesme | +0,14 | −0,1 … +0,4 | kesme ≥ birincil |
| 15 | U: Look kırpığı − başka kırpık | +0,15 | −0,2 … +0,5 | anlamlı çıkarsa (olasılık ~0,25) A4'ün yorumu zayıflar |
| 16 | CIDEr farkı | +0,001 | ±0,004 | −0,01'den kötü |
| 17 | şüphelenilen "dog" | 14 | 6 – 24, en az %80'i yanlış | %60'ın altı |
| 18 | yanlış anmalarda uygun olanların payı | %52 | %45 – 59 | aralık dışı: A2 örnekleme kazası |

**Flickr8k test, B0 (1.000 görüntü):** 15 şüphe (7–25), 8 değişen cümle (3–15), hakemde iyi > kötü ama aralık sıfırı içerir.
Satır 1–2, REVIEW 3'ün öngörüsüyle (+0,6; 0,74) uyumlu, biraz daha iyimser. Satır 15'in dayanağı zayıf: aynı ön ekle `@ctrl` hiçbir geliştirme kümesinde yok.

## 4. Denetlenip sağlam bulunanlar
- Birincil, CEM+ ve kesme satırları üç kümede birebir çıktı (U +0,83 / +0,85 / +1,40; 22/7, 13/2, 29/11). `gate_clean.json` yeniden kurulunca aynı. [H]
- Bilinen S4 kalibrasyon hatası ("dirt bike" → bisiklet, τ −2,97 yerine −2,43): üç kümedeki 60 bisiklet iddiasında karar değişikliği 0. [H]
- Referans vekilini bırakmak doğruydu: pilotta referansın andığı 83 iddianın 1'i, anmadığı 61'in 29'u yanlış. [H]
- "table" etiket gürültüsü birincil sonucu taşımıyor: masasız U +0,77 / +0,90 / +1,05. [H]
- Tek iddia kuralı, kişi ve zemin kapsam dışılığı: §1. A ve B yarılarının ayrıklığını, Look geometrisini ve zaman adımını önceki incelemeler doğrulamış; yeniden denetlemedim. [O]

## 5. Doğrulanmamış kuşkular
- İnce ayarlı BLIP, COCO için alan dışı bir taslak yazarı. İnce ayarsız BLIP'in COCO hata oranı ölçülmedi; kazancın bir kısmı kendi ince ayarımızın hatasını onarmak olabilir ("dog" dışında kanıt yok).
- `share` GIT taslaklarında da BLIP örneklerinden geliyor; GIT'te isabetin düşük olması (30/46) bundan olabilir.
- Birincilin eklediği doğru nesneler (10, 6, 15) belirgin arka plan nesneleri olabilir. Hakem bunu ayrıca sormadı.
- Pilotta 47 yanlışın 10 kadarı kişi adı (man/boy). Sistem bunlara tasarım gereği dokunmuyor; okur sorabilir.

## 6. Yapılacaklar
**Dondurmadan önce (yalnız protokol metni, kod yok):**
> H1b (ilerleme raporu): birincil sistemin B0'a göre göreli CHAIR_i düşüşü, nokta tahmini ve %95 aralığıyla raporlanır; ≥ %10 ise "tuttu", değilse "tutmadı" yazılır. B0+ COCO'da koşulmadığı için "B0+'a göre" kısmı sınanmadı. CEM+ satırının %10'u geçmesi H1b'yi birincil sistem için tutmuş saymaz. H1 ve H3 sınanmadı. H2, H4, H5 ve H6'nın hangi sayıyla okunacağı, ya da sınanmadığı, tek tek yazılır.
> Betimsel ek satırlar: "orange" rengi çıkarılmış CHAIR_i; uygun, liste dışı ve kişi yanlış anma sayıları.

**Raporda:** A2–A6 ve A8'deki cümle düzeltmeleri; B1 ve B2'nin birer cümlesi; B3 noktaları; C1 ve C2.
**Yapılmayacak:** τ'yu atmak, eşiği 0,69'a çekmek, kelime listesini şimdi genişletmek. İlk ikisi sınandı ve kazandırmadı; üçüncüsü yeni kalibrasyon ister.
