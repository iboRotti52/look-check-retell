# Eylem ve sayı yanlışını sistem nasıl bilebilir? (24 Aralık 2026, gece)
Beklentiler hesaplardan önce: `BEKLENTI.md`. Sınav etiketleri tek okuyuculu **yapay zekâ okuması**dır, insan etiketi değildir; altyazının kaynağı (beam/n1) gizliydi, insan cümlelerine ve kutulara bakılmadı.

## Sınav (`exam.json`; label.py)
200 rastgele cocofit görüntüsü (100 beam son cümle, 100 n1; 120'lik sayımla kesişmez), 474 iddia:
| | doğru | yanlış | belirsiz | beam'de yanlış cümle |
|---|---|---|---|---|
| eylem | 114 | 29 | 9 | 10/100 |
| yer/ilişki | 40 | 5 | 9 | 1/100 |
| sayı | 231 | 30 | 7 | 11/100 |

## 1. Öğretmenin gürültüsü (insan cümleleri)
- **Eylem:** doğru fiili insanların yalnız %38'i söylüyor; yanlış fiili %9'u. "Hiç kimse söylemedi" işareti 20 yanlış / 20 doğru yakalıyor: **sessizlik kanıt değil.** AUROC 0,80 [0,70; 0,88]. 3.000 beam cümlesinde fiillerimizin %23'ünü hiçbir insan söylemiyor.
- **Asıl kanıt rakip fiil:** "bizimkini kimse söylemiyor VE en az üç kişi onu dışlayan bir fiil söylüyor" → **13 yanlış / 3 doğru**. (Rakip grupları sınavı gördükten sonra yazıldı.)
- Yanlış eylemlerin 9/29'unda fiili (ya da yakınını) bir insan başka anlamda söylüyor ("looking at the camera"; aslında bilgisayara). Kelime sorusu bunları göremez; cümle sorusu gerekir.
- **Sayı:** insanlarla uyuşma AUROC 0,93 [0,87; 0,98]. İnsan kutularıyla ham sayım: sayılarımızın %20'si uyuşmuyor ("a" %16, "two" %43, "three" %61; alan ≥ en büyüğün 0,2'si), ama sınavda uyuşmayan 54'ün yalnız 25'i gerçekten yanlış. Gürültü "a man" + arkadaki kalabalık.
- Yanlışlık kelimeye göre çok farklı: "a" 11/181 (%6), **"two" 12/33 (%36)**.

## 2. Bugün saklı olanlar ne biliyor?
| işaret | eylem AUROC | sayı AUROC |
|---|---|---|
| beş insan (sınır) | 0,80 | 0,93 |
| altyazıcının öbür iki cümlesi | 0,64 | 0,67 |
| 50 kendi cümlesi | 15 iddia, 2 yanlış: ölçülemez | – |
| 80 nesneden fiil (kayak/snowboard tutarlılığı) | 0,69 [0,56; 0,81] | – |
| **gözün kutuları + küçük model** (öğretmen: insanların sayı kelimesi; kat dışı) | – | **0,92 [0,88; 0,96]** |

## 3. Sayı: kutular görmeye yetiyor, düzeltmeye ancak tek yönde
- Her yöne düzeltme (başka sayı ≥ 3 kat olası): kör okuma 60 cümlede **22 iyi / 26 kötü / 12 eşit**, CIDEr farkı 0'ı içeriyor. **Bırakıldı.**
- Neden: kutu varlığın kanıtıdır, eksik kutu yokluğun kanıtı değildir ("two dogs → a dog" bozuyor). "a man" ise başka insanlar varken de yanlış olmaz (1 → çok: 0 iyi / 5 kötü).
- **Yalnız yukarı** (önceden yazılan ölçüt ≥ 3:1), 46 düzeltme: 32 iyi / 10 kötü / 4 eşit. Ama bazı resimleri sınavda görmüştüm; onlar ve yinelenen resimler çıkınca **23 / 9 / 4: ölçüt tutmuyor** (up_clean.py). Kalan kazanç "two"da: temiz **15 / 2 / 1** (beam 5 / 2, n1 10 / 0). "three → several" 8 / 7 / 3: konmasın. "Yalnız two" sonradan seçilen alt gruptur; iki kötü örnek de "two tennis players" (hakemi saymış).
- Beam'de "two" düzeltmesi 3.000 cümlede 30 (K=3) – 60 (K=1): cümlelerin **%1–2'si**. Sayı kusurlarının (~%11) küçük bölümü. Sınavda K=1: 12 yanlış "two"nun 7'si, 1 doğru.

## 4. Eylem: ne öğretilmeli? (donmuş BLIP özelliği, 2.169 görüntü, doğrusal deneme; verbs.py)
| soru | AUROC (125 eylem, 22 yanlış) | en az inanılan 15'te yanlış |
|---|---|---|
| a. söylenir mi (her sessizlik olumsuz; bu geceki gözün sorusu) | 0,72 [0,61; 0,83] | 5 |
| c. kendisi ya da yakını söylenir mi | 0,76 | – |
| **d. onu dışlayanlara karşı (sessizlik sayılmaz)** | **0,81 [0,70; 0,90]** | **9** |
d − a (dört ayarın ortalaması) +0,10 [0,00; 0,18]: yön her ayarda aynı, aralık sınırda (ilk ayar ızgarasında alt uç −0,003). Yalnız **okurken** rakibe bölmek a'ya çok az katıyor (0,73); fark **eğitimdeki olumsuzdan** geliyor.

## Öneri
1. **Kelime gözüne ikinci tür çıktı:** `?fiil` = fiili (ya da yakınını) söyleyenler / (onlar + dışlayan fiili söyleyenler); ağırlık = ikisinden birini söyleyenlerin payı; herkes susuyorsa ağırlık 0. Kelime çıktıları aynen kalır. Hazır: `rivaleye.py train|apply` (wordeye.py'nin aynı eğitimi, tek koşu; test_rivaleye.py geçiyor). Maliyet: tagger kayıtlarındaki 57 görüntü/s ile iki tur yaklaşık 46 dk A100; ayrı koşulursa ek, wordeye yerine koşulursa ek yok.
2. **Olumsuzlar:** insanların gerçekten söylediği rakip fiil. "Söylenmedi" olumsuz değil; rastgele fiil de değil (kolay olur).
3. **Düzeltme kuralı:** fiile yalnız `?fiil` düşükse VE belirli bir rakip yüksekse dokun; yerine o rakibi içeren, nesnelerine inanılan kendi cümlelerinden birini koy. Eşik insan cümleleri üzerinde değil, **altyazıcının kendi iddiaları** üzerinde ayarlanır (sayıda söylenen sayıyı girdiye katmak düzeltmeyi zararlıdan nötre çekti: insan uyuşması 0,54→0,41 iken 0,48→0,53).
4. **Sayı:** aday kural yalnız "two" → "three/several" (number.py), ikinci göz gerekmez; küçük kazanç, sisteme girmeden önce taze kör hakem ister (beam'de temiz örnek yalnız 7).
5. **Protokoldeki eşik:** "şüphe kuralı ancak AUROC ≥ 0,85" bu sınavda beş insanın kendisinden (0,79–0,81) yüksek. Göz gelmeden değiştirilmeli; önerim: en az inanılan 15 eylemde ≥ 10 yanlış.
6. Göz gelince: `read_words.py` (kelime gözü) ya da `read_words.py rival`; sahte gözle sınandı.

## Yanlış olabilecekler
- 22–29 yanlış eylem az; aralıklar geniş. Tek okuyucu, tek geçiş; "belirsiz"ler dışarıda. Yarısı n1: beam'de yanlış oranı daha düşük, isabet de düşer.
- Yakın/rakip fiil listeleri elle yazıldı ve sınavı gördükten sonra: d'nin üstünlüğü bir miktar şişkin olabilir. Taze sınav yok.
- Eylem için düzeltilmiş cümle henüz yazılmadı: kazanç ölçülmedi, yalnız tanıma ölçüldü. Yanlış 29 eylemin 10'unda insanların en çok söylediği rakip, doğru sözcükle aynı.
- Yanlış cümle kurup doğru/yanlış öğretmek denenmedi; kelime sorusunun göremediği 9/29 için sıradaki aday odur.
