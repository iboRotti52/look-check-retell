# Look'un kendine özgü bir işi var mı? (24 Aralık gecesi, cocofit0-2; dev ve test okunmadı)
Beklentiler hesaptan önce: BEKLENTI.md. Sayılar bu klasördeki betiklerden. "Okuma" = yapay zekâ okuması, insan etiketi değil.

## Cevap
**Sistemi iyileştirecek, yalnız Look'un yapabileceği bir iş bulamadım.** Look'un bildiği tek özel şey şu: *yanlış bir kelime söylenirken gerçekte neye bakılıyordu.*
Bunu detektörden belirgin biçimde iyi biliyor. Ama bütün görüntüye bakan göz, yer bilmeden aynı bilgiyi eşit ya da daha iyi veriyor; bilgi cümleyi de iyileştirmiyor.

## Adaylar
| aday | sonuç | karar |
|---|---|---|
| **a. Gönderim** ("X'e binen adam" hangisi; en az 2 kişi kutusu) | 127 söz: Look %73, en büyük kişi %83, detektör %63. Belirleyici 22 sözde (adam en büyük kişi değil) Look %32, şans %35 | **hayır** |
| a2. Hata sayımındaki 34 eylem/sayı/nitelik hatasından kaçı "hangisi" sorusu | 2 (#25 frizbiyi tutan öbür köpek, #118 ikinci adamın gömleği); sayı hataları "kaç tane" sorusu | **hayır** |
| **b. Yanlış ad / uydurma ayrımı** | Ayrım gerçek: yanlış kelimelerin %37'si (ışın; n1 %29, n2 %31) aynı türden başka bir insan kutusunun üstünde. Yeniden yazma − kesme farkı, kelime bir şeyin üstündeyken +48 [27; 68] puan daha büyük. Ama kesme hiçbir türde kazanmıyor; yeniden yazma − havuz farkı türe bağlı değil (+6 [−14; 27]) | bilgi var, **karar değişmiyor** |
| **c. Erken uyarı** | AUROC: göz 0,9944; göz + dikkat 0,9943 (−0,0001 [−0,0003; 0,0002]); yalnız dikkat 0,65 | **hayır** |
| **d. Kapsam** (söylenmemiş nesne, en az 3 insan söylüyor) | göz + kutu boyu 0,844 → Look ile 0,849 (+0,005 [0,002; 0,008]) | aralık 0'ı dışlıyor ama **işe yaramayacak kadar küçük** |
| **e. Kelime görüntüde var, Look başka şeyin üstünde** (göz yapısı gereği kör) | aşağıda | **var ama çok seyrek** |
| h. İki kelime aynı yerde | gözün kaçırdığı yanlışlarda %6–12, doğrularda %2–3,5; ama üç kaynakta 10 yanlışa 224 doğru kelime | **hayır** |
| i. Renk ("a red car": kırmızı olan o mu; 1.032 renkli isim, 84 yanlış, insan cümlelerine göre) | piksel AUROC: Look 0,59, detektör yeri 0,64, bütün görüntü 0,62 | **hayır** |

## e: göze yapısı gereği görünmeyen hata
Işında doğru sayılan 2.757 kelimeden 44'ünde Look'un ilk kutusu başka bir insan kutusunun üstünde; 44'üne de baktım.
**6'sı açık hata:** iki koyuna "two dogs" (köpek ayrıca var), eşeğe "dog" (sırtında köpek), dizüstüne "book", sandalyelere "bench", ineğe "horse", kaza "sheep". 4'ü hafif (kamyonete "car", vazoya "cup").
Look'un hiçbir şeyin üstünde olmadığı 61 kelimeden rastgele 20'sine baktım: kelimesi yanlış olan 0.
Yani 3.000 cümlede 6–10; CHAIR'in yanlış saydığı 112 kelimenin %5–9'u, bütün cümlelerin %0,2–0,3'ü. Bırakma ölçütüm %10'du.
**Otomatik bulunamıyor:** "Look'un yerinde başka ad açık önde" kuralı ışında 50 işaret verdi. Aynı türden 21'ine baktım: 3 açık, 2–3 hafif hata (isabet ≤ %29; şartım %50'ydi). Farklı türden 29 işaretin çoğu binici/masa gibi komşu nesneler. U ve CHAIR bu hatayı zaten görmez.

## j–l: "kelime neyi kastediyordu?" (Look'un en güçlü adayı)
- **Kör okuma** (36 yanlış kelime, adlar görülmeden): 23'ü hiçbir COCO nesnesini kastetmiyor (uydurma). Kalan 13'te doğru ad: **Look 10, detektör yeri 3**, yersiz göz 9, başka yer 2. Look − detektör +0,54 [0,15; 0,85]; Look − göz +0,08 [−0,15; 0,31].
- İnsan cümleleriyle (124 kelime): Look %86, detektör yeri %71, **yersiz gözün en inandığı kardeş nesne %98**. İki ya da daha çok kardeş nesne varken bile (25 kelime) göz %92, Look %76.
- Eski "Look detektörden iyi adlandırır" bulgusu doğru; ama asıl rakip bütün görüntü gözüydü ve onunla hiç kıyaslanmamıştı.
- **Seçimde kullanınca** (50 cümleden, Look'un yerindeki adı söyleyen): U +1,04 [0,77; 1,32]. **Aldatıcı:** rastgele yerden ad bile +0,55 veriyor, göz +1,70; hepsi fazladan nesne saymaktan. CIDEr artmıyor (Look −0,007, göz −0,039 [−0,076; −0,006]). Kör okumada (36 resim) Look − bugünkü seçim **−0,08 [−0,61; 0,44]** (12 iyi / 15 kötü), Look − göz −0,14 [−0,33; 0,03].
  Uyarı: bundan sonra U'yu "daha çok nesne söyleyen cümleyi seç" yoluyla artıran her fikirde aynı tuzak var.

## m: yeniden yazma Look'un yerini istiyor mu?
Saklı sonuç (725 düzeltme, üç kaynak): sistem − "rastgele başka yer" U **+0,30 [0,10; 0,52]** (dev'deki +0,25 [0,00; 0,50] ile aynı). Bu "Look gerekli" demek değil; asıl rakipleri yazdırdım (BLIP, Mac'te).
İlk 348 düzeltme (sıra resim numarasına göre; Mac başka işlerle dolu olduğu için süreyle kestim, sonuca göre değil; 191'de bir ara bakış yaptım). Saklı `re_look` ilk 8'de birebir yeniden çıktı:
| Look − rakip | yalnız yeniden yazma (cümle başına U puanı) | bütün sistem (100 cümlede U, bu yarı için) |
|---|---|---|
| bölge gözünün o kelime için kutusu | −0,3 [−8,2; 7,5] | −0,03 [−0,18; 0,11] |
| hiç yakınlaşmamak | +5,5 [−2,3; 13,4] | +0,07 [−0,12; 0,24] |
| rastgele başka yer | +9,2 [2,0; 16,6] | +0,18 [0,02; 0,34] |

**Okuma:** rastgele yer zarar veriyor; Look'un yeri detektör yerinden ayırt edilemiyor, hiç yakınlaşmamaktan da kesin iyi değil. Kalan 375: `place_rivals.py write` (kaldığı yerden sürer; boş Mac'te ~8 dk).

## Yanlış olabilecekler
- Look = seçilmiş dikkat başları → detektör önerisi. Küçük kişilerde kutu çoğu kez sahnenin bütünü (20 örneğin yarısından çoğu); gönderim sorusunda Look'u bu da zayıflatıyor olabilir. Ham harita saklı değil.
- a'nın gerçeği vekil: "nesneye dokunan kişi". Belirleyici örnek yalnız 22 söz (14 resim), n1/n2 cümlelerinin bir kısmı bozuk.
- j–l'de şüpheli kelimelerin bir kısmının saklı Look kaydı yok; onlar bütün kollarda aynı cümleyi alıyor.
- Doğru ad ölçüsünde "iki insan söylüyor" göze yarar; bu yüzden kör okuma eklendi, o da küçük (13).
- Okumaların hepsi tek yapay zekâ okuyucu.

## Rapor cümlesi (İngilizce)
> "We looked for a job that only the captioner's attention could do. Its map does tell what a wrong word was about: in a small blind reading it named the intended object in 10 of 13 cases, against 3 of 13 for the detector's own box. But a whole-image classifier that knows no place did as well (9 of 13), attention added nothing to error detection (AUROC 0.994 with and without it), and rewriting at the attended place was indistinguishable from rewriting at the detector's box. As our proposal said we would, we report this as a negative result: in our system Look explains where a claim came from, while the gains come from Check and from re-selection."

## Öneri
Sisteme Look için adım **eklenmesin**. Look kayıtta açıklama olarak kalsın (kelime → yer → Check'in inancı). Final kontrollerine en ucuz ek: "yakınlaşmadan yeniden yaz" (`re_full`) satırı; Look'un payını rastgele yerden daha dürüst ölçer.
