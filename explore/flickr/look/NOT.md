# Look "hangisi" sorusunda vazgeçilmez mi? Renk ve giysi (25 Aralık 2026; seçim B, kontrol Flickr8k validation; test açılmadı)
Beklentiler ve bırakma kuralları hesaptan önce: `BEKLENTI.md`; ek adımların beklentisi de kendi sonucundan önce yazıldı, son sinyal (sıçrama) resimleri gördükten sonra denendi. "Okuma" = yapay zekâ, insan etiketi değil. "Yanlış renk" = insan cümleleriyle uyuşmuyor, zayıf vekil.

## Cevap
**Hayır. Renk ve giyside de yalnız Look'un karar verebildiği bir kelime bulamadım; Look için onarım adımı kurmadım, kurulmasın.**
Look gerçekten bir şey biliyor: rengi başka bir kişininkiyle değiştirince, OWL'a dayalı bütün okuyucular yazı-tura atarken Look ayırıyor (0,73'e en çok 0,55). Ama yer bilmeyen iki rakip aynı işi daha iyi yapıyor: altyazıcının kendi olasılığı 0,78, bütün resmi bütün cümleyle karşılaştıran BLIP-ITM 0,81. Look bunlara bir şey katmıyor (−0,001). Taslakların gerçek renk hatalarında ise detektörden iyi değil.

## Sayım (`count.json`, `read_blind.json`)
| B, 3.000 taslak | |
|---|---|
| renk söyleyen taslak | 1.618 (%54) |
| renkli giysi ya da köpek söyleyen taslak | 1.366; 1.609 söz |
| insan cümlelerinde rengi olan söz | 1.083; **58'i yanlış (%5,4)**; validation 335'te 18 |
| birden çok taşıyıcı olan söz | 597 (%37): 441 giysi, 156 köpek |

Beklentim %10–15'ti; renk hatası daha seyrek. Çok kişili resimlerden rastgele 160 giysi sözünü Astra kör okudu: 144 doğru, 11 "bu renk başka kişide", 3 "giysi yok", 0 "renk hiçbir yerde yok", 2 belirsiz. **Çok kişili resimde renk hatası neredeyse hep karıştırma.** Resimlere ben de baktım: 7 söz (6 cümle) açık karıştırma. Oranlarsam 3.000 taslakta ~19 söz [8; 39], cümlelerin **~%0,6'sı**; Astra'nın 11'iyle ~30 [15; 53], %1.

## Ölçümler
**1. Look hangisi olduğunu biliyor mu?** (insan cümlesi, insan kutusu, aynı türden en az bir başka kutu; `which_B.json`, `which_validation.json`)
| doğru kutu | Look, isimde | Look, renkte | detektör "shirt" | detektör "red shirt" |
|---|---|---|---|---|
| B (530 söz, 178 resim) | 0,75 | 0,54 | 0,54 | 0,75 |
| validation (151 söz, 55 resim) | 0,77 | 0,54 | 0,44 | 0,74 |

Look − detektör("shirt") +0,21 [0,15; 0,27]. Ama isim adımı rengi zaten okumuş durumda; detektöre de renk söylenince fark kalmıyor (+0,01 [−0,04; 0,06]).

**2. Renk başka nesneninkiyle değiştirilirse** (AUROC doğru/değişmiş; `swap_*.json`, `rivals_*.json`)
| | B (354 çift, 110 resim) | validation (107 çift) |
|---|---|---|
| Look, renk adımı | 0,725 | 0,694 |
| Look, renksiz cümlede isim adımı | 0,733 | 0,716 |
| Look, değişmiş cümlede isim adımı | 0,586 | 0,493 |
| detektör "shirt" / "red shirt" / en büyük / bütün resim (OWL) | 0,55 / 0,53 / 0,54 / 0,55 | 0,53 / 0,53 / 0,57 / 0,55 |
| **altyazıcının renk olasılığı (yersiz)** | **0,784** | 0,761 |
| **BLIP-ITM (yersiz)** | **0,811** | **0,844** |
| insan kutusunda aynı okuyucu | 0,930 | 0,932 |

Look − ITM: B −0,08 [−0,13; −0,03], validation −0,13 [−0,23; −0,04]. Yalnız giyside validation'da Look 0,61 [0,49; 0,76].
Look eklenince (B'de öğrenildi, validation'da ölçüldü; `adds.json`): 0,844 → 0,843, kazanç −0,001 [−0,019; 0,017].

**3. Taslakların kendi renk hataları** (vekil; `swap_*.json`, `rivals_*.json`)
| | B (58 yanlış) | validation (18 yanlış) |
|---|---|---|
| Look, renk adımı | 0,608 | 0,665 |
| detektör "shirt" | 0,649 | 0,677 |
| en büyük aday kutu | 0,649 | 0,742 |
| altyazıcının olasılığı | 0,622 | 0,724 |
| ITM | 0,507 | 0,518 |

Look − detektör −0,04 [−0,12; 0,04]. Kör okunan 14 hatada Look 0,40, detektör 0,64. Look'un yersiz ikiliye katkısı −0,001 [−0,05; 0,04].

**4. Kişi ile giysi aynı yerde mi?** (`binding.json`) Look 0,63 [0,48; 0,77], detektör 0,54; şartım 0,70'ti → bırakıldı, işaretlenen 40 taslak okutulmadı.
**5. Dikkat renkten isme geçerken sıçrıyor mu?** (sonradan düşünüldü; `jump.json`) değişmiş renkte 0,69, taslaklarda B 0,59 / validation 0,49 → bırakıldı.

**Neden değişmiş renkte olan taslakta olmuyor?** Yedi açık karıştırmaya kutularla baktım. Üçünde renk adımındaki dikkat doğru kişide, kelime yanlış (Look yakalayabilirdi); üçünde dikkat gerçekten o renkteki giyside, yanlış olan kişi (Look yakalayamaz); biri belirsiz. Yedi örnek; açıklama değil, ipucu.

## Ne yapılsın
1. **Sisteme bir şey eklenmesin**, GPU işi yok. Renk hatası için de Retell adımı önermiyorum: hedef cümlelerin ~%0,6–1'i ve elimizdeki en iyi işaret bile zayıf.
2. Look raporda **açıklama ve ölçüm** olsun: kelime → yer → Check'in inancı; yerin doğruluğu insan kutularıyla ölçülmüş.
3. "Look olmadan karar verilemez" cümlesi **yazılmasın**; değişmiş renk deneyinde bile yanlış.

> "We also looked for words whose place should be indispensable: the colour of one particular garment or dog. When we exchanged a colour with that of another object in the same picture, the attended place exposed the exchange (AUROC 0.69 on validation), while the detector readings stayed near chance (0.53–0.57). But two rivals that use no explicit place did at least as well (the captioner's own probability 0.76, an image–text matcher 0.84), and adding Look to them gained nothing. On the drafts' own colour errors Look was no better than the detector. In our system Look therefore explains where a word came from; it does not decide whether the word is true."

## Yanlış olabilecekler
- İlk koşuda isim adımı 0,896 vermişti; **hatalıydı**: değişmiş cümle için doğru cümlenin haritasını kullanmıştım. Düzeltince 0,586. O blok betikten ve JSON'dan silindi.
- Renk okuyucusu OWL gömmesi. İnsan kutusunda 0,93, ama Look'un kutusu çoğu kez bütün kişi ya da küçük bir parça: renk adımında doğru giysi kutusu yalnız 0,31. Daha iyi kutu Look'u yükseltebilir; hata sayısı artmaz.
- Doğal hata az: 58 / 18 / 14. "Look daha iyi değil" sağlam, "Look daha kötü" değil.
- Altyazıcının olasılığı da içeride dikkati kullanıyor; "yersiz" = yer dışarı verilmeden.
- 7 açık karıştırmayı seçerken Astra'nın işaretlerini görüyordum; onun "doğru" dediği 144'e bakmadım.
- F30k yalnız cümlede geçen giysileri kutuluyor; "aynı türden başka kutu" gerçek aday sayısından az.
- Giysi adının kendisi ("dress" / "shirt") ayrıca sınanmadı; okumada 160'ta 3 hata.

## Betikler (sırayla)
`count.py` → `read_make.py`, `read.sh 160` → `maps.py` → `which.py B|validation` → `maps.py second` → `swap.py`, `rivals.py`, `adds.py`, `binding.py`, `jump.py`. Haritalar `tmp/` içinde (git dışı).
