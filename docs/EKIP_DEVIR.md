# Ekip notu: nerede kaldık, kim neye bakabilir (27 Aralık 2026)

**Teslim: 31 Aralık 2026.** Rapor (IEEE, en çok 5 sayfa) + video (en çok 10 dakika, beşimiz de konuşuyoruz, gerçek demo). Hedefimiz 30'unda yüklemek.

## Bir paragrafta proje
Altyazı modelimiz (BLIP, Flickr8k) bir cümle yazar. **Look:** cümledeki her nesne, kişi, eylem, sayı ve renk kelimesinin fotoğrafın neresinden geldiğini modelin kendi dikkatinden bulur. **Check:** hiç eğitmediğimiz dış bir model (Qwen3-VL-8B) o yere bakar: "bu kelime burada doğru mu?" **Retell:** değilse kendi modelimiz kelimeyi çıkarır, doğrusuyla değiştirir ya da cümleyi oradan yeniden yazar. Yeni cümle bir kez daha okunur; Check inanmazsa taslak kalır. Önerimizdeki sıra bu.

Raporda iki de kıyas sürümü var: **yalnız nesneler** (önerideki ilk kapsam; kişi, eylem, sayı ve renk sorulmaz) ve **önce bütün cümle** (Check cümlenin tamamına bakar, Look yalnız şüpheli kelimede çalışır).

## Durum
| İş | Durum |
|---|---|
| Sistem | Bitti ve donduruldu (`results/retell_frozen.json`, `results/v2_frozen.json`, `results/v3_frozen.json`, `results/v3_objects_frozen.json`; ana sistem `v3`). **Bu dosyaların saydığı kodlara dokunmayın**, yoksa test geçersiz olur |
| Test | Bitti; bütün sürümler birlikte ve bir kez açıldı (`results/v3_exam.json`, `results/v3_exam_judge.json`) |
| Rapor | `report/final/main.tex`, ekle birlikte 5 sayfa, test sayılarıyla dolu (30 Aralık: Overleaf sürümü repoya alındı). Kırmızı yazılar onay bekliyor: Metin ve İbrahim B.'nin katkıları, ortak satır, yapay zekâ kullanımı |
| Slaytlar | 9 slayt, İngilizce konuşma notlu. Fotoğraf içerdiği için repoda yok, ayrıca paylaşılacak |
| Demo | `colab/DEMO.ipynb`: aç, hücreleri sırayla çalıştır. 30 Aralık'ta 2026'da çekilmiş 138 serbest lisanslı fotoğrafta denendi (L4'te fotoğraf başına 15–25 saniye). 22 GB'lık GPU ister (L4 ya da A100) |

| Test (tek açılış, 27 Aralık) | Taslak | **Ana sistem** | Önce bütün cümle | Yalnız nesneler | Etiketle eğitilen Check |
|---|---|---|---|---|---|
| Yanlış nesne kelimesi, 5.000 COCO fotoğrafı (%) | 3,59 | 2,03 | 2,07 | 2,20 | 1,35 |
| Net düzeltme (100 fotoğrafta) | 0,00 | 3,00 | 3,04 | 0,76 | 6,06 |
| CIDEr, Flickr8k testi | 1,017 | 1,044 | 1,048 | 1,031 | 1,036 |
| Hatalı cümle, 250 Flickr8k (%; yapay zekâ hakem) | 30 | 18 | 16 | 25 | 27 |

Kör yapay zekâ hakem, taslağa karşı (Flickr8k): **99 iyi, 8 kötü, 42 eşit**. Look'un yeri: yanlış kelimeyi ayırma gücü 0,893; başka yerle 0,794; yalnız fotoğrafla 0,917. Yani yer doğru, ama güçlü Check yanlış nesneyi onsuz da en az o kadar iyi fark ediyor.

## Kalan işler
| # | Ne? | Kim? | Ne zaman? |
|---|---|---|---|
| 1 | ~~Test sonuçları, tablolar, rapordaki sonuç cümleleri~~ bitti | İbrahim G. | 27 Aralık |
| 2 | Katkı cümlenizi kontrol edin ya da yazın (rapor eki). Metin ve İbrahim B. için yazılan taslağın onayı bekleniyor | **Herkes** | 27–28 Aralık |
| 3 | Kör değerlendirme sayfası: kişi başı 50 fotoğraf, yaklaşık 25 dakika. Sayfa hazır (ayrıca paylaşılacak): bilgisayarda aç, adını seç, bitince "Cevapları kopyala" deyip İbrahim G.'ye özelden gönder | İbrahim G., İbrahim B., Zeynep, Damla | 28 Aralık |
| 4 | ~~Demo için kendi çektiğiniz fotoğraflar~~ gerek kalmadı (`colab/demo_data/PHOTO_SOURCES.txt`); isteyen ekleyebilir | – | – |
| 5 | Sunumda kim neyi anlatacak? Öneri: `docs/SUNUM_PLANI.md` | **Herkes** | 28 Aralık |
| 6 | Raporun ekindeki yapay zekâ kullanımı paragrafını okuyup onaylamak (yazıldı, kırmızı) | **Herkes** | 30 Aralık |
| 7 | Raporu baştan sona okumak: anlamadığınız cümle varsa yazın | **Herkes** | 28–29 Aralık |
| 8 | Kendi bölümünü kaydetmek | Herkes | 28–29 Aralık |
| 9 | Kurgu, sıkıştırma (< 100 MB), teslim | İbrahim G. | 29–30 Aralık |

## Bakmaya nereden başlamalı?
1. Bu dosya, sonra rapor: `report/final/main.tex`
2. `docs/SUNUM_PLANI.md`: akış ve söylenmeyecekler
3. `docs/SONUC_DIZINI.md`: hangi sayı nereden geliyor
4. Merak eden için: `docs/RETELL_S4_PROTOKOL.md` (her denemenin önceden yazılmış şartı ve sonucu, tutmayanlar dahil)

## Dürüstçe söylememiz gerekenler
- Hakem bir yapay zekâ modeli; insan değerlendirmesi 3. maddeyle eklenecek.
- Check olarak kullandığımız model büyük ve bu fotoğrafları eğitimde görmüş olabilir.
- Look doğru yeri buluyor, ama Check'in yanlış nesneyi fark etmesini iyileştirmiyor (yukarıdaki sayılar).
- COCO'nun nesnelerinde, etiketle eğittiğimiz Check ana sistemden daha iyi; eylem, sayı ve kişi hatalarında ana sistem daha iyi.
- Önceden yazdığımız iki ana sınavdan biri tutmadı: yeni cümleyi yeniden denetlemek yanlış nesneyi azaltıyor, ama net düzeltmeyi belirgin artırmıyor. Raporda yazıyor.
- Öneriden farklar: Check artık OWLv2 değil (kutuları hâlâ o öneriyor), ana sistemde Retell eğitilmiş katman kullanmıyor. Eğitilmiş hâli de yapıldı ve raporda ayrı satır.

## Sonra denenebilecekler
Altyazıcıyı Check'in inandığı cümlelerle eğitmek (`explore/v2/teach.py`) ve daha küçük Check modelleri (`explore/v2/small.py`): ikisi de testten sonra ek deney olarak sırada, öneride yazan A/B yarılarını değiştirip tekrarlamak.
