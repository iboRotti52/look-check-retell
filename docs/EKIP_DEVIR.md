# Ekip notu: nerede kaldık, kim neye bakabilir (26 Aralık 2026 akşamı)

**Teslim: 31 Aralık 2026.** Rapor (IEEE, en çok 5 sayfa) + video (en çok 10 dakika, beşimiz de konuşuyoruz, gerçek demo). Hedefimiz 30'unda yüklemek.

## Bir paragrafta proje
Altyazı modelimiz (BLIP, Flickr8k) bir cümle yazar. **Check:** hiç eğitmediğimiz dış bir model (Qwen3-VL-8B) fotoğrafa ve cümleye bakar, "her ayrıntı doğru mu?" sorusunu cevaplar ve şüphelendiği kelimeyi gösterir. **Look:** o kelimenin fotoğrafın neresinden geldiğini kendi modelimizin dikkatinden bulur. **Retell:** kendi modelimiz oraya yakından bakıp ya yalnız o kelimeyi değiştirir ya da oradan sonrasını yeniden yazar. Check inanmazsa yeni cümle kabul edilmez.

## Durum
| İş | Durum |
|---|---|
| Sistem | Bitti ve donduruldu (`results/retell_frozen.json`, `results/v2_frozen.json`). **Bu dosyaların saydığı kodlara dokunmayın**, yoksa test geçersiz olur |
| Test | Colab'da koşuyor. Sonuçlar iki sürüm de bitince **birlikte ve bir kez** açılacak. O zamana kadar rapordaki sayılar geliştirme verisinden |
| Rapor | `report/final/main.tex`, 5 sayfa. Kırmızı yerler bekliyor |
| Slaytlar | 9 slayt, İngilizce konuşma notlu. Fotoğraf içerdiği için repoda yok, ayrıca paylaşılacak |
| Demo | `scripts/64_demo_chain.py`; 22 GB'lık GPU ister. Gerçek modellerle ilk deneme yapılmadı |

Geliştirme verisindeki sonuç (test değil), 2.000 COCO fotoğrafı: yanlış nesne kelimesi oranı %4,15 → **%1,97**. Flickr8k CIDEr 0,981 → **1,016**. Kör yapay zekâ hakem, son sürümü bir öncekine karşı 58 cümlede daha iyi, 22 cümlede daha kötü, 54 cümlede eşit buldu.

## Kalan işler
| # | Ne? | Kim? | Ne zaman? |
|---|---|---|---|
| 1 | Test sonuçlarını açmak, tabloları doldurmak, rapordaki kırmızı cümleleri yazmak | İbrahim G. | 27 Aralık |
| 2 | Katkı cümlenizi kontrol edin ya da yazın (rapor eki). Metin ve İbrahim B. için yazılan taslağın onayı bekleniyor | **Herkes** | 27–28 Aralık |
| 3 | Kör değerlendirme sayfası: kişi başı 40 fotoğraf, yaklaşık 20 dakika. Sayfa test açılınca gelecek | **Herkes** | 28 Aralık |
| 4 | Demo için kendi çektiğiniz iki üç fotoğraf (insan, hayvan ya da nesne; yüzü görünen kişiden izin alın) | Herkes | 28 Aralık |
| 5 | Sunumda kim neyi anlatacak? Öneri: `docs/SUNUM_PLANI.md` | **Herkes** | 28 Aralık |
| 6 | Dersin yapay zekâ kullanımı kuralını öğrenip rapora bir cümle eklemek | İbrahim G. | 28 Aralık |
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
- Look'un katkısı küçük (geliştirme verisinde 100 fotoğrafta yaklaşık +0,4 net düzeltme).
- Öneriden farklar: Check artık OWLv2 değil, ana sistemde Retell eğitilmiş katman kullanmıyor. Eğitilmiş hâli de yapıldı ve raporda ayrı satır.

## Sonra denenebilecekler
Altyazıcıyı Check'in inandığı cümlelerle eğitmek (kodu hazır: `explore/v2/teach.py`, hiç koşulmadı), daha küçük bir Check modeli (`explore/v2/small.py`), öneride yazan A/B yarılarını değiştirip tekrarlamak.
