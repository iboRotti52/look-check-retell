# Final videosu: akış ve konuşma planı (26 Aralık, dondurulan son sisteme göre)

Kurallar: en çok 10 dakika, beş kişinin beşi de konuşur, gerçek demo (girdi → çıktı) gösterilir, dosya ≤ 100 MB.
Hedef 9:00. Slaytlar İngilizce. `[TEST]` yerleri test bitince `scripts/62_report_numbers.py`'nin sayılarıyla dolar; o zamana kadar sayı yazılmaz.
Konuşmacı dağılımı öneridir, **ekip değiştirebilir**; herkes kendi yaptığı bölümü anlatmalı.

| # | Süre | Slayt | Tek ana fikir | Görsel | Öneri |
|---|---|---|---|---|---|
| 1 | 0:40 | A fluent caption can be wrong | Cümle düzgün, ama iki parmak değil başparmak; hangi kelimenin yanlış olduğunu cümle söylemiyor | "peace sign" fotoğrafı | Gözlükaya |
| 2 | 0:40 | Look, Check, Retell | Attention her kelimenin yerini gösterir, dış bir göz o yere bakıp "bu kelime burada doğru mu?" der, değilse altyazıcı düzeltir | rapor Şekil 1 | Gözlükaya |
| 3 | 1:10 | Look: where did the word come from? | Modelin dikkatinden ortak arka plan çıkınca kelimenin yeri kalıyor | ham / düzeltilmiş dikkat çifti | Aydın |
| 4 | 1:20 | Check: noticing is the hard part | Hataların çoğunu fark etmiyorduk; hazır bir tanık fark ediyor, insanların işaretlediği hatalarda da | fark edilmeyen hata payı + ayırma gücü | Kemal |
| 5 | 1:00 | Retell: say it again, then check again | Altyazıcı iki yoldan yazar (yalnız o kelimeyi değiştirir ya da oradan devam eder); tanık yalnız veto eder | taslak / son cümle | Billurcu |
| 6 | 1:40 | Live demo | Kendi fotoğrafımız: bir düzeltme, bir hata | `scripts/64_demo_chain.py` ekran kaydı (Colab) | Gözlükaya |
| 7 | 1:20 | Does it mend more than it breaks? | `[TEST]` COCO insan etiketi, Flickr8k, kör yapay zekâ hakem | rapor Tablo I–II'den büyütülmüş üç satır | Deniz |
| 8 | 0:40 | Does the place matter? | `[TEST]` aynı soru Look'un yeriyle, başka yerle ve yalnız fotoğrafla; kelime kelime ile bütün cümle kıyası | üç çubuk, iki sayı | Aydın |
| 9 | 0:30 | What did not work, and what is next | Eğitilen yol, kendine sorma; sınırlar: büyük tanık, yapay zekâ hakem | üç madde | Billurcu / hepsi |

## Demo kaydı
1. Colab'da (L4 ya da A100) final paketi kurulu makinede: `python scripts/64_demo_chain.py foto1.jpg foto2.jpg`. Her adım ekrana yazılır, her fotoğraf için bir resim çıkar.
2. En iyisi **ekibin çektiği** iki üç fotoğraf: hiçbir modelin eğitiminde olamaz. Sonuca bakıp yalnız güzel çıkanı seçmek yok; bir başarı ve bir başarısızlık gösterilir.
3. Model yüklenirken geçen bekleyiş kesilebilir, model çıktısı kesilmez.

## Kayıt planı
- 27 Aralık: sayılar ve slaytlar biter. 28: herkes kendi bölümünü kaydeder. 29: kurgu, süre ve ses kontrolü.
- 30: son izleme, sıkıştırma (1080p, H.264, hedef < 90 MB), teslim. 31 Aralık yedek gün.

## Söylenmeyecekler
- "İlk biz yaptık": adaylar arasından dış denetçiyle seçmek yapıldı (CEBC, 2026); farkımız cümlenin tamamını sormak, yere bakıp yazmak ve parçaları ayrı ölçmek.
- Yapay zekâ hakeme "insan değerlendirmesi" demek; CIDEr artışına "daha doğru" demek; tanığın bağımsız olduğunu söylemek (fotoğrafları eğitimde görmüş olabilir).
