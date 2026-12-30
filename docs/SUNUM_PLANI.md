# Final videosu: akış ve konuşma planı (26 Aralık, dondurulan son sisteme göre)

Kurallar: en çok 10 dakika, beş kişinin beşi de konuşur, gerçek demo (girdi → çıktı) gösterilir, dosya ≤ 100 MB.
Hedef 9:00. Slaytlar İngilizce. Test sayıları slaytlarda; hepsini `scripts/62_report_numbers.py` üretir.
Konuşmacı dağılımı öneridir, **ekip değiştirebilir**; herkes kendi yaptığı bölümü anlatmalı.

| # | Süre | Slayt | Tek ana fikir | Görsel | Öneri |
|---|---|---|---|---|---|
| 1 | 0:40 | A fluent caption can be wrong | Cümle düzgün, ama iki parmak değil başparmak; hangi kelimenin yanlış olduğunu cümle söylemiyor | "peace sign" fotoğrafı | Gözlükaya |
| 2 | 0:40 | Look, Check, Retell | Attention her kelimenin yerini gösterir, dış bir göz o yere bakıp "bu kelime burada doğru mu?" der, değilse altyazıcı düzeltir | rapor Şekil 1 | Gözlükaya |
| 3 | 1:10 | Look: where did the word come from? | Modelin dikkatinden ortak arka plan çıkınca kelimenin yeri kalıyor | ham / düzeltilmiş dikkat çifti | Aydın |
| 4 | 1:20 | Check: noticing is the hard part | Hataların çoğunu fark etmiyorduk; hazır bir tanık fark ediyor, insanların işaretlediği hatalarda da | fark edilmeyen hata payı + ayırma gücü | Kemal |
| 5 | 1:00 | Retell: say it again, then check again | Altyazıcı iki yoldan yazar (yalnız o kelimeyi değiştirir ya da oradan devam eder); tanık yalnız veto eder | taslak / son cümle | Billurcu |
| 6 | 1:40 | Live demo | 2026'da çekilmiş, hiçbir modelin eğitiminde olamayacak fotoğraflar: bir düzeltme, bir hata | `colab/DEMO.ipynb` ekran kaydı | Gözlükaya |
| 7 | 1:20 | Does it mend more than it breaks? | COCO insan etiketi, Flickr8k, kör yapay zekâ hakem | rapor Tablo I–II'den büyütülmüş üç satır | Deniz |
| 8 | 0:40 | The place is right, but the witness hardly needs it | aynı soru Look'un yeriyle, başka yerle ve yalnız fotoğrafla; kelime kelime ile bütün cümle kıyası | üç çubuk, iki sayı | Aydın |
| 9 | 0:30 | What did not work, and what is next | Eğitilen yol, kendine sorma; sınırlar: büyük tanık, yapay zekâ hakem | üç madde | Billurcu / hepsi |

## Demo kaydı
1. `colab/DEMO.ipynb` defterini Colab'da aç (L4 ya da A100; T4'e sığmaz), hücreleri sırayla çalıştır. GitHub'dan doğrudan açılır: https://colab.research.google.com/github/iboRotti52/look-check-retell/blob/final/submission/colab/DEMO.ipynb. Kurulum ve modeller yaklaşık 3 dakika; bir fotoğraf L4'te 15–25 saniye. Kaydı 3. hücreden başlat.
   - **Düzeltme 1:** `bull_statue.jpg`: "a statue of a **horse**…" → "a statue of a **bull**…" (Look tam heykeli gösteriyor).
   - **Düzeltme 2:** `cattle_field.jpg`: "a man is **riding a donkey**…" → "a man is **walking with two cows**…".
   - **Hata:** `sheep_fault.jpg`: hayvan Sardi koyunu, taslak doğru ("sheep"), sistem "goat" yapıyor.
   - L4'te iki koşu altı fotoğrafta birebir aynı sonucu verdi. Başka bir kartta son cümle birkaç kelime farklı çıkabilir; kayıttan önce bir kez deneyin. Hazır çizimler `output/demo_final` klasöründe (repoda yok).
   - Fotoğraf kaynakları ve lisansları: `colab/demo_data/PHOTO_SOURCES.txt` (CC BY-SA olanların sahibi videoda bir satırla yazılmalı).
2. Fotoğraflar 2026'da çekildi, Check modeli Ekim 2025'te yayımlandı: hiçbir modelin eğitiminde olamaz. "Bizim fotoğraflarımız" demeyin, kaynakları Wikimedia Commons. Örnekler 132 fotoğraflık koşudan **sonuç görüldükten sonra** seçildi (43 cümle değişti): videoda "seçilmiş örnekler" deyin, genel başarı için test tablosunu gösterin, hatalı örneği de gösterin.
3. Model yüklenirken geçen bekleyiş kesilebilir, model çıktısı kesilmez.

## Kayıt planı
- 27 Aralık: sayılar ve slaytlar biter. 28: herkes kendi bölümünü kaydeder. 29: kurgu, süre ve ses kontrolü.
- 30: son izleme, sıkıştırma (1080p, H.264, hedef < 90 MB), teslim. 31 Aralık yedek gün.

## Söylenmeyecekler
- "İlk biz yaptık": adaylar arasından dış denetçiyle seçmek yapıldı (CEBC, 2026); farkımız cümlenin tamamını sormak, yere bakıp yazmak ve parçaları ayrı ölçmek.
- Yapay zekâ hakeme "insan değerlendirmesi" demek; CIDEr artışına "daha doğru" demek; tanığın bağımsız olduğunu söylemek (fotoğrafları eğitimde görmüş olabilir).
