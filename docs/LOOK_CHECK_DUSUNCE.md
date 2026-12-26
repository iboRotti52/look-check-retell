# Look ve Check'i baştan düşünmek (2026-12-24, Claude; danışmadan önceki kendi görüşüm)

## Elimizdeki gerçekler
- Look = BLIP'in çapraz dikkatinden seçilmiş başlar → detektör önerisi kutusu. Doğru kelimede insan kutusunu %87,7 (IoU ≥ 0,5), yanlış adlandırılan gerçek nesneyi %69,1 buluyor; detektörün kelime kutusu %84,8 ve %54,4. Grad-CAM, Chefer, kontrastif haritalar Kasım'da denendi, kaybetti.
- Check kapısı = OWLv2'nin **bütün görüntüdeki** marjı + 50 örnekte geçme payı + öğrenilmiş skor (captioner gizli durumu, Look bölgesi). Işın AUROC 0,956.
- Kapıda görüntü marjı yerine Look'un yerindeki marj: 0,926 < 0,935. İkisi birlikte 0,934. Look'un yeri yardım etmiyor görünüyor.
- Look'un yerinde OWLv2 metin sorgularıyla 80 addan doğrusunu seçme (gerçek hatalarda, üst kategori içinde): 26/44.
- Aynı captioner o yere kırpıkla bakınca doğru adı %15 söylüyor.

## Neden böyle? (hipotezlerim)
1. **Etiket Look'u ödüllendiremez.** CHAIR "o nesne görüntüde var mı" der; "kelimenin gösterdiği şey o mu" demez. Varlık sorusunda en iyi tanık bütün görüntüdür. Look ancak (a) başka bir yerde gerçek örnek varken yanlış yeri adlandıran sözlerde, (b) doğru **adı** bulmada işe yarayabilir.
2. **Adlandıran göz zayıf.** OWLv2 sıfır-atış metin sorgusu, "köpek mi koyun mu" ayrımı için eğitilmedi. Yer doğru, ad yanlış.
3. **Rakip karşılaştırması yok.** Doğru soru "köpeğe benziyor mu" değil, "köpeğe, koyuna benzediğinden daha çok mu benziyor".

## Önerim: denetimli bölge gözü
Donmuş OWLv2 bölge gömmesi üstüne 80 sınıf + arka plan doğrusal sınıflandırıcı; yalnız COCO **train2014** insan kutularıyla eğitilir (yüz binlerce kutu, captioner gerekmez). Hazır COCO detektörleri kullanılamaz: train2017, bizim val2014 değerlendirme görüntülerimizin çoğunu içerir.
Verdiği sinyaller: Look'un yerinde log P(o) − en iyi rakip; görüntüde en yüksek P(o); Look'un yerindeki en olası ad. Kişi ve liste dışı 80 nesnenin hepsini kapsar. Geniş Check'e (explore/learned/universal.py) girdi olur; adı Retell'e verir.
**Look'u öğrenmek:** 144 dikkat başının ağırlığını doğru kelimelerin insan kutularıyla öğrenmek; yanlış kelimede sınamak.
**Look'un hakkını veren ölçü:** yanlış kelimede yer + ad doğruluğu; ve "aynı sınıftan gerçek örnek başka yerde" durumları ayrı.
