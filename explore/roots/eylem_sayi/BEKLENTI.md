# Beklenti (24 Aralık 23:30; hiçbir hesap yapılmadan önce yazıldı)
1. İnsan cümleleri: son cümledeki eylem kelimesi beş insan cümlesinde ~%60 geçiyor; yanlış eylemde ~%15, doğru eylemde ~%65. Yani "geçmiyor" işaretinin isabeti düşük (~%35), AUROC ~0,80.
   Vazgeçirecek sonuç: AUROC < 0,70 (insan cümlesi öğretmeye değmez).
2. Sayı: cümlemizin sayısı ("a", "two") kutularla ~%25 uyuşmuyor; resme bakınca bunların yarısından azı gerçekten yanlış ("a man" arka plandaki insanlar varken doğru sayılır).
   Kalabalık/uzak kişiler en büyük gürültü. "two" için uyuşmazlık daha anlamlı (>%60 gerçekten yanlış).
3. Göz kutuları ile sayma: "a" -> birden çok hatasını ~0,75 AUROC ile ayırır; büyük ikinci örnek (alan oranı) en iyi tek kural olur. Kutularla çözülürse sayı için ikinci göz gerekmez.
   Vazgeçirecek sonuç: insan kutularıyla bile isabet < %50.
4. 50 kendi cümlenin uyuşması eylemde zayıf (~0,65): altyazıcı aynı hatayı tekrar tekrar yapar.
5. Tahminim: "kelime var mı" doğru soru değil; "bu kelime bu resimde, rakiplerine göre" (aynı yuvadaki rakip eylemler arasında) daha iyi, çünkü sıklık ve söylenmeme etkisi iki tarafta kısalır.

## İkinci tur (23:31; insan cümleleri ve kutular okunduktan sonra, öğrenilmiş küçük modellerden önce)
Görülen: insan cümlesi sayıda AUROC 0,93, eylemde 0,80. Ham kutu sayımı sayıda isabet %40-45 ("bir adam" + arkadaki kalabalık).
6. Kutulardan insanların sayı kelimesini tahmin eden küçük model (sınav dışı 2.800 cocofit görüntüsü; öğretmen insan cümleleri): sınavda AUROC ~0,85; ham sayımdan iyi. İsabet < %60 kalırsa "kutu yeter" denmez.
7. 80 nesne puanından fiil tahmini: AUROC ~0,70; "fiil / rakip fiiller" puanı "fiil var mı" puanından ~0,05 iyi. Fark yoksa soru biçimi önemli değil demektir.

## Üçüncü tur (23:40; 60 düzeltmenin hakem okumasından sonra, taze örnekten önce)
Genel sayı düzeltmesi kazandırmıyor (22 iyi / 26 kötü / 12 eşit). Sağlam tek yön: "two/three" -> daha çok (15 iyi). Gerekçe: kutu varlığın kanıtıdır, eksik kutu yokluğun kanıtı değildir; "a" ise fazlası varken de yanlış olmaz.
8. Kural "yalnız yukarı: two/three -> three/several, K>=3". Taze örnekte (görülmeyen beam + n1) iyi:kötü en az 3:1 olmalı; altındaysa bırak.

## Dördüncü tur (23:50; eylem kelimesi denemesi, görüntü özellikleriyle, sonuçtan önce)
Donmuş BLIP görüntü özelliği + 2.000 cocofit görüntüsünün insan cümleleri -> 47 fiil. Asıl göz 78.000 görüntüyle eğitilecek; burada yalnız soru biçimi kıyaslanıyor.
9. (a) "söylendi mi" düz ikili kayıp, (b) söylenmeyen fiil yalnız dışlayan rakip söylenmişse olumsuz, (c) aynı puanın rakibe göre okunması. Beklenti: (a) 0,75; (b) ve (c) +0,03-0,05. Fark < 0,03 ise ana iş düz kayıpla gitsin.
