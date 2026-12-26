# Hesaptan önce yazılan beklentiler (24 Aralık, gece)
Veri: cocofit0-2 (beam, n1, n2). Hepsi saklı kayıtlardan; dev/test yok. a2 satırı sayım notlarını okurken yazıldı; ötekiler hiçbir sonuç görülmeden.

| aday | beklentim | bırakma ölçütü |
|---|---|---|
| e: kelime görüntüde var ama Look başka bir şeyin üstünde (göze kör) | listeli iddiaların %1-2'si aday; resimlere bakınca çoğu gerçek hata değil (kutu kaymış). Gerçek hata ≤ 10/3.000 cümle | gözle doğrulanan hata, göz gördüğü hataların (~109) %10'undan azsa: hayır |
| c: Look sinyalleri göze AUROC ekler mi | +0,001'den az | aralık 0'ı içerirse hayır |
| b: Look "açık bir nesnede" / "dağınık" ayrımı doğru onarımı seçtirir mi | hataların ~%50'si yanlış ad; ayrım onarım farkını (yeniden yazma − havuz) az öngörür | tür × onarım etkileşimi aralığı 0'ı içerirse hayır |
| a: gönderim: çok kişili resimde "X'e binen/tutan adam" hangisi | Look eylemi yapan kişiyi en büyük kişi kutusundan daha iyi bulur (tek umut) | Look − en büyük kutu ≤ 0 ise hayır |
| a2: sayımdaki eylem/sayı/nitelik hatalarının kaçı gönderim ister | az: 34 hatanın ≤ 5'i | ≤ %20 ise getirisi yok |
| d: adı söylenmeyen büyük nesne | göz + kutu boyu yeter; Look eklemez | aralık 0'ı içerirse hayır |
| h (kendi adayım): iki kelime aynı yere bakıyor ("a man and a woman", tek kişi) → çift adlandırma / sayı hatası | göz kaçırdıklarının küçük bir kısmını yakalar | gözün kaçırdığı hatalarda oran, doğru kelimelerdekinin 3 katından azsa hayır |
| i (kendi adayım): renk ("a red car"): renk o şeye mi ait? Renk, yeri bilinmeden sorulamaz | Look'un yerindeki pikseller renk hatasını bütün görüntüden iyi ayırır (AUROC +0,10), ama detektörün yeriyle eşittir | Look − detektör yeri aralığı 0'ı içerirse Look'a özgü iş değil |

e okunduktan sonra, öteki adayların hesabından önce: e için 44 adayın tamamına ve "hiçbir yer tutmuyor" grubundan 20'sine baktım.
| j: "bu yanlış kelime NE demek istiyordu?" (ad + aday seçimi). Bugüne dek Look yalnız detektör yeriyle kıyaslandı; asıl rakip, yer bilmeyen bütün-görüntü gözünün en inandığı, söylenmemiş kardeş nesnesi | Look'un adı ile yersiz gözün adı eşit çıkar | ad doğruluğunda ve U'da Look − yersiz göz ≤ 0 ya da aralık 0'ı içeriyorsa ad koymak da Look'a özgü iş değil |
| k (j'den sonra eklendi, okumadan önce): "kelime neyi kastediyordu" için kör okuma: 36 yanlış kelime, adları birbirinden farklı olanlar; resme ve cümleye bakıp kastedilen COCO nesnesini (ya da "hiçbiri") adlar görülmeden yazarım | Look ≈ yersiz kardeş göz > detektör yeri | Look − en iyi yersiz rakip ≤ 0 ise hayır |
| e-kural: Look'un yerinde başka bir ad açıkça önde (o'nun puanı < 1/3), iki nesneye de göz inanıyor, ad cümlede yok | ışında ~30 işaret, isabet ≤ %30 | isabet < %50 ise adım olarak kullanılamaz (yanlış alarm doğru kelimeyi bozar) |
| l (seçimde Look, yargıdan önce): kör okuma, 36 resim; kollar karışık harflerle: en olası inanılan aday (`rank`), Look'un yerindeki adı söyleyen, yersiz gözün en inandığı nesneyi söyleyen (`eye`), detektör yeri (`det`) | üçü de rank'a eşit; `eye` U'yu şişirir ama daha iyi okunmaz | Look − rank puanı ≤ 0 ise ya da Look − eye aralığı 0'ı içeriyorsa Look'a özgü kazanç yok |
| m (yeniden yazmada Look, saklı `re_look − re_else` +9,7 [1,9; 17,4] görüldükten sonra): asıl rakipler: bölge gözünün o kelime için en iyi kutusu (`re_det`) ve hiç yakınlaşmamak (`re_full`) | cocofit'te sistemde Look − det ≈ +0,1–0,2, Look − full ≈ +0,3 | ikisinden birinin aralığı 0'ı içerirse "yeniden yazma Look ister" denemez |
