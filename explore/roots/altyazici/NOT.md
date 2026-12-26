# Altyazıcının kaynağı: ne unuttu, neyi yanlış öğrendi (24-25 Aralık gecesi)

## Sonuç
**Altyazıcı kelimeleri unutmadı; kütüphanedeki BLIP yanlış kelime vektörleriyle çalışıyor.** BLIP çözücüsünde giriş vektörleri (okuduğu kelime) ile çıkış matrisi (yazacağı kelime) ayrı olmalı; HuggingFace ikisini tek matris yapıyor. Model kendi yazdığı "gi" parçasını yanlış okuyor, "##raf ##fe" diye sürdüremiyor.
Kanıt [ölçüldü]: giriş vektörleri yerine BLIP'in metin kodlayıcısınınkiler (blip-itm-base-coco, diskte) konunca, hiç eğitim olmadan (120 seçilmiş nadir kelimeli + 100 rastgele insan cümlesi):
| | P(##raf) | P(##fe) | P(##bee) | P(##li) | bütün ## parçaları |
|---|---|---|---|---|---|
| özgün BLIP | 0,11 | 0,11 | 0,09 | 0,02 | 0,29 |
| özgün + doğru vektör | **0,97** | **0,97** | 0,98 | 0,98 | **0,89** |
| B0 (bizim) | 0,96 | 0,21 | 0,99 | 0,18 | 0,71 |
| B0 + doğru vektör | 0,99 | **0,996** | 0,99 | 0,98 | **0,93** |
blip-vqa-base kodlayıcısı aynı sonucu veriyor. Kütüphanenin kodu doğru (kendi yazdığım çözücüyle fark 2e-5); yanlış olan ağırlık dosyası. "Üstüne yazılmış" açıklaması çıkarım [kuşku]: Salesforce'un özgün .pth dosyası (~0,9 GB) indirilip iki matris kıyaslanırsa kesinleşir; indirmedim.

## Çare ve ölçüm (cocofit: rastgele 300 + taslağı bozuk 40 görüntü; beam)
| | CIDEr (300) | bozuk (300) | recall / CHAIR_i | CIDEr (40) | bozuk (40) |
|---|---|---|---|---|---|
| B0 | 1,055 | 7 | 42,0 / 3,8 | 0,566 | 40 |
| B0 + bütün vektörler | 1,015 | 5 | 46,2 / 4,2 | 0,896 | 2 |
| aynı, noktadan sonra dur | 1,041 | 1 | 45,3 / 4,3 | 0,877 | 1 |
| **B0 + yalnız nadir parçalar** | **1,076** | **2** | 42,4 / 4,2 | **0,885** | **3** |
| özgün BLIP, Flickr8k'siz | 1,150 | 8 | 39,9 / 3,9 | 0,454 | 7 |
| özgün + doğru vektör | 1,198 | 1 | 41,6 / 4,7 | 0,820 | 0 |
"Yalnız nadir": Flickr8k yarı A'da < 5 kez geçen 28.588 parça doğru vektörü alır, görülenler ince ayarın alıştığıyla kalır (embed.rare_only). Eşik denenmedi, bir kez seçildi.
- B0'a fark (pairs.json): CIDEr +0,021 [-0,001; 0,045] rastgelede, +0,319 [0,18; 0,47] bozuklarda.
- **spelling.py'ye üstünlüğü gösterilmedi:** rastgelede CIDEr +0,011 [-0,007; 0,031], U -1,0 [-4,0; 2,0]; bozuklarda +0,09 [-0,08; 0,27], U -12,5 [-27,5; 2,5].
- Bozuk olmayan 43 değişen cümlenin 36'sına baktım: 9 yeni iyi, 8 eski iyi, 19 eşit. Kazanç yalnız bozuk kelimede. Tam kör değil: bir kısmının iki hâlini önceden görmüştüm.

## Öbür alışkanlıklar (3.000 taslak; bin cümlede altyazıcı / insan / Flickr8k)
- **Renk ve giysi:** white 210/64/92, shirt 74/10/43, "man in a" 89/7/19. Renk cümlelerin %47'sinde (insan %17). 24 görüntüye baktım, 20 dolayında doğru: **üslup, hata değil.** Kalıp silinince CIDEr yalnız 1,021 -> 1,031. Dokunma.
- **Genelleme:** teddy bear -> "stuffed animal" 26 taslak; "large, small, young, several, couple" neredeyse yok. Doğru ama az bilgili.
- **Sistematik karışma az:** giraffe -> giraf* 55 taslak (doğrusu yalnız 2), two -> man 15, three -> two 11, walk -> stand 10, cat -> dog 4. "ball -> shirt" gibi çiftler karışma değil, yer kaplama. Snowboard/ski ve "başka hayvana dog" büyük bir alışkanlık değil.
- Kelime tercihinin Flickr8k sıklığıyla ilişkisi zayıf (Spearman 0,15), öbeklerde orta (0,62): Flickr8k kelimeyi değil **cümle kalıbını** öğretmiş.

## Kalan kusurların ne kadarı kaynaktan?
120 sayımlık örnekte 48 kusurlu: bozuk 10, bunun **5'inde tek kusur bozuk kelime**. Kaynak düzelince kusurlu oran %40 -> yaklaşık %36 [hesap, yeniden okunmadı]. Eylem (18) ve sayı (11) hatalarını hiçbir kelime alışkanlığı açıklamıyor.

## Dil alışkanlığını bölmek (prior.py, 558 şüpheli görüntünün 50'lik havuzu, iki kat)
Seçimde log p - lam x (Flickr8k/COCO kelime oranı): CIDEr 1,000 -> 1,041, fark aralığı [0,004; 0,076]; CHAIR_i 14,4 -> 12,3. Beklediğimden (en çok 0,01) iyi. Ama COCO cümlelerinin kelime sıklığını kullanıyor: kısmen ölçüte benzetme. İnanılan adaylar içinde ve hakemle sınanmadı; sisteme önermiyorum. Görüntüsüz çözücüyle asıl PMI denenmedi.

## Öneri
1. **Varsayılan: spelling.py kalsın, raporda gerçek neden yazılsın.** U kazancı kanıtlı olan o (rastgele 300'de +1,7 [0,3; 3,7]; rare_only +0,7 [-2,3; 3,7]) ve taslakları yeniden ürettirmiyor.
2. **Karar deneyi (GPU, run_refit.sh ilk satırı):** `rare_only` 3.000 cocofit taslağında, eğitim yok. CIDEr ve U'da spelling.py'yi geçerse yükleyiciye girer: kaynağı düzelttiği için havuz ve yakından yazma da düzelir; spelling.py emniyet kalır ("steep steep" sürüyor).
   Bedeli: taslaklar, Look kayıtları, 50'lik havuzlar, eye_law sabitleri yeniden; göz aynı kalır (yalnız görüntüye bakar); eğitilmiş Retell yeni taslakla yeniden ölçülür.
   Aynı betik doğru vektörden yeniden ince ayarı da yapar (eski eğitim 5,5 dk). Mac'te 1 adım ve 3 görüntüyle sınandı. Kazanırsa bütün Retell eğitimleri yenilenir; bu tarihte sisteme önermem.
3. **train2014 ile ek ince ayar: hayır.** BLIP-base zaten COCO cümleleriyle eğitilmiş; COCO CIDEr'ını düşüren Flickr8k ayarı. Proje altyazıcı yarışı değil.
**Adil kıyas:** onarım bütün satırlara (B0, B0+, LCR) aynı girer; kazanç hep onarılmış B0'a göre verilir, eski B0 ayrı satır olur.

## Yanlış olabilecekler
- 340 görüntü, yalnız beam; n1/n2 ve havuz ölçülmedi. CHAIR_i farkları (3,8 / 4,2) gürültü içinde, ama iyileşme de yok.
- Vektörler ITM'ye ince ayarlanmış kodlayıcının; asıl çözücününkinin aynısı değil, yakını.
- newcap'teki BLIP-large de aynı kütüphaneden: aynı kusuru taşıyabilir [kuşku, ölçülmedi]; satır okunurken bozuk kelime sayılmalı.

## Günlük: beklentiler ve çürüyenler (sonuçlardan önce yazıldı, sırası korunmuştur)
1. **Kelime sıklığı.** Altyazıcı Flickr8k'nin kelimelerini (dog, snow, grass, "in a blue shirt", running/jumping) insanlardan çok, COCO'nun kelimelerini (giraffe, skis, umbrella, sayılar) az kullanır. Pes: Flickr8k'de sık olan kelimeler fazla kullanılanlar arasında şanstan çok değilse açıklama Flickr8k değildir.
2. **Asıl neden adayı.** BLIP-base'in altyazı sürümü Flickr8k'den önce zaten COCO (Karpathy train) cümleleriyle eğitilmişti. Yani altyazıcı "giraffe"yi *bilmiyor* değil, *unuttu*. Beklenti: özgün çözücü (decoder_A yüklenmeden) aynı görüntülerde neredeyse hiç bozuk kelime yazmaz. Pes: özgün çözücüde de bozuk kelime oranı decoder_A'nın yarısından fazlaysa neden ince ayar değildir.
3. **En basit çare adayı.** Eğitimsiz: iki çözücünün ağırlık ortalaması (özgün ile ince ayarlı arasında, WiSE-FT). Beklenti: ½ noktasında bozuk kelimelerin >%80'i gider, CIDEr artar. Pes: bozuk kelime yarıdan az azalırsa ya da CIDEr düşerse.
4. **Dil alışkanlığını bölmek** (skor(kelime|görüntü) − λ·skor(kelime|görüntüsüz)). Beklenti: en büyük kusurlara (eylem, sayı) ≤ 0,01 CIDEr; çünkü sorun dil önyargısı değil bilgi. Pes ölçütü değil, eleme beklentisi.

(3 koşulmadı: özgün ağırlıklar da kelime bozunca ortalamanın gerekçesi kalmadı.)

### 23:33 — beklenti 2 çürüyor, yeni neden adayı (sonuçtan önce)
İlk 288 cümlede özgün çözücü de kelime bozuyor ("the gis are brown", "seaguls"); insan cümlesi zorlandığında "gi" den sonra "##raf" olasılığı özgünde 0,008, ince ayarlıda 0,98. Önbellek/ışın hatası değil (bug.py: önbelleksiz aynı).
Yeni aday: BLIP'in altyazı çözücüsü hep **"a picture of " ön ekiyle** eğitildi ve öyle kullanılır (BLIP deposu, blip_decoder prompt). Biz hem ince ayarda hem üretimde ön eksiz çalışıyoruz: çözücü alışık olmadığı bir başlangıçta. Beklenti: özgün çözücü ön ekle bozuk kelimelerin >%80'ini yazmaz, CIDEr'ı belirgin yükselir. Pes: ön ekle de P(##raf | gi) < 0,5 ise.
23:36: ön ek adayı da çürüdü: özgün çözücüde P(##raf | gi) ön eksiz 0,089, ön ekle 0,099; ince ayarlıda 0,95. Yani özgün ağırlıklar çok parçalı kelimeyi zaten sürdüremiyor, Flickr8k ince ayarı bunu bozmadı, tersine kısmen onardı. Sırada: koşum hatası mı (başvuru uygulaması), ağırlık dosyasının kendisi mi?
23:41: kütüphanenin kodu doğru (başvuru uygulamasıyla fark 2e-5). Ama **iki ağırlık dosyası tek yerde ayrılıyor: çıkış katmanının kelime sapması (cls.predictions.decoder.bias)**. Yeni aday: kütüphane eğitilmiş sapma yerine eski (eğitilmemiş) sapmayı yüklüyor. Beklenti: .bin dosyasındaki decoder.bias ile özgün çözücüde P(##raf | gi) > 0,9 ve bozuk kelime ~0. Pes: 0,5'in altında kalırsa.
23:46: sapma adayı çürüdü (.bin'de iki sapma eşit). Rastgele 300 görüntüde özgün CIDEr 1,150 (yayımlanan 1,297), B0 1,055; bozuk 8 ve 7.
**Dördüncü aday:** BLIP ön eğitiminde çözücünün *giriş* kelime vektörleri metin kodlayıcısınınkiyle paylaşılır, çıkış matrisi ayrıdır; kütüphane ikisini tek matris sayar, dönüştürmede çıkış matrisi giriştekinin üstüne yazılmış olabilir. İz: çözücü matrisi ile blip-itm kodlayıcı matrisinin kosinüsü 0,31; iki kodlayıcının birbiriyle 0,64, iki çözücünün 0,86. Beklenti: giriş vektörleri yerine blip-itm (ya da vqa) kodlayıcısınınki konunca özgün çözücüde P(##raf | gi) 0,09'dan > 0,8'e, CIDEr 1,15'ten ≥ 1,25'e çıkar. Pes: P < 0,5 ya da CIDEr artmazsa.
23:50: **neden bulundu.** Kodlayıcının vektörleriyle özgün çözücüde P(##raf | gi) 0,11 → 0,97; ince ayarlı B0'da P(##fe) 0,21 → 0,996. Eğitim yok. Beklenti (cümleler yazılmadan): B0 + doğru giriş bozuk kelimelerin >%80'ini bitirir, rastgele 300'de CIDEr düşmez. Pes: CIDEr > 0,02 düşerse sisteme önerilmez, yalnız bulgu olur.
23:58: özgün + doğru giriş: CIDEr 1,150 → 1,198 (beklediğim 1,25'in altında), bozuk 8 → 1, bozuk 40 görüntüde 7 → 0. B0 + doğru giriş (eğitimsiz): bozuk 40 → 2 ama rastgelede CIDEr 1,055 → 1,015: cümle sonunu kaçırıyor (". on the floor."), çünkü noktayı yanlış vektörle öğrendi. Pes ölçütü: bu hâliyle sisteme önerilmez. Nokta sonrası yalnız bitişe izin verilince ne olduğu ayrıca ölçülüyor; temiz çare aynı tarifle yeniden ince ayar (refit.py, GPU).
00:06: B0 + doğru giriş + noktada dur: rastgele CIDEr 1,041 (B0 1,055), bozuk 7 → 1, recall 42,0 → 45,3, CHAIR_i 3,8 → 4,3; bozuk 40'ta CIDEr 0,566 → 0,877. Eğitimsiz tam değişim genelde başa baş: spelling.py'den iyi değil.
**Son eğitimsiz aday, tek atış (sonuçtan önce):** doğru vektör yalnız ince ayarın hiç/az gördüğü parçalara konur (yarı A cümlelerinde < 5 kez); görülen kelimeler ince ayarın alıştığı vektörle kalır. Beklenti: sıradan cümleler hemen hiç değişmez, bozuk 40 → ≤ 5, rastgele CIDEr ≥ 1,055. Pes: bozuk > 10 ya da CIDEr < 1,050.
00:20: rare: rastgele CIDEr 1,076, değişen 50/300, bozuk 40 → 3. Beklenti tuttu; ama spelling.py'ye üstünlük aralığı 0'ı içeriyor ve bozuk olmayan cümlelerde kazanç yok (9'a 8).
