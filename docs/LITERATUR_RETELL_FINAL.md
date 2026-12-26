# Retell için son literatür taraması: CEM, LCR-G, LCR-A ve yeni fikirler (2026-12-23, Claude)

Amaç: üç fikrimizin en yakın akrabalarını bulmak, yenilik iddiasının nerede güvenli olduğunu söylemek ve boşluklardan
yeni fikir çıkarmak. Model koşulmadı. Yeni BibTeX: `report/refs_new.bib`.

**İşaretler.** *[Makale]* kaynağın gösterdiği; *[Çıkarım]* bizim yorumumuz, kanıtlanmadı. Okuma düzeyi §5'tedir.
"Bulamadık" yalnız bu taramayla sınırlıdır; "yok" demek değildir.

## 0. Kısa sonuç

| Fikir | Genel yenilik iddiası | Savunulabilir dar iddia | En tehlikeli makale |
|---|---|---|---|
| **CEM** | **Güvenli değil** | Müdahalenin görüntüye değil, dış doğrulayıcının tek iddiaya ait kaydına yapılması ve marjın detektör mesafesiyle ölçeklenmesi | See or Guess (ACM MM 2024) |
| **LCR-G** | **Güvenli değil** | Yeni yöntem değil; küçük captioner'da eğitimsiz karşılaştırma yolu | SENTINEL Ek A.2 (ICCV 2025), REVERSE (NeurIPS 2025) |
| **LCR-A** | **İlke güvenli değil** | Dış detektör marjı ile captioner güveninin, *düzeltmeyi uygulama* kararı için iddia düzeyinde birleştirilmesi | Situated Faithfulness (ICLR 2025), ClashEval (NeurIPS 2024 D&B) |

Rapora iki düzeltme gerekli:
1. Protokoldeki **kanıt yönlendirmesi** `ℓ = ℓ_maskeli + w(ℓ_gerçek − ℓ_maskeli)`, MARINE'in (ICML 2025) formülüyle cebirsel
   olarak aynıdır; CAD (NAACL 2024) de aynı ailedendir. Atıfla kullanılmalı, bizim diye sunulmamalı.
2. CEM'in dayanağı yalnız COAD ve DeFacto olamaz. En yakın iş See or Guess'tir ve o da **BLIP** üzerinde denenmiştir.

## 1. CEM: kelime düzeyinde karşı-olgusal kanıt marjı

### En yakın işler
| Çalışma | Aynı olan | Farklı olan |
|---|---|---|
| **See or Guess**, Cao ve ark., ACM MM 2024 | Captioning. Nesne kelimesinin log-olasılığı ile karşı-olgusal girdideki log-olasılığı arasındaki farkı büyüten ek kayıp; NLL ile toplanır. BLIP dahil üç omurga, Flickr30k Entities ve COCO | Müdahale **görüntüye** (insan kutusu siyahla maskelenir). Kanıt kanalı ve dış doğrulayıcı yok. Fark sınırsız büyütülür, hinge yok. Karşı-olgusal terim, üretilen karşı-olgusal cümlenin konumları üzerinden ortalanır. Güvenilirlik ağırlığı yok |
| **S-VCO**, Wu ve ark., ACL 2025; **mDPO**, Wang ve ark., EMNLP 2024 | Aynı metin, farklı koşul: doğru koşulda olasılık artar, çelişen koşulda düşer | Koşul görüntü; kayıp yanıt düzeyinde ve DPO/sigmoid biçiminde; LVLM |
| **Margin-based NMT**, Miao ve ark., ACL 2021 | Kelime düzeyinde "kaynakla − kaynaksız" marjı | Olasılık farkı, ayrı bir dil modeline karşı; görüntü ve gürültülü kaynak yok |
| **KAFT**, Li ve ark., Findings of ACL 2023 | Bağlam ilgiliyse izle, ilgisizse yok say; karşı-olgusal bağlamla eğitim | Metin QA; ikili ilgi etiketi; veri artırma, marj değil |
| **RPO**, Yan ve ark., ACL 2025 | Bağlamın kalitesi eğitim ödülüne girer | DPO + getirme terimi; dış detektör yok |
| **PRISM**, arXiv 2604.01682 | Riskle ağırlıklı, yalnız olgu kelimelerine uygulanan yardımcı kayıp | Metin SFT; karşı-olgusal girdi yok |
| **HALVA/DPA**, Sarkar ve ark., ICLR 2025 | İfade düzeyi karşıtlık, yerel ceza | Aynı girdi, farklı **metin** |
| **COAD**, Tan ve ark., TMLR 2026 | Detektör çıktısı captioner'a girdi | Görüntü geneli sınıf vektörü. Ek E: eğitimsiz türev detektör hatasına daha duyarlı |
| **DeFacto**, arXiv 2509.20912 | Kanıt kaldırılınca davranış değişmeli | VQA, GRPO, görüntü maskesi; yanlış kanıtla eğitim yok |

**Bizi zayıflatan sayı** *[Makale]*: See or Guess'te BLIP'in maskeli Flickr30k görüntülerindeki CHAIRs değeri 12,14'ten 9,53'e
iniyor (NDE), normal görüntüde CIDEr 95,40'a karşı 95,45. Yani "karşı-olgusal marj captioner'da çalışır" zaten gösterilmiş.
Bu değer maskeli test kümesine aittir; bizim RUOR'umuzla karşılaştırılamaz.

**Bizi destekleyen bulgular** *[Makale]*
- Visual Evidence Prompting (ACL 2025): görsel kanıt verildikten sonra kalan POPE hatalarının %58,0'ı, modelin doğru kanıtı
  yok saymasından. İlk turdaki gözlemimizin LVLM karşılığı.
- ViECap (ICCV 2023): nesne adlarını girdi olarak vermek "kopyala-yapıştır" kestirmesi doğuruyor; varlık maskeleme bunu azaltıyor.
- RobustCap (ACL 2024): getirme destekli captioner, getirilen cümlelerde çoğunluk olan kelimeleri kopyalıyor; örneklemeli
  eğitim dayanıklılığı artırıyor. Kanıtı yok saymak kadar körü körüne izlemek de belgelenmiş bir sorun.

### Karar
**"Yeni bir karşı-olgusal kayıp önerdik" denemez.** κ ölçeği dar iddianın taşıyıcısıdır: `κ = 1` ablation'ı aynı sonucu
verirse geriye "bilinen düzenlemenin kanıt kanalına uyarlanması" kalır ve öyle yazılmalıdır.

Önerilen cümle (İngilizce rapor için):
> We adapt counterfactual regularisation of captioners (Cao et al., 2024) from the image to an external verifier's evidence:
> only the record of one claim is altered, and the required drop in that word's log-probability is scaled by the detector's
> distance from its decision threshold. We did not find this combination in the work we reviewed.

### κ ile ilgili açık *[Çıkarım]*
`withdraw`, güçlü bir `keep` kaydını τ etrafında yansıtıp güçlü bir `remove` yapıyor ve modelden buna uymasını istiyor. Oysa
pilotta S4 silmelerinin yalnız 21/48'i yanlış iddiaya denk geldi. κ mesafeyi ölçer, **doğruluğu değil**. GPU'suz ön kontrol:
B_fit'te S4 `remove` kararlarında |s−τ| büyüdükçe vekil isabet artıyor mu? Artmıyorsa κ yanlış şeyi ödüllendiriyor (§4, Y4).

## 2. LCR-G: öneki koru, kelimeyi yasakla/değiştir, yeniden üret, yeniden denetle

### En yakın işler
| Çalışma | Aynı olan | Farklı olan |
|---|---|---|
| **SENTINEL Ek A.2**, Peng ve ark., ICCV 2025 | Açık sözlüklü **detektör** (Grounding DINO) üretim sırasında nesneyi doğrular; doğrulanmış önek korunur; hatalı devam atılır | Cümle düzeyi, 5 aday örneklenir; kelime yasağı ve ikame yok. Ana yöntem bu değil, C-DPO |
| **REVERSE**, Wu ve ark., NeurIPS 2025 | Hatalı ifadede geri dön, önekten yeniden üret, tekrar denetle, deneme sınırı | Doğrulayıcı modelin kendisi, 1,3M örnekle eğitilmiş; ret örneklemesi ve sorgu yeniden yazımı |
| **A Stitch in Time**, arXiv 2307.03987; **EVER**, arXiv 2311.09114 | Üretirken doğrula, düzelt, devam et | Metin LLM'i, getirme ile doğrulama |
| **CGD**, arXiv 2402.15300 | Dış modelle aday devamları seçme | CLIP skoru, cümle düzeyi beam |
| **Constrained beam search**, Anderson ve ark., EMNLP 2017 | Captioner'a eğitimsiz kelime kısıtı | Kelime zorlanır, yasaklanmaz; doğrulama döngüsü yok |
| **Woodpecker** (2024); arXiv 2510.27164 | Detektörle doğrula, düzelt | Yazar ayrı ve güçlü bir LLM. İkincisi üç detektörün de bulamadığı nesneyi siler |

*[Makale]* SENTINEL Tablo 6: yalnız bu detektörlü üretim, LLaVA-v1.5-7B'de Object HalBench CHAIR'ini 8,4'ten 5,5'e indiriyor.
Yani LCR-G'nin iskeleti daha önce denenmiş ve çalışmış.

### Karar
**Yöntem olarak yenilik iddiası güvenli değil.** Parçalar (önek, kısıt, yeniden denetim) biliniyor. Birebir aynı bileşimi
küçük bir captioner'da bulamadık, ama bu birleştirme düzeyinde bir farktır. Önerilen cümle:
> LCR-G is a training-free reference point that instantiates verify-and-regenerate decoding (Peng et al., 2025; Wu et al.,
> 2025) in a small captioner with word-level bans and substitutions taken from Check.

*[Çıkarım]* Yeniden denetim bağımsız kanıt değildir: aynı OWLv2'nin aynı hatası iki kez onay verir. B_cal'daki ilk sayılar da
bunu düşündürüyor: denetimsiz LCR-G 33 düzeltme/21 kayıp, denetimli 25/17 (`results/retell_eval_B_cal_vs_B0.json`).

## 3. LCR-A: yalnız kalibre edilmiş model "muhtemelen yanlış" derse müdahale et

### En yakın işler
| Çalışma | Aynı olan | Farklı olan |
|---|---|---|
| **To Trust or Not to Trust?**, Huang ve ark., ICLR 2025 | Dış bilgi yanlış olabilir; iç güven ve bağlam güveni çıkarılır, **kural** seçer. Küçük modelde (Llama-3-8B) kural tabanlı yol daha iyi | Metin QA; ya iç ya bağlam yanıtı. Dış aracın skoru değil, LLM'in güvenleri kullanılıyor |
| **ClashEval**, Wu ve ark., NeurIPS 2024 D&B | Token olasılığıyla hakemlik; yüzdelikle kalibrasyon doğruluğu 14 puan artırıyor | Öğrenilmiş birleştirici yok; metin |
| **SABER**, arXiv 2605.18792 | İki kaynağın doğruluğunu ayrı tahmin eden küçük sınıflandırıcılar; eşikli karar | LLM gizli durumları, çoklu akıl yürütme izi |
| **GEASS**, arXiv 2605.01733 | "Kanıta bu örnekte ne kadar güvenilmeli?"; güçlü iç yanıtı devirmek pahalı | Kanıt modelin kendi caption'ı; detektör yok; VQA |
| **HaloProbe**, ICML 2026; **MetaToken**, 2025 | Nesne kelimesi başına P(doğru); HaloProbe bunu işaretle-ve-düzenle için kullanır | Yalnız iç sinyaller ve metin istatistikleri |
| **TLC**, Petryk ve ark., WACV 2024 | **Captioner** token güveni, hedef kesinliğe göre eşik; caption seçimi | Dış detektör yok; düzeltmiyor, aday seçiyor |
| **JAMES**, arXiv 2612.04517 | Standartlaştırılmış özellikler + ℓ2 lojistik regresyon, küçük kalibrasyon kümesi | İç temsiller; ~500 etiketli görüntü |
| **CoCoA** (EMNLP 2025), **AdaCAD** (NAACL 2025) | Bağlam ağırlığı güvene göre değişir | Kelime dağılımında, kontrastif üretim |
| **ConfLVLM**, Li ve ark., EMNLP 2025 | İddia başına güven, eleme | Konformal garanti; bizde garanti yok |

### Karar
**"Güvene göre hakemlik" yeni değil.** Lojistik birleştirici de yeni değil. Okuduklarımız içinde dış nesne detektörünün eşiğe
uzaklığını captioner'ın kelime güveniyle birleştirip *düzeltmenin uygulanıp uygulanmayacağına* karar veren bir captioning
çalışması bulamadık. Önerilen cümle:
> Following work on arbitrating between a model's prior and external context (Wu et al., 2024; Huang et al., 2025), LCR-A treats
> the verifier as fallible: a correction is applied only if a calibrated combination of detector margin and captioner
> confidence makes the claim more likely wrong than right.

### İddiadan önce şart olan kontroller *[Çıkarım]*
1. **Yalnız-captioner satırı eksik.** Protokolde detektör 0,659, birlikte 0,782 AUROC var. Captioner tek başına ~0,78 veriyorsa
   LCR-A, TLC/MetaToken'ın tekrarıdır ve Check'in katkısı gösterilmemiş olur. Raporun en kritik eksik sayısı bu.
2. **Eşit sayıda müdahale:** rastgele ve yalnız detektör marjıyla seçilmiş aynı sayıda iddia.
3. **LCR-A+ için adlandırma:** S4'ün `keep` dediği kelimeleri de yasaklıyor. Bu artık "Check'e ne zaman güvenelim" değil, yeni bir
   doğrulayıcıdır; raporda ayrı anılmalı.

**B_cal ilk sonuçları** (dosyadan okundu; otomatik vekil, 635 görüntü, keşif amaçlı): LCR-A net +1,01 [0,10; 1,98], 16 düzeltme/6
kayıp; LCR-A+ net +1,91 [0,30; 3,58], RUOR −1,12 [−1,95; −0,28], 50/31. CIDEr farkları sıfırı içeriyor. Hakemlik yönü umutlu;
çok sayıda varyant aynı 635 görüntüde denendiği için validation'dan önce "kazandı" denmez.

## 4. Yeni fikirler (beklenen değer / emek sırasıyla)

T4 süresi yalnız eğitim gerektirenlerde verildi (koşu başına ~15 dk). Çıkarım süreleri ölçülmedi. Hepsinde ayar **B_fit** içinde
yapılmalı, B_cal yalnız karar için bir kez kullanılmalı.

### Y1. Risk farkıyla caption seçimi (en iyi değer/emek)
- **Mekanizma.** Tek düzeltmeyi kabul/ret etmek yerine aday havuzu kur: taslak, B1, LCR-G, LCR-A+, beam'in diğer cümleleri, varsa
  LCR-T. Taslağa göre beklenen kazancı en yüksek olanı seç; kazanç ≤ 0 ise taslak kalır.
- **Formül.** d taslak, P_c = P(iddia destekli), ℓ̄ kelime başına log-olasılık:
  `ΔU(y) = Σ_{c∈y∖d}(2P_c − 1) − Σ_{c∈d∖y}(2P_c − 1) + λ[ℓ̄(y) − ℓ̄(d)]`, `ŷ = argmax_y ΔU(y)`.
- **Dayanak** *[Makale]*. TLC-L aday seçimiyle COCO'da halüsinasyonu göreli %30 azaltıyor. Self-Validation (arXiv 2601.22451)
  Best-of-10 seçimle LLaVA-7B'de CHAIRi'yi 15,4'ten 7,3'e indiriyor. HaloProbe de iyi adayın çoğu kez dağılımda zaten bulunduğunu
  savunuyor.
- **Neden bizde** *[Çıkarım]*. Eğitim istemez. Silinen, eklenen ve korunan iddiaları aynı birimde tartar; ikili yeniden denetimin
  attığı yararlı adayları geri kazanabilir.
- **Risk.** En büyüğü seçmek P'nin fazla iyimser olduğu adayı kayırır; taslakta uydurulan P yeni cümlelere taşınmayabilir. P,
  B_fit *aday* iddialarıyla yeniden uydurulmalı.
- **Maliyet.** Eğitim yok; aday başına BLIP geçişi ve Look/Check.
- **Ablation.** Yalnız ℓ̄; yalnız captioner P'si; yalnız detektör P'si; λ = 0; havuzdan tek tek kaynak çıkarma.
- **Çürütür.** LCR-A+'a göre net farkın GA'sı sıfırı içerirse, ya da kazanç yalnız iddia sayısı azaldığı için gelirse.
- **Yenilik.** Düşük; TLC ve Self-Validation'a atıfla uygulama.

### Y2. Look bölgesini söndürme testi: "bu kelime o bölgeden mi geliyor?"
- **Mekanizma.** Look'un kutusunu görüntüde nötr griyle kapat, aynı önekte kelimenin olasılığını tekrar ölç. Aynı alanlı, başka
  yerdeki bir kutuyu kapatmayla karşılaştır. Farkı LCR-A'ya beşinci özellik olarak ekle.
- **Formül.** `g_R(c) = [log p(w_c|I) − log p(w_c|I∖R_Look)] − ort_j [log p(w_c|I) − log p(w_c|I∖R_j)]`, |R_j| = |R_Look|.
- **Dayanak** *[Makale]*. CADMP (arXiv 2609.02028) dikkat bölgesini maskeleyip olasılık düşüşünü sınıflandırıcıya veriyor;
  COCO-Caption'da en iyi rakibinden 4,6–8,4 puan yüksek AUROC (tüm yöntem; yalnız maske teriminin payı değil). See or Guess'in
  müdahalesi de aynı mantıkta.
- **Neden bizde** *[Çıkarım]*. `vis_gain` görüntüyü ortalama görüntüyle değiştiriyor; nadir kelime ile gerçek görsel desteği
  karıştırabilir (uydurulan modelde ağırlığı negatif). Yerel ve kontrollü fark daha temiz olabilir. Ayrıca Look ilk kez karara
  detektörden bağımsız bilgi katar.
- **Uyarı.** ViT çıkış yamalarını maskelemek yetmez, bilgi diğer yamalara yayılmıştır; piksel maskesi ve yeniden kodlama esas alınmalı.
- **Maliyet.** Eğitim yok; iddia başına en az iki ek görüntü kodlaması ve decoder geçişi.
- **Ablation.** Kontrol kutusuz; rastgele kutu; OWLv2 kutusu (B3); yama maskesi ve piksel maskesi.
- **Çürütür.** B_cal'da AUROC artışının **görüntü kümeli** GA'sı sıfırı içerirse; ya da rastgele kutu Look kutusu kadar iyiyse
  (o zaman Look yeri değil, genel duyarlılık ölçülüyor).
- **Yenilik.** Orta-düşük. Fark: eş alanlı kontrol ve dış detektörle birleştirme; CADMP mutlaka anılmalı.

### Y3. Kelime yuvasında Bayes ikamesi
- **Mekanizma.** Çelişen kelimeyi yalnız yasaklamak ya da Check'in tek ikamesini yazmak yerine, o yuvadaki bütün sözlük
  sınıflarını captioner öncülü ve bölge kanıtıyla birlikte puanla; en iyisini yaz ve devam et.
- **Formül.** `ĉ = argmax_c log p_cap(c|önek, I) + λ·LLR_c`, `LLR_c = log[p(s_c(R)|c var) / p(s_c(R)|c yok)]`. LLR, B_fit'te sınıf
  türü başına tek boyutlu lojistikle kestirilir. ĉ taslak kelimeyse hiçbir şey değişmez.
- **Dayanak** *[Makale]*. MARINE iki dağılımı log uzayında birleştirir; HaloProbe iç kanıt ile öncülü Bayes kuralıyla ayırır.
- **Neden bizde** *[Çıkarım]*. B1 yalnız 10 desteksiz iddiayı düzeltti: ikame az. LCR-A+ çoğu zaman yerine ne geleceğini bilmeden
  yasaklıyor. `surfboard` yerine `frisbee`yi önerecek bilgi iki modele dağılmış olabilir. İki kaynak aynı görüntüyü gördüğü için
  bağımsız değildir; λ < 1 beklenir.
- **Maliyet.** Eğitim yok; önbellekteki skorlar ve yuvada bir decoder geçişi. Çok parçalı kelimeler dizi olarak puanlanmalı.
- **Ablation.** λ = 0; yalnız LLR; S4 ikamesi; bölge yerine görüntü geneli maksimum.
- **Çürütür.** Değiştirilen yuvalarda ikamenin referansta geçme oranı S4 ikamesini ve λ = 0'ı geçmezse.
- **Yenilik.** Orta-düşük; "calibrated detector–captioner fusion at the object slot" diye yazılabilir.

### Y4. İki yönlü CEM: güvenilirse izle, değilse etkilenme
- **Mekanizma.** CEM yalnız "kanıta uy" diyor. İkinci terim ekle: kayıt güvenilmezse o kelimede dağılım, kayıt yokmuş gibi kalsın.
- **Formül.** r = kaydın doğru olma olasılığı; B_fit'te `keep` ve `remove` için ayrı, |s−τ|'dan kestirilir. E∖c, c kaydı silinmiş kanıt:
  `L = CE + β·r·max(0, m − Δ_c) + γ·(1−r)·KL(sg[p(·|E∖c)] ‖ p(·|E))`, yalnız c kelimesinin konumunda; sg gradyanı durdurur.
- **Dayanak** *[Makale]*. KAFT ilgisiz bağlamda modelin kendi yanıtını hedefliyor; CARE (EMNLP 2025) güvenilmez bağlamda iç bilgiye
  dönmeyi öğretiyor. RobustCap ve ViECap küçük captioner'da kopyalama riskini gösteriyor.
- **Neden 3.000 görüntüyle** *[Çıkarım]*. Yalnız kanıt yolu eğitiliyor ve her görüntü birkaç denetimli müdahale üretiyor. Ama r'nin
  kestirildiği `remove` sayısı az; aşırı uyum riski gerçek.
- **Maliyet.** Üç koşu, ~45 dk T4: tek yönlü (κ), tek yönlü (r), iki yönlü (r). Ek geçiş koşuyu uzatır. Tohum tekrarıyla ~90 dk.
- **Ablation.** γ = 0; r yerine κ; r = 1; r'yi örnekler arasında karıştırma.
- **Çürütür.** Gerçek S4 `remove` kayıtlarında yanlış silmeler azalmazken doğru silmeler de azalırsa: model ayırt etmeyi değil,
  yalnız kanıtı duymamayı öğrenmiştir. Karıştırılmış r aynı sonucu verirse güven terimi gereksizdir.
- **Yenilik.** Beş fikir içinde en yükseği, ama ilke KAFT/CARE'dendir; "captioning için iddia düzeyinde, detektör güveniyle" denir.

### Y5. Silme yerine genelleme
- **Mekanizma.** Belirsiz kelimeyi üst sınıfına çıkar: `frisbee → toy`, `suit → clothes`. Üç eylem: koru, genelle, sil.
- **Formül.** a = üst sınıf, g ∈ (0,1) bilgi değeri: `koru: 2P_c − 1`, `genelle: g(2P_a − 1)`, `sil: 0`; en büyüğü. P_a, alt sınıfların en
  yüksek detektör skorundan kalibre edilir ve P_a ≥ P_c zorlanır.
- **Dayanak** *[Makale]*. Hierarchical Selective Classification (NeurIPS 2024) güven yetmeyince ağaçta yukarı çıkıyor.
  Sınıflandırmada doğruluk–özgüllük ödünleşimi eskidir (Deng ve ark., CVPR 2012; içerik okunmadı).
- **Neden bizde** *[Çıkarım]*. Giysi türü en zayıf yerimiz ve hatalar çoğunlukla aynı üst sınıf içinde.
- **Maliyet.** Eğitim yok; elle küçük bir üst sınıf tablosu.
- **Ablation.** Yalnız sil/koru; g ∈ {0,25; 0,5; 0,75}; yalnız giysi.
- **Çürütür.** İnsan etiketinde genellenen kelimeler doğru ama CIDEr anlamlı düşüyorsa.
- **Uyarı.** RUOR ve CHAIR üst sınıfı çoğu zaman saymaz, yani metrik **bedavaya** iyileşir. Ayrı satır ve insan kontrolü olmadan
  kazanç diye yazılamaz. Bu yüzden son sırada.

### Cumartesi sabahına kadar önerilen sıra *[Çıkarım]*
1. GPU'suz: LCR-A için yalnız-captioner AUROC ve |s−τ| ile silme isabeti ilişkisi. Raporun iddiasını bunlar belirler.
2. Y1; ardından Y2'nin yalnız AUROC testi. AUROC artmıyorsa Y2 orada durur.
3. T4'te zaten planlı CEM ve `κ = 1`. |s−τ| isabeti öngörüyorsa ve süre kalırsa Y4.
4. Y3, Y1'in havuzuna bir aday kaynağı olarak girebilir. Y5 gelecek çalışma.

**Kanıt yönlendirmesi uyarısı** *[Makale]*. arXiv 2606.10298, bağlam ağırlığını 1'in üstüne çıkarmanın (bizde w > 1) yanlış bağlamın
hatasını koruyup büyüttüğünü gösteriyor. *[Çıkarım]* S4 silmelerinin yarıdan fazlası yanlış olabilecekken w ∈ {2, 3} riskli; w < 1
de denenmeli. Bu, protokole sonradan eklenmiş diye kaydedilmelidir.

## 5. Okuma düzeyi

"Bölüm okundu" = tam metin indirildi, ilgili yöntem/sonuç bölümleri okundu. Hiçbir makale baştan sona okunmadı, hiçbir sonuç
yeniden üretilmedi.

- **Bölüm okundu:** See or Guess (§3–5), S-VCO, Miao 2021, KAFT, RPO, PRISM, HALVA/DPA, COAD, DeFacto, SENTINEL (§3.1, A.2, B.4),
  REVERSE (§3–4), CGD, 2510.27164 (§3), To Trust or Not (§3–5), ClashEval, SABER, GEASS (§1–3), HaloProbe (§2–3), TLC (§3–4),
  Self-Validation (§3), CADMP, 2606.10298 (§3–4), MARINE (§4), RobustCap (§4–5), ViECap (§4), CARE (§3), Context-DPO (§3), VisER (§3).
- **Yalnız özet, giriş veya hedefli pasajlar:** mDPO, A Stitch in Time, Visual Evidence Prompting (hata analizi, Ek E), ConfLVLM, JAMES,
  EAZY, Hierarchical Selective Classification, CoCoA, AdaCAD, CAD.
- **Yalnız arama sonucu/özet:** EVER, Suzgun 2023 (MBR).
- **İçerik kontrol edilmedi:** Deng 2012 (yalnız künye); MetaToken, Woodpecker ve Anderson 2017 (önceki proje notlarına dayanıyor).
- **Künye notları.** arXiv 2605.01733'ün güncel kaydındaki başlık *Query-Dependent Use of Generated Descriptions for Reliable Visual
  Question Answering*; okuduğumuz PDF'in başlığı GEASS idi. ViECap, TLC ve CARE sayfa numaraları yayıncı sayfası ile Crossref
  arasında farklı; BibTeX'te CVF/ACL değerleri kullanıldı. arXiv olarak verilenlerin hakemli yayını doğrulanamadı.

## 6. Kaynaklar

| Anahtar (`refs_new.bib`) | URL |
|---|---|
| cao2024see | https://doi.org/10.1145/3664647.3681458 (arXiv 2408.16809) |
| wu2025symmetrical | https://aclanthology.org/2025.acl-long.1462/ |
| wang2024mdpo | https://aclanthology.org/2024.emnlp-main.460/ |
| miao2021prevent | https://aclanthology.org/2021.acl-long.268/ |
| li2023large | https://aclanthology.org/2023.findings-acl.112/ |
| longpre2021entity | https://aclanthology.org/2021.emnlp-main.565/ |
| yan2025rpo | https://aclanthology.org/2025.acl-long.261/ |
| bi2025context | https://aclanthology.org/2025.findings-acl.536/ |
| choi2025conflict | https://aclanthology.org/2025.emnlp-main.1371/ |
| xu2026prism | https://arxiv.org/abs/2604.01682 |
| sarkar2025mitigating | https://arxiv.org/abs/2405.18654 |
| tan2026causal | https://arxiv.org/abs/2602.21441 |
| xu2025defacto | https://arxiv.org/abs/2509.20912 |
| li2025visual | https://aclanthology.org/2025.acl-long.205/ |
| fei2023transferable | https://arxiv.org/abs/2307.16525 |
| li2024understanding | https://aclanthology.org/2024.acl-long.503/ |
| peng2025mitigating | https://arxiv.org/abs/2507.12455 |
| wu2025generate | https://arxiv.org/abs/2504.13169 |
| varshney2023stitch | https://arxiv.org/abs/2307.03987 |
| kang2023ever | https://arxiv.org/abs/2311.09114 |
| deng2024seeing | https://arxiv.org/abs/2402.15300 |
| anderson2017guided | https://aclanthology.org/D17-1098/ |
| lee2025generating | https://arxiv.org/abs/2510.27164 |
| huang2025trust | https://arxiv.org/abs/2410.14675 |
| wu2024clasheval | https://arxiv.org/abs/2404.10198 |
| zhu2026trust | https://arxiv.org/abs/2605.18792 |
| li2026query | https://arxiv.org/abs/2605.01733 |
| zohrabi2026haloprobe | https://arxiv.org/abs/2604.06165 |
| petryk2024simple | https://arxiv.org/abs/2305.07021 |
| bucciarelli2026text | https://arxiv.org/abs/2612.04517 |
| khandelwal2025cocoa | https://aclanthology.org/2025.emnlp-main.348/ |
| wang2025adacad | https://aclanthology.org/2025.naacl-long.581/ |
| shi2024trusting | https://aclanthology.org/2024.naacl-short.69/ |
| li2025towards | https://aclanthology.org/2025.emnlp-main.576/ |
| zhao2025mitigating | https://proceedings.mlr.press/v267/zhao25j.html |
| jiang2026context | https://arxiv.org/abs/2606.10298 |
| liu2026countering | https://arxiv.org/abs/2601.22451 |
| wen2026detecting | https://arxiv.org/abs/2609.02028 |
| hasanebrahimi2026viser | https://aclanthology.org/2026.emnlp-main.2645/ |
| suzgun2023follow | https://aclanthology.org/2023.findings-acl.262/ |
| goren2024hierarchical | https://arxiv.org/abs/2405.11533 |
| deng2012hedging | https://doi.org/10.1109/cvpr.2012.6248086 |

Woodpecker `refs.bib`'te zaten var (`yin2024woodpecker`). MetaToken'ın künyesi `docs/LITERATUR_TARAMASI.md`'dedir; burada
yeniden doğrulanmadığı için BibTeX'e eklenmedi. EAZY (arXiv 2503.07772, ICCV 2025) tarandı ama önerilen atıflar arasında değil.

## Ek (2026-12-24): öğrenilmiş Check ve "Yeniden anlatma"nın akrabaları
Okuma: web-fetch alt ajanı; TLC, HaloProbe ve CLOSE'un ilk üçte biri kelimesi kelimesine, kalanı özet. Rapora girecek sayılar PDF'ten yeniden doğrulanmalı.
- **TLC** (Petryk ve ark., [2305.07021](https://arxiv.org/abs/2305.07021)): B ışın adayı içinden, bütün nesne kelimelerinin güveni eşiği geçen ilk cümleyi seçer. Güven captioner'ın kendi softmax'ı (TLC-A) ya da öğrenilmiş baş (TLC-L). Dış detektör ve beklenen kazanç hesabı bulunmadı. **"Yeniden anlatma"ya en yakın iş; kıyas satırı olarak kondu (`tlc`).**
- **HaloProbe** (Zohrabi ve ark., [2604.06165](https://arxiv.org/abs/2604.06165)): iç dikkat + logit + konum/tekrar; dengelenmiş sınıflandırıcı × önsel; ışın adaylarını puanlar ya da GPT-5 ile siler. Dış detektör yok, gizli durum bulunmadı.
- **CLOSE** (Wang ve Lai, [2611.28589](https://arxiv.org/abs/2611.28589)): gizli durumdan doğrusal puanlayıcı, etiketsiz öz-eğitim, işaretlenen nesneyi geri sarıp yeniden yazdırır. Dış detektör yok; yalnız çıkarır.
- **Bizim dar farkımız** (düzeltme 24 Aralık 18:10: kapının marjı Look'un yerinden değil bütün görüntüden): (1) captioner'dan ayrı bir detektörün kanıtı; (2) yalnız şüpheli taslağa dokunma; (3) çıkan ve giren nesneyi tek beklenen-kazançla tartma. Aday seçmenin kendisi yeni değil.
- **VGD** ("Hallucinations Leave a Grounding Signature", [2607.27823](https://arxiv.org/abs/2607.27823)): captioner'ın kendi dikkat kütlesi + güveninden seyrek lojistik doğrulayıcı; riskli nesnede KV önbelleğini geri sarar, kelimeyi ve eş anlamlılarını yasaklayıp devamı yeniden yazar. LLaVA-1.5: CHAIRi 15,4 → 9,7. Eşik, doğru nesnelerin %90'ını tutacak biçimde. Az yanılan Qwen2-VL'de kapsam daha çok düşüyor (68,4 → 55,6).
- **Self-Validation** ([2601.22451](https://arxiv.org/abs/2601.22451)): N = 3–10 örnekten, nesnelerinin bağlamsız güveni en yüksek olanı seçer (CHAIRi 15,4 → 7,3) ya da şüpheli cümleleri atıp yeniden yazdırır. Şüphe koşulu yok: her görüntüde seçer.
- **İkisinde de bulunmayanlar:** dikkatin detektör kutusuna eşlenmesi, dış detektör marjı, örneklerde geçme payı, küçükten büyüğe düzeltme basamakları, rastgele-müdahale ve yanlış-yer kontrolleri, kör değerlendirme, kazancı hata oranından önceden hesaplayan kural.
- **Kuralımız için bağımsız ipucu:** VGD'de ve CLOSE'da aynı müdahale, az yanılan modelde daha çok doğru nesne götürüyor. İkisi de bunu gözlem olarak bırakıyor; kuralımız (U = 100c[π·TPR·a − (1−π)·FPR·b]) açıklıyor. *[Çıkarım]*
- **Yazım sonucu:** "Doğrulayıcı + yeniden yazdırma" ve "örneklerden seçme" bizim buluşumuz diye sunulmayacak. Savunulabilir katkı: (i) captioner'dan bağımsız detektör kanıtı ile örnek payının birleşimi (Look'un yeri Check'e ölçülebilir katkı vermiyor), (ii) kontrollü (rastgele / yanlış yer) ölçüm, (iii) en küçük müdahaleden yeniden anlatmaya basamaklar, (iv) ne zaman kazandıracağını önceden söyleyen kural ve eşiği.
Okuma düzeyi: ikisinin de yaklaşık yarısı kelimesi kelimesine; sayılar rapora girmeden PDF'ten doğrulanmalı.

### Kapalı döngüye en yakın çalışmalar (2026-12-24; arXiv kayıtlarından doğrulandı, makaleler baştan sona okunmadı)
- **REVERSE**, "Generate, but Verify" (Wu vd., 2504.13169): tek görüntü-dil modeli kendi üretimini denetleyip geri dönerek yeniden örnekliyor. Denetçi üreticinin **kendisi**; bizde ayrı, insan etiketli bir göz.
- **HaloProbe** (Zohrabi vd., 2604.06165): adayları halüsinasyon skoruyla ışın aramasında seçiyor; skor üreticinin iç durumundan.
- **Self-Validation** (Liu vd., 2601.22451): nesnenin varlığını modelin kendisine dil önyargısız sorduruyor.
Yani "üret, denetle, tekrar üret" fikri yeni **değil**; ayrımımız: ayrı gözün her nesneyi (taslakta ve düzeltmede aynı ölçütle) denetlemesi, yerin altyazıcının dikkatinden gelmesi ve kazanç kuralı.

## Eylem adımı (2026-12-25 01:49; iki standart arama, yalnız arama özetleri okundu, makaleler henüz okunmadı)
- **Verb Mirage** (arXiv 2412.04939; AAAI 40(12), 10349–10357): çok kipli büyük modellerde fiil halüsinasyonu yaygın ve nesne için önerilen ucuz çareler yetmiyor; kendi ince ayar tabanı da "tatmin edici olmaktan uzak". Eylem adımımızın motivasyonu; rapora girmeden önce makale okunacak.
- Yakın düzelticiler: SC-Captioner (2508.06125; nesne/özellik/ilişki ödüllü RL), CapMAS (2412.15484; önermelere bölüp doğrulatma), R-CoV (2604.20696; nesne, özellik), VFC (NVIDIA; dedektör + VQA).
- "Söylenmeyen fiil olumsuz değil, yalnız dışlayan fiil olumsuz" hedefiyle aynısı bu iki aramada **çıkmadı**; bu, yenilik iddiası için yeterli tarama değildir (eksik etiketli öğrenme literatürü ayrıca taranmalı).
- **Verb Mirage okundu (v3; yarısı sözcüğü sözcüğüne, kalanı özet):** soru-cevapla ölçüyor (HICO, CharadesEgo); olumsuz fiil "nesneye yakışan ama görüntüde yapılmayan", doğrulanmış yokluk değil; eğitimsiz çareler (OPERA, VCD, Nullu) işe yaramıyor; LoRA ince ayarıyla LLaVA evet/hayır doğruluğu 52,16 → 78,48. **Altyazı düzeltmiyor.** Yazarlar: Wang, Liu, Zhang, Wu, Zhou Fang, Yifan Fang, Pu, Lu, Li (AAAI 40(12)).
- **SC-Captioner okundu (v1, 2025-08):** nesne/özellik/ilişki; doğruluk insanca iyileştirilmiş altyazılara göre; düzeltmenin **sağlam olanı ne sıklıkta bozduğu raporlanmıyor** (bizim U ve hakem tam bunu ölçüyor). Eylem ayrı bir kategori değil.

## Ana iddiaya en yakın iki çalışma (2026-12-25 06:29)
1. **Rohrbach, Hendricks, Burns, Darrell, Saenko, "Object Hallucination in Image Captioning" (arXiv 1809.02156, 2018; metin PDF'ten okundu, §2.2):** CHAIR'i tanıtan makale, "image consistency" için **COCO nesnelerinde çok etiketli bir sınıflandırıcı** eğitiyor (etiketler CHAIR'deki gibi), altyazıcının görüntü özelliklerini paylaşıyor. Yalnız **hataların nedenini incelemek** için; cümle düzeltmiyor. → Bizim Check'in doğrudan atası; **atıf zorunlu**, "nesne sınıflandırıcısıyla denetleme fikri bizim" denemez.
2. **Bucciarelli, Zhang, Salihu, Cornia, Baraldi, Liu, "When Text Lies, Patches Don't" (arXiv 2612.04517, 2 Aralık 2026; ilk ~40 bin karakter sözcüğü sözcüğüne, kalanı özet):** JAMES, çok kipli büyük modellerin iç durumları üstünde lojistik regresyon; 500 COCO görüntüsü (25–4.000 arası denenmiş, 100 görüntüde AUROC %89,8–94,5; ana tabloda %92,3–95,6). **Yalnız tanıma**, düzeltme yok. → "**Az etiket yeter**" iddiası tek başına bizim yeniliğimiz değil.
**Rapordaki dürüst konum:** yeni olan sınıflandırıcı ya da az etiket değil; (a) yazıcı sabitken yalnız Check'i değiştirip **onarımın net kazancını** ölçmek (dedektör, aynı omurga eğitimsiz, 1 bin–79 bin etiket), (b) onarımı aynı Check'le yeniden denetlemek, (c) sonucu nesne ölçütüne değil iki ayrı model ailesinden kör hakeme dayandırmak, (d) Check'i beş altyazıcıya takmak. Bu birleşimin aynısına yapılan aramalarda rastlanmadı; "ilk" denmeyecek.
Tarama sınırı: iki standart arama + iki makale. refs.bib'e eklerken yazar/venue ayrıca doğrulanacak.

## 2026-12-26 — Hazır görsel-dil modeli tanık olarak (web araması; PDF'ten doğrulanmadan sayı alma)
- **HalDec-Bench** ([2603.15253](https://arxiv.org/abs/2603.15253), [2511.20515](https://arxiv.org/abs/2511.20515)): insan işaretli gerçek altyazı hataları; tanık olarak Qwen-2.5-7B ortalama AUROC ~62, en iyi açık model ~69; güçlü altyazıcının hatası daha zor bulunuyor. Bizdeki .92 ile fark: cümlelerimiz kısa, yazıcımız zayıf (hatalar kolay), etiket yapay zekânın.
- **VQAScore** ([2404.01291](https://arxiv.org/abs/2404.01291), ECCV 2024): "bu cümle görüntüye uyuyor mu?" sorusunda P(Yes) = uyum puanı. Bizim sorumuzun atası, atıf şart.
- **REVERSE** ([2504.13169](https://arxiv.org/abs/2504.13169)): aynı model üretir, denetler, geri sarar. **Self-Validation** ([2601.22451](https://arxiv.org/abs/2601.22451)): adayları nesne nesne denetleyip seçer.
- Tanık sürümü sabitlenecek: Qwen/Qwen3-VL-8B-Instruct @ 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b (Apache-2.0).
