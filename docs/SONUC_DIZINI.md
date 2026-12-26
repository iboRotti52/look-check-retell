# Sonuç dizini (2026-12-25 04:37) — rapora girecek her sayının kaynağı
Rapor sayıları buradan **elle kopyalanmaz**; betikler JSON'dan üretir. Test verisi (coco0–4, Flickr8k test) **açılmadı**.

## Sistem (dondurulacak)
BLIP taslak → gerçek olmayan kelimeyi tamamla (spelling.py) → **Check:** göz (tagger.py), en az inanılan COCO nesnesi, P < 0,5 → **Look:** dikkatten yer → **Retell:** yere bakıp sürdür / kes / 50 cümle; aynı Check hepsini denetler → eylem adımı (verb_system.py): ?fiil < 0,2 ve inanılan rakip → rakipten sonra sürdür. Birleştiren: lcr_rows.py. Final: exam.py, run_exam.sh, run_exam_setup.sh, pack_final.sh.

## Ana bulgular
| Bulgu | Sayı | Kaynak | Sınır |
|---|---|---|---|
| Yanlış nesne azalıyor (dev, 2.000) | CHAIR_i 4,15 → **1,68**; U **5,25** [3,95; 6,60]; CIDEr 1,034 → 1,053 | exam_dev.json | dev birkaç kez okundu |
| B0+ (kanıtsız eğitim) | CHAIR_i 3,97; U 1,05 [−0,95; 2,95] | exam_dev.json | |
| Önerideki eğitilmiş Retell (CEM+) | CHAIR_i 3,51; U −0,90 [−2,80; 1,05]; CIDEr 1,009 | output/reh_exam/results/lcr_exam_rehearsal.json | tek tohum |
| Kör hakem, COCO dev | **200/25/75** (beam 117/16, GIT 83/9); olmayan nesne 133 → 40 | final_read_beam_git.json | yapay zekâ hakem; yalnız değişen cümleler (%9 / %6) |
| Kör hakem, Flickr8k validation | **139/22/40**; nesne 94/3, eylem 45/19; olmayan nesne 104 → 21 | final_read_flickr.json | aynı |
| İkinci hakem (Astra, 100 görüntü) | 68/12/20; yön uyumu 68/68; kappa 0,81 | second_judge.json | insan değil |
| **Check'i ne çalıştırıyor** | AUROC: OWL 0,80; eğitimsiz omurga 0,84; 1k 0,95; 4k 0,97; 16k 0,99; 79k 0,99 | eye_curve.json | öğretmen = ölçütün tanımı |
| **Yalnız Check değişince U** (dev beam) | OWL 1,55; eğitimsiz 1,60 (= yalnız kelime 1,60); 1k 3,03 (2,90–3,15); 4k 4,88 (4,75–4,95); 16k 5,32 (5,25–5,40); 79k 5,50 (5,40–5,60) | eye_curve_system.json | 3/3/3/2 tohum; eylem adımı yok; her göz cocofit'te kalibre |
| Modele öğretilen kanıt dinleniyor (H4) | doğru ad %38 / söylenmeden %22 / yalan %0 | told_result_fit.json | cocofit, CEM+ |
| Beş altyazıcı, bitmiş sistem (dev) | CHAIR_i: bizim 4,15 → 1,68; GIT 3,45 → 1,37; ViT-GPT2 4,34 → 1,21; BLIP-L 3,38 → 1,64; BLIP-2 2,48 → 1,46; U 5,25 / 3,95 / 5,20 / 1,95 / 0,70 (sonuncusu kesin değil) | captioners.json | son üçünde ayar yapılmadı |
| **Check takılabilir** (her altyazıcı kendi onarımını yazar) | U: GIT 3,20; ViT-GPT2 4,45; BLIP-L 2,50; BLIP-2 0,95 [0,15; 1,90]; Astra hakem 83/18/25, olmayan nesne 67 → 12 | own_writer.json, final_read_own.json | bizim yazıcıdan üstün değil (−0,18 [−0,53; 0,18]) |
| **Seçilmemiş cümlelerde** hata (rastgele 200) | en az bir hata %25,0 → **%19,0**; 13 temizlendi, 1 bozuldu; kalan: nesne 15, eylem 12, sayı 12, özellik 4, bozuk 4 | all_random.json | tek yapay zekâ okuyucu (Astra) |

## Olumsuz bulgular (raporda yer alacak)
- **Look:** yeniden sıralamaya üstünlük yok (25/20, 21/25); @no_look, @elsewhere farkı ~0; liste dışı sınav 78/58, p = 0,10 (look_words_result.json); "ad bu şeye mi ait" 0,63'e dedektör yeri 0,67 (look_fit.json).
- **U yanıltabilir:** doğru adı söyle U +0,97, hakem 23/42 (tell_rows_fit.json, judge_tell_fit.json).
- **Kanıt eğitimde görmezden geliniyor:** eşli eğitim farkı 9,6 puan < 25.
- **Kazancı önceden bilme kuralı** aynı kaynağı kopyalayan rakibi geçmiyor (0,80'e 0,75); yeni altyazıcılarda 0/3 (eye_law_dev.json).
- **Rakip fiil sorusu** ayırmada üstün değil (0,853'e 0,871); onarıma adı verdiği için gerekli.
- **Üçüncü göz** (LVIS): sınav AUROC 0,86, kapsam %1 → eklenmedi (thing_exam.json).
- Sayı düzeltme, tek kelime değiştirme (11/65), "yalnız fiili değiştir" (35/36, 33 bozuk).

## Kontroller (dev beam U): sistem 5,25; tek havuz 5,55; başka yer 5,30; Look'suz 5,20; yalnız yeniden sıralama 5,15; yalnız kesme 2,10; yalnız kelime 1,55; kelime adımsız 3,65; rastgele kelime −1,30 (exam_dev.json)
## Kendi hatalarımız, düzeltildi: 87/13 eski sıraya aitti; "BLIP dosyası bozuk" yanlıştı; "Look dedektörden iyi (%69/%54)" haksız kıyastı; eylem kontrolleri karışıktı; "swim trunks" eylem sanılıyordu.

## İddia sınırı
CHAIR makalesi (2018) aynı türden sınıflandırıcıyı çözümleme için eğitmişti; JAMES (Ara 2026) az etiketle tanımayı gösterdi. Bizim katkı: sabit yazıcıda Check'i değiştirip onarım kazancını ölçmek + yeniden denetim + iki aileden kör hakem + beş altyazıcı. Ayrıntı: docs/LITERATUR_RETELL_FINAL.md, son bölüm.

## DÜZELTMELER (25 Aralık sabah; bunlar yukarıdakilerin yerine geçer)
- **Birincil test:** LCR − @words (U farkı) > 0; dev 3,70 [2,55; 5,00]. U 5,25'in 1,55'i yazım + eylem adımından.
- **Eğri:** eğitimsiz omurga, nesne başına eşik 3.000 etiketli görüntüyle ayarlanınca AUROC 0,94, U ~3,1: 1.000 görüntüyle eğitilmiş göz kadar. Eğitimin açık üstünlüğü 4.000'den sonra. Her kol kalibrasyonda ayrıca 3.000 etiketli görüntü kullandı.
- **H4:** doğru ad − yalan 38 puan (tuttu), doğru ad − söylenmemiş 16 puan (öneride 25: tutmadı).
- **Flickr8k, seçilmemiş cümle:** hata %26,8 → %24,9 (COCO %25 → %19).
- **CEM+ ana yazıcı olarak:** kör hakem 21/54, bırakıldı; "berabere" sözü geri alındı.
- **Son adım once.py** ("X and X" → "X"): 69/0/3.
- **Look, renk/giysi:** hangi giysi kastedildi 0,77 (dedektör 'shirt' 0,44; 'red shirt' 0,74, berabere); yanlış rengi ayırmada yer bilgisi olmayan iki rakip daha iyi (0,76 ve 0,84'e 0,69). Look = açıklama + ölçüm, onarım katkısı yok (explore/flickr/look/).
- **Check yalnız Flickr8k ile:** AUROC 0,830 (sık nesne 0,944, nadir 0,737); cocodev U -18,15 (zararlı); Flickr8k validation hakemi bekliyor (flickr_eye.json).
- **LİTERATÜR (explore/dalga2/literatur/NOT.md, new_refs.bib 22 kayıt; rapora girmeden her atıf sayfasından bir kez daha doğrulanır):** En yakın iş **CEBC (Mishra vd., ACL 2026)**: altyazıcının kendi adayları + dış tanık her nesneyi denetliyor, eşik küçük etiketli kümeden → mutlaka atıf; "kendi cümleleri arasından dış denetçiyle seçme" bizim diye YAZILMAZ. Kazanç kuralı bilinen aritmetik (Reitich 2026; Yang vd. EMNLP 2025; Vickers & Elkin 2006). Sessizlik ≠ yokluk: Misra CVPR 2016. Dikkat yeri onarıma katmıyor: Brady 2026 doğruluyor, Liu ICLR 2026 aksini söylüyor. Ölçüt–hakem ayrılığı: THumB 2022, CapArena 2025. Bizim olabilecekler ("ilk" demeden): yazıcı sabit, yalnız tanık değişince onarım kazancı eğrisi; onarım içinde yer kontrolleri; iyi/kötüyü birlikte kör hakem; tek Check beş altyazıcıda.
- **İNSAN ETİKETİNE KARŞI (M-HalDetect, 434 görüntü):** insanların işaretlediği hataların yalnız ~%25'i olmayan COCO nesnesi; gözümüz insanlara karşı AUROC yalnız **0,64–0,65** (COCO'nun kendi doğrusu da aynı). 0,99 daima "COCO tanımına göre" diye yazılır.

## GÜNCEL SİSTEM (25 Aralık 11.03'ten itibaren; yukarıdaki "bugünkü sistem" = "chain" satırı)
taslak → Check (sözcük / nesne / eylem) → sözcük ya da nesne şüphesi: **tek onarım** (50 kendi cümle + Look'un yeniden yazımı; Check'in inandıklarından fotoğrafa en çok yakışan; one_repair.py) · yalnız eylem şüphesi: rakip fiille sürdürme → once.py.
- cocodev (score_rows.json): bizim U 5,90 [4,35; 7,45], CHAIR_i 4,15 → 1,71, CIDEr 1,062; GIT U 4,20, 3,45 → 1,37. @words'e +4,35 [2,95; 5,80]; düz yeniden sıralamaya +0,95 [0,40; 1,55] (GIT +0,50 [0,15; 0,90]); Look'suz +0,05.
- Kör Claude hakemleri, eski zincire karşı: cocodev taze 123: nesne 26/13; Flickr8k validation 179: 66/45, +0,20 [0,03; 0,37]. Taslağa karşı Flickr8k 120/22, olmayan nesne 74 → 11.
- 200/25 ve 139/22 ESKİ zincirin hakem sonuçlarıdır; yeni sistem için test hakemi verecek.
- Sayılar: "a" sayı iddiası değil (düzeltme 32/34), "two" öyle (17/3; eski tur 15/2); sisteme girmedi.
- **ÖZE DÖNÜŞ BULGUSU: Check yalnız Flickr8k ile eğitilince Flickr8k'da kör hakem 123/16** (olmayan nesne 115 → 15; COCO gözünün şüphelerinin %94'ünü yakalıyor, ek şüphelerde 36/13). COCO'da ise U −18: kendi alanında yetiyor, dışında zararlı.
- **KİŞİ SORUSU (yalnız Flickr8k ile eğitilen ikinci göz): 45/15**, yanlış kişi/nesne 36 → 13 (Flickr8k validation, 79 cümle, kör Claude). Finalin "yalnız Flickr8k" satırı (LCR@own_data) = eşya gözü (123/16) + kişi sorusu; own_data.py. Sıra: eşya şüphesi önce.
- **KİŞİ SORUSU ANA SİSTEMDE: 83/2** (COCO 59/2, Flickr8k 24/0; yanlış kişi 78 → 8); person_word.py, yeni model ve ayar yok. U/CHAIR'e yansımaz.
- **EĞİTİLMİŞ RETELL (önerinin ana sorusu; rt.py, "iki cevap tek yerde", yalnız Flickr8k görüntü ve cümleleriyle eğitildi, kanıtı COCO'lu Check'ten):** Check'e uyuyor: kelimeyi "doğru" kanıtıyla %84,7, "yanlış" kanıtıyla %16,7 yazıyor (68 puan); ilk cümlenin Check'ten geçişi donmuş yazıcıda %22,2, eğitilmişte %79,3. Taslağa karşı kör hakem **104/14** (olmayan nesne 117 → 29). Ama aday seçen bugünkü sisteme karşı **30/64** (olmayan 29'a 10). Aynı turda bugünkü sistem taslağa karşı **122/6** (117 → 10; 160 cümle, COCO + Flickr8k). Sonuç: eğitilmiş yol kanıta uymayı öğreniyor, ama donmuş yazıcının çok adayı + Check daha iyi cümle veriyor. Önceki eğitim (CEM+) 21/54'tü.
- **HATA SAYIMI, yeni sistem, COCO cocodev (kör Claude):** değiştirdiği cümlelerde hatalı pay %79,5 → %28,0; 111 düzeldi / 8 bozuldu; bütün cümlelerde −5,8 puan [−6,7; −4,9]. Prova tablosu: output/reh_exam2 (PRIMARY +4,00 [2,75; 5,35], CHAIR_i 4,15 → 1,68, CIDEr 1,034 → 1,065, düz sıralamaya +1,40).
- **GÜNCEL HAKEM TABLOSU (geliştirme; results/lcr_exam_judge_rehearsal.json):** LCR − taslak COCO 242/29, Flickr8k 168/25; LCR − düz yeniden sıralama COCO 45/20 (+0,41 [0,20; 0,64]), Flickr8k 26/11 (+0,32 [0,12; 0,53]); yalnız Flickr8k satırı 128/29. 200/25 ve 139/22 yerine bunlar.
- **HATA SAYIMI, Flickr8k (katmanlı, bütün cümlelere):** %33,1 → %30,2, −2,9 [−3,9; −1,9]; 32 düzeldi / 3 bozuldu.
- **KELİMENİN İÇİNDEKİ NESNE (skateboarder → bisikletli): 21/0**, +2,05; rider_word.py; Flickr8k'da bizim cümlelerin binde 5'i, COCO'da ~0. Yeni model/ayar yok.
- **FLICKR8K'DA ANA SİSTEM İKİ GÖZLÜ (home_eye.py): tek göze karşı 42/16**, +0,44 [0,11; 0,75], olmayan nesne 33 → 10. Flickr8k'nın yukarıdaki LCR hakem/hata sayıları (168/25, −2,9 puan) TEK gözlü hâlindir (@one_eye); COCO sayıları aynen geçerli.
- **İki göz birlikte oy verir** (home_eye.together): Flickr8k iki göz − tek göz 28/2, olmayan nesne 22 → 0. Kural aynı etiketlere bakılarak kuruldu, **iyimser**; şartla geçen ölçüm 42/16'dır (oylamasız). Raporda ikisini de yaz; bağımsız sayı testten gelir.
- **İki göz kuralı, kurulurken bakılmamış 500 Flickr8k fotoğrafında:** şüphelerin haklı çıkma payı 8/14 (birlikte şüpheli) ↔ 3/33 (birlikte inanan) ↔ 2/87 (iki göz de inanan). judged_fresh_doubt.json. Kuralın bağımsız desteği budur; 28/2 iyimserdir.
- **Flickr8k ile sürdürülen kelime/eylem gözü:** göz sınavını geçti (eylem log-kaybı .105 → .093; CIDEr +.005) ama hakemde 34/43 → alınmadı (judged_final_words.json). CIDEr'in yanılttığı ikinci örnek.
- **KAYIP NEREDE (Flickr8k, iki gözlü; flagged.json):** kalan kusurlu cümlelerin %89'una dokunulmamış, %84'ünde hiç şüphe yok; şüphelenip bırakılan 0. "Yalnız yokluk etiketi öğretir" YAZILMAZ (karşı örnek: Flickr8k gözü 102/108, 123/16).
- **SAYI ("two" → three/several) SİSTEMDE (25.12 22.0x): ikinci, bağımsız sınavda 51/5** (+1,19 [0,92; 1,44]; yeni Flickr8k fotoğrafları), ilk sınav 36/10, birlikte 87/15. number_word.py, @no_number; cümlelerin %0,4–0,9'u; U/CHAIR/birincil değişmez.
- **"DOĞRU ŞEY, YANLIŞ KİŞİ" (one_person.py; Look'un gösterdiği kişiye sor):** pilot 71 cümle AUROC Look .758 / en büyük kişi .770 / bütün fotoğraf .671; yeniden anlatarak onarım yarı B'de 119 cümlede 44/30 → alınmadı (judged_fresh_person.json).
- "Tek kişi" ailesi KAPANDI: yeniden anlatma 44/30, tek kelime (altyazıcı) 18/18, tek kelime (eğitilmiş göz) 36/31. Look yeri buluyor, onarıma çevrilemedi.

## 26 Aralık gecesi — düz zincir (hepsi geliştirme verisi; test kapalı)
| Bulgu | Sayı | Kaynak | Not |
|---|---|---|---|
| Hazır tanık, sistemin dokunmadığı kusurları görüyor | AUROC .925 (247 cümle, 67 kusurlu); doğal eşikte bütün 331'in kusurlarının %91'i | explore/dalga2/ana/witness.json | etiket: yapay zekâ hakem |
| Tanık, **insan** işaretlerinde | .861 [.841; .881]; bizim göz .646 | witness_people.json | M-HalDetect, 166 fotoğraf |
| Tanık, insan nesne etiketinde | yanlış nesneli 102 taslağın 85'i | witness_objects.json | COCO |
| **Düz zincir T, eğitilmiş gözlü LCR'ye karşı** (kör hakem, Flickr8k) | 92 / 22 / 44; olmayan nesne 28 → 9 | judged_chain.json | ana sistem oldu |
| T, otomatik | U 3,35; CHAIR_i 4,15 → 2,30; CIDEr COCO 1,034 → 1,078, Flickr8k ,981 → 1,007, GIT ,760 → ,894 | chain_auto.json | COCO nesne ölçütünde LCR önde (5,55; 1,68) |
| Tanık onarımı denetlemezse (aynı adaylar) | U 1,00; fark 2,35 [%97,5: 0,60; 4,20] | results/lcr_exam_witness_rehearsal.json | birincil (2); havuz düzeltmesinden sonra |
| **Look'un yeri** | T − yersiz +0,40 [0,05; 0,80]; T − başka yer +0,45 [0,05; 0,90]; yalnız Look'unki kabul edilen 95 ↔ 53 (p = ,0007) | results/lcr_exam_witness_rehearsal.json, look_first.json | havuz düzeltmesinden sonra; sınırda, testte sınanacak |
| Tanığın kendi altyazısı | CIDEr Flickr8k ,663, COCO ,794 | lcr_exam_witness_rehearsal.json | bağlam |
