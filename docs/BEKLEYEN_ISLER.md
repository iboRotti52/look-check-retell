# Bekleyen işler (tek liste; 2026-12-25 00:04)
Her iş bitince buradan silinir, sonucu protokole yazılır. Kaynak: docs/RETELL_S4_PROTOKOL.md ve docs/CALISMA_GUNLUGU.md.

## Şu an koşan iş yok (Colab kapalı)

## Cumartesi sabahı, sırayla
1. Bütün testler (üçü yan yana). 2. `explore/learned/exam.py freeze`. 3. `colab/pack_final.sh exam_job` + parçalara böl. 4. Yeni VM: exam 2 + b0plus 11 + cemplus 11 + tagger 3 + rival 3 parça; `run_exam_setup.sh coco law flickr` (~1,5 saat). 5. Öngörülerle kıyas (protokol, "Sade final"). 6. Flickr8k test kör hakemi. 7. Rapor, demo, slayt, video planı (sayı kaynağı: docs/SONUC_DIZINI.md).

## Raporda söylenecekler (unutma)
H6/Look olumsuz sonuç (cümle explore/roots/look/NOT.md'de); kazancın ayrışması (aynı kelime / kapsam / ikinci denetim / gerçek kelime ayrı satır); etiket uzayı cümlesi; etiketsiz öngörü yeni modellerde 0/3; tek kelime değiştirme (B1) hakemde 11/65; U'nun çok nesneyi ödüllendirmesi; hata sayımı %40; bozuk kelimenin kökü kanıtlanmadı (kütüphane suçlanmaz); denenen fikir sayısı.

## Cumartesi sabahından sonra
Dondur → test bir kez (coco, law, test, git) → tahminlerle kıyas → Flickr8k test kör hakemi → rapor, demo, slayt, video planı. Ekipten: üye katkıları.

## Kullanıcı kararı (2026-12-25 00:11): "mutlaka Look'u kullanmamız lazım"
Look sistemde **kalır**; "yalnız havuz"a sadeleştirme yapılmaz. Ölçülen katkısı ne çıkarsa dürüst yazılır.
Look'a gerçek iş aranacak ilk yer (henüz sınanmadı): **gözün bilmediği kelimeler** (80 COCO nesnesi dışı; 120 cümlenin 10'unda yanlış nesne çoğu burada). Göz orada kör; "bu yerde ne var?" sorusunu yalnız Look'un yeri + açık sözlüklü detektör sorabilir. Subagent yalnız COCO kelimelerini sınamıştı. İkinci yer: eşli Retell'in kanıtında Look bölgesi (bölge silinince / başka yerle değişince ne oluyor?).

## Look: kapandı
Liste dışı sınav geçmedi (78/58, p=0,10; yalnız tam görüntüye karşı 34/52). Look sistemde kalır (kanıt kaydı + aday), katkı iddiası yok. Başka Look deneyi yapılmaz.

## 25 Aralık 09:55 — Astra limiti 14.22'de açılıyor; o zaman sırayla
1. `bash explore/learned/astra_judge.sh ilk_ilkeler_flickr && .venv/bin/python explore/genel/ilk_ilkeler/read.py ilk_ilkeler_flickr` (say kuralının karar turu, şart protokolde). Geçerse NOT.md'deki 4 adımla lcr_rows.py'ye; kalırsa sistem değişmez.
2. Colab'dan inenlerin hakemleri: final_flickreye, final_flickr_check, flickr_retell_two.
3. **Cumartesi testi ~40+ çağrı ister: limit penceresi tazeyken başlat.** astra_judge.sh artık limitte durur ("STOPPED") ve aynı komutla kaldığı yerden sürer. Kredi satın alınmaz.
Ajanların yedisi de bitti. Colab L4 kuyruğu: flickr_eye → fliceye v2 → retell two → fliceye plain.
- (10:07) "say" geçerse: `bash explore/genel/ilk_ilkeler/integrate/apply.sh` (ayrı kopyada denendi: hakeme giden 106 cümlenin hepsi birebir, testler 9/9), sonra exam.py coco --rehearse, Flickr8k final hakemi yeniden, SONUC_DIZINI + SUNUM. Kalırsa klasör rapora "denenen" olarak kalır.
- (10:25) ilk_ilkeler_flickr etiketlenince ek okuma: `.venv/bin/python explore/dalga2/ne_zaman/gate_flickr.py read` (yalnız bilgi; say'in kararı kendi şartıyla).
- final_flickreye sayfaları hazır (180 cümle): `bash explore/learned/astra_judge.sh final_flickreye && .venv/bin/python explore/learned/final_read.py flickreye`. Okuma: iyi > 2 x kötü mü?
- Colab: yeni sekme 717388608 (eskisi 717388485 donmuştu, 'kaydedilmemiş' uyarısı yüzünden açık kaldı). Terminalde `colab/run_keepalive` süreci izleme hücresini ayakta tutuyor (watch.py yalnız colab/run_ adını tanır).
- **14.22 hakem sırası (çağrı başına 5 sayfa):** (1) ilk_ilkeler_flickr [19 sayfa] → read.py, gate_flickr.py; (2) final_flickreye [45]; (3) gecmis_fiil, gecmis_esik, gecmis_ucuncu [28] → explore/dalga2/gecmis/read.py; (4) sorulmayan_reader [önce make; ajan bitince]; (5) Colab'dan inen fliceye ve retell_two. Limit dolarsa betik durur, sonra aynı komut sürdürür.
  F geçer, say kalırsa: explore/dalga2/gecmis/floor.py; say geçerse F zaten içinde.

## CUMARTESİ — GEÇERLİ ADIMLAR (denetimden sonra; yukarıdaki eski adımların yerine)
0. Tasarım kararı bitmiş olmalı (bastan_one / say). say girerse sıra: `bash explore/genel/ilk_ilkeler/integrate/apply.sh && .venv/bin/python explore/dalga2/denetim/after_choice.py`. **Dondurmadan önce yeni paketle bir prova:** `run_exam_setup.sh rehearsal law_rehearsal flickr_rehearsal` (B0+/CEM+ Flickr8k satırları GPU'da hiç koşmadı).
1. Bütün testler. 2. `LCR_DEVICE=cpu .venv/bin/python explore/learned/exam.py freeze`. 3. `bash colab/pack_final.sh exam_job` ("checked against the freeze" demeli).
4. Yeni makine, /content'e parçalar: exam 2, b0plus 11, cemplus 11, tagger 3, rival 3. **İzleme hücresinden önce** başlat: `cat /content/exam.part-* | tar xz -C /content && cd /content/job && (setsid bash colab/run_exam_setup.sh coco law flickr >> /content/all.log 2>&1 &)`. Bellek yetmezse `JOBS=2`. Biten parça atlanır.
5. `exam_judge.py unpack ~/Downloads/exam_{coco,law,flickr}.tgz` → 6. results/lcr_exam_coco.json'da PRIMARY → 7. `exam_judge.py make` → 8. yazdırdığı beş astra_judge komutu (~42 çağrı, taze limit penceresi) → 9. `exam_judge.py read`.
Makine altyazılar indikten sonra ölürse yeniden üretme: `bash explore/dalga2/denetim/rescore.sh`. Ayrıntı: explore/dalga2/denetim/NOT.md
- (10:54) **Tek onarım hazır, uygulanmadı:** `bash explore/dalga2/ana/integrate/apply.sh` (tam kopyada denendi: 243/243 cümle birebir, 18 test; kazanç kuralı yeniden öğreniliyor: a 1,458 b 0,65, dev'de 3/4 kapsıyor, bugünküyle aynı). Şart: Astra bastan_one (read.py CONDITION) + Flickr8k (bastan_flickr). İkinci hakem Claude: şart tuttu (38/30/52). Uygulanırsa say'in ayrı apply.sh'ı ve after_choice.py KULLANILMAZ; sonra tam GPU provası, yeni öngörü, SONUC_DIZINI, SUNUM.

## ASTRA DURDURULDU (kullanıcı, 25 Aralık ~10.55): o "kullan" diyene kadar hiçbir çağrı yok
Yukarıdaki bütün "14.22 / astra_judge.sh" satırları geçersiz; yerlerine Claude hakemi (protokol "Hakem değişikliği"). exam_judge.py make'in yazdırdığı astra komutları da Cumartesi yalnız izin varsa koşulur.
- Düzeltme: planlı altı Astra turu (output/ASTRA_PAUSED'daki etiketler) 14.22'den sonra ikinci okuma olarak koşulur; hiçbir karar beklemez, yeni tur eklenmez. Test hakemi: Claude.

## 11:03 — Tek onarım CANLI; yapılacaklar
1. **Yeni paketle tam GPU provası** (exam_job e9c3de43f87f; parçalar güncel): boş makinede `run_exam_setup.sh rehearsal law_rehearsal flickr_rehearsal`. Yeni adım: one_repair.py (own_*.json). Beklenen: cocodev U ≈ 5,9 / 4,2.
2. Test hakemi Claude: exam_judge.py make → her TAG_view için ayrı yeni ajan (yalnız o klasör) → read. Ajanlar ortak scratchpad kullanmasın: her birine ayrı alt klasör adı ver (25 Aralık'ta iki hakem aynı w.py'yi kullandı).
3. final_flickreye ve fliceye hakemleri de Claude ile olabilir (planlı Astra turları yalnız ikinci okuma).
- (11:14) Paket **56143168485c** (own_data dahil). Yeni makinede yüklenecek parçalar artık: exam 2, b0plus 11, cemplus 11, tagger 3, rival 3, **things 3, people 3**. L4'te sıra: retell two → tam prova (/content/reh; çıktılar reh_exam_*.tgz). Prova bitince: exam_judge.py make --rehearse çalışıyor mu, U ≈ 5,9 / 4,2 mi, LCR@own_data satırı 258 değişiklik mi.
- Fikir sırada: kişi sorusunu ana sisteme de (COCO kelime gözü man/woman/boy/girl paylarını biliyor) → cocodev + Flickr8k'da kör tur.
- (11:26) **Güncel paket 58ee4eb8870d** (tek onarım + kişi sorusu + own_data). L4 sırası: retell two eğitimi → tam prova. Her değişiklikten sonra pack_final.sh ve yeniden yükleme gerekir.
- Mac'te deneme fikri: own_data satırının kişi onarımı da "yalnız kelimeyi değiştir" (24/0) biçimine geçebilir; şimdiki yeniden anlatma 45/15.
- Subagent dalgası ve bütün hakem turları bitti; geriye yalnız: tam provanın denetimi, yeni sistemin rastgele cümlelerde hata sayımı (prova dosyalarından), Cumartesi adımları. Planlı Astra turlarından gecmis_esik/ucuncu ve flickreye artık Claude ile kapandı; Astra'ya gerek kalmadı.

## CUMARTESİ — EN SON LİSTE (25.12 13:38; önceki bütün listelerin yerine)
1. Bütün testler (dört küme yan yana: explore/learned · tests · explore/combined+roots · explore/external+flickr+dalga2).
2. `LCR_DEVICE=cpu .venv/bin/python explore/learned/exam.py freeze` → 3. `bash colab/pack_final.sh exam_job` ("checked against the freeze" demeli).
4. En güçlü boş GPU; /content'e **34 parça**: exam 2, b0plus 11, cemplus 11, tagger 3, rival 3, things 3, people 3 - hepsini sha ile doğrula (yükleme takılabiliyor). Sonra izleme hücresinden ÖNCE: `cat /content/exam.part-* | tar xz -C /content && cd /content/job && (setsid bash colab/run_exam_setup.sh coco law flickr >> /content/all.log 2>&1 &)`; ardından `%run /content/job/colab/watch.py`. Aynı defteri iki sekmede açık tutma. L4'te ~4 sa, A100'de ~2 sa.
5. `exam_judge.py unpack` üç arşiv → PRIMARY'yi oku → 6. `exam_judge.py make` → 7. altı TAG_view için altı yeni Claude ajanı (istem: provadaki gibi, yalnız klasör adı ve judge_rN değişir) → 8. `exam_judge.py read`.
9. Rapor: SONUC_DIZINI'nden; atıflar sayfasından doğrulanır (CEBC şart).

## MOLA 25.12 13:46 (Claude kullanım limiti) — kaldığımız yer
- **Sistemde:** rider_word.py (21/0) girdi, testleri geçti; GPU adımı değişmedi, yeni tam prova gerekmez (rescore.py yeter).
- **Yarım: sayı kuralı.** number_word.py yazıldı, hakemin gördüğü 58 cümleyle birebir; **lcr_rows'a BAĞLANMADI**. Hakem sayfaları output/judge/final_two_view (etiketler labels.json'a yazılıyor olabilir; eksikse yeni Claude hakemi). Okuma: `python explore/dalga2/ana/read_eye.py` yerine kollar LCR/number olduğundan küçük uyarlama gerekir. Şart protokolde ("two → three/several, son sınav"). Geçerse: lcr_rows (@no_number), exam.py RUN + recipe, test, rescore.py. Kalırsa number_word.py silinmez, bağlanmaz.
- Sonra Cumartesi listesi (yukarıda) aynen; paket dondurmadan sonra yeniden kurulur.
- (25.12 15:49) Sayı kuralı kapandı (36/10 ama olmayan nesne 8 → 9). Sistem: rider_word dahil, 375 test geçti. **Dondurma + paketleme provası geçti:** `bash explore/dalga2/ana/dry_freeze.sh` (yalnız kendi kopyasına yazar; Cumartesi 1. adımdan sonra istenirse bir kez daha). Kopyayı elle bağlantılarla kurma: lcr/ bağlantı olursa gerçek projeyi dondurur.
- (25.12 16:16) Flickr8k'da iki göz ana sistem oldu; GPU adımları ve yüklenecek 34 parça aynı. Hakem turlarında Flickr8k'da dört kol var. dry_freeze geçti (119 dosya).
- (25.12 17:36) **Colab'dan önce tarayıcıyı kontrol et:** iki Chrome bağlı. Pro hesap 'Browser 1' (deviceId (yerel notta)…); 'Browser 2' üyeliksiz hesap (yalnız T4).
- (25.12 18:12) **Colab makine seçimi:** kart seç → Kaydet → "Tamam" → pencere geri gelirse **Kaydet'e bir kez daha bas** (yoksa istek gitmez). Sonra terminalde `nvidia-smi -L` ile kartı doğrula. **T4 yetmez** (kelime gözünün eğitimi belleği taşırdı; test için en az L4). Kurulum ~2 dk.
- (25.12 18:25) **Kelime/eylem gözü (home_words) iki kapıdan geçerse bağlanacak yerler:** (1) lcr_rows.rows: Flickr8k'da Belief.use ve/veya verb dosyası own_words/ (words_texts.py'deki act / say); @one_eye eski gözle kalır; (2) exam.py donan dosyalar: home_words.py, own/words/tagger.pt; (3) run_exam.sh flickr: `home_words.py apply` + `verbs`, pack listesi; (4) run_exam_setup.sh join words + pack_final.sh parça bölme (own/words/tagger.pt → words.part-*, ad çakışmasın); (5) testler + dry_freeze.sh; (6) Flickr provası GPU'da bir kez (flickr_rehearsal). Geçmezse hiçbiri yapılmaz, dosyalar kalır.
- (25.12 19:19) **Hata haberi:** run_exam_setup.sh bir hedef durursa `exam_failed.tgz` (kayıtlar) indirir; bekleyiciyi hem bunun hem beklenen arşivin üstüne kur. Kurulum artık WordNet eksikse indirmeyi tekrarlar. home_words kapandı (34/43). Yükleme: çağrı başına ≤ 10 MB, 33–34 parça ~2 dk. Dondurmadan önce Flickr provasını (iki göz) check_flickr_rehearsal.py ile oku.
- (25.12 20:32) **İndirme:** Chrome bir sayfadan birkaç dosyadan sonra yenisini SESSİZCE kaydetmiyor; Colab "downloaded" yazsa da Mac'te dosyayı ve sha'yı kontrol et. Gelmezse: aynı defteri YENİ sekmede aç, + Kod, arşivi yeni adla kopyala (`!cp out/x.tgz out/x_b.tgz`) ve watch.py'yi orada çalıştır (20:32'de işe yaradı). Test sırasında üç arşivin her biri için ayrı bak. Flickr provası (iki göz) geçti: fark 0.
- (25.12 20:55) Rapor sonuç bölümü için hazır cümle: protokolde "Astra: teşhis yarı doğru". Bu gece yönteme dokunan deney yok.
- (25.12 21:06) Hakem adımı (make → *_view → read) dört kollu hâliyle kopyada denendi: sorun yok. Flickr turlarında bir görüntüde en çok 4 cümle, sayfa okunaklı.

## GECE DURUMU (25.12 22:49) — Cumartesi listesi geçerli, şu eklerle
- **Sistem bugün akşamki hâliyle hazır:** iki göz (Flickr8k), rider_word, **number_word (en son adım, @no_number; 51/5)**. Yeni GPU adımı yok, yüklenecek 34 parça aynı (exam 2, b0plus 11, cemplus 11, tagger/rival/things/people 3'er). Paket dondurmadan SONRA yeniden kurulur.
- Elenenler (bağlı değil, yeniden açma): home_words 34/43; tek kişi ailesi 44/30, 18/18, 36/31; listesiz göz (ön sınav); 96 şey; kendi tutarlılığı.
- **Sabah sırası:** testler → `dry_freeze.sh` → `exam.py freeze` → `pack_final.sh exam_job` → Colab ("Browser 1", en az L4; Kaydet'e ikinci kez basmak gerekebilir; `nvidia-smi -L`) → 34 parça → sha → `run_exam_setup.sh coco law flickr` + keepalive → izleyen hücre → her arşivi Mac'te doğrula (gelmezse yeni sekme + yeni ad) → unpack → PRIMARY → make → altı kör Claude hakemi → read.
- Raporda yer alacak yeni şeyler: iki göz (42/16; oylama 28/2 iyimser; 8/14 ↔ 3/33), sayı kuralı (36/10 ret, 51/5 kabul), "kayıp fark edilmeyende" (%84), tek kişi olumsuz sonucu, home_words olumsuz sonucu.
- (26.12 01:35) **Tarayıcı adları yer değiştirmiş:** Pro hesap = deviceId **(yerel notta)** (şu an 'Browser 2'). Ada değil deviceId'ye bak.
- (26.12 02:57) **İndirme kuralı çözüldü:** Chrome her Colab SAYFASINDAN yalnız İLK otomatik indirmeyi kaydediyor, sonrakileri sessizce düşürüyor. Her arşiv için: izleyen hücre bitince/durunca YENİ sekme + yalnız o dosyayı indiren hücre; ya da hepsini tek arşivde topla. downloaded.txt anahtarı 'ad:mtime'.

## CUMARTESİ SABAHI — GEÇERLİ LİSTE (26.12 03:04; öncekilerin yerine)
**Ana sistem: düz zincir (T)**; "LCR" = eğitilmiş gözlü sistem, ikinci satır. Hepsi bağlı ve prova edildi.
1. Prizi kontrol et (test ~3–4 sa; Mac uyursa sekme düşer). Testler (üç küme) → `bash explore/dalga2/ana/dry_freeze.sh`.
2. `LCR_DEVICE=cpu .venv/bin/python explore/learned/exam.py freeze` → `bash colab/pack_final.sh exam_job` ("checked against the freeze").
3. Tarayıcı deviceId **(yerel notta)** (adı değişebiliyor). A100 iste. **Tek** yeni sekme; "Çok fazla oturum" çıkarsa sayfayı yenile. Uyarı penceresini kapat. 34 parça (çağrı ≤ 10 MB), **her parça bitince** sha doğrula.
4. `(setsid bash colab/run_exam_setup.sh coco law flickr witness >> /content/all.log 2>&1 &)` + keepalive + izleyen hücre (watch.py artık sayfa başına tek dosya indirir; "READY" yazınca hücreyi durdur, YENİ sekmede yeniden çalıştır).
5. İnecekler: exam_coco.tgz, exam_law.tgz, exam_flickr.tgz, **exam_witness.tgz** (hata: exam_failed.tgz). Her birini Mac'te doğrula.
6. `exam_judge.py unpack` **dört** arşiv → PRIMARY → `exam_witness.py score` (PRIMARY 2, LOOK) → `exam_judge.py make` + `exam_witness.py make` → her TAG_view için bir yeni Claude hakemi (6 + 4) → iki `read` → öngörülerle karşılaştır.
7. Sonra rapor (SONUC_DIZINI), demo (düz zincir!), slayt, video.

## v2 (son sistem) — testten sonraki adımlar (26.12 20:40)
Colab: v1 tanık adımı → `run_night2.sh` → v2 testi. İki arşiv (exam_witness.tgz, v2_test.tgz) yeni sekmelerle iner, mühürlü durur. İkisi de inince: beş arşivi `output/exam_test` içine aç (v2_test.tgz de oraya) → geçerli listedeki 6. adım (v1) → `explore/v2/exam_v2.py score` → `make` → her TAG_view için yeni bir Claude hakemi → `read` → `scripts/62_report_numbers.py` (seçeneksiz) → rapordaki TODO cümleleri → slaytlar (62 → 65 → 66) → `exam_v2.py texts` + `human.py make` (ekip sayfası).

## GEÇERLİ LİSTE (27 Aralık 2026, test açıldıktan sonra)
1. Ekip: katkı cümleleri, konuşmacı dağılımı, demo fotoğrafları (docs/EKIP_DEVIR.md).
2. İnsan değerlendirmesi: output/ekip/LCR_degerlendirme_sayfasi.html (100 fotoğraf, kişi başı 40) → CSV'ler → `python explore/v2/human.py read --name people_test --labels *.csv` → rapora bir cümle ve slayt 7.
3. Demo kaydı: Colab'da yeni makine (colab/run_fresh.sh'nin kurulumu), ekibin fotoğrafları, scripts/64_demo_chain.py.
4. Video 28–29, teslim 30 Aralık. Yöntem değişmez; test bir daha okunmaz.
