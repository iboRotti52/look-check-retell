# Rota 1 — Öğrenilmiş düzenleyici: plan (2026-12-23; hiçbir düzenleyici eğitimi, LCR-S çıktısı veya COCO sonucu görülmeden)

**Bilinenler (dürüstlük için):** yalnız B_cal'da GPU'suz kural düzenleyici ve kafa sonuçları görüldü (`rules_B_cal.json`,
`head_report.json`). Onlar referans vekiliydi ve bu yarışta kullanılmıyor; `decisions.json` da kullanılmıyor.

## Soru 1: aynı kararları kim daha iyi uygular?
Kapılar aynen `lcr.subtract.flagged`. Aynı işaretli iddialar, tek fark uygulayıcı:
| ad | uygulayıcı |
|---|---|
| `S-*` (script 57) | donmuş altyazıcının seçtiği silme |
| `E-*` | öğrenilmiş düzenleyici: `... ball ( no ) ...` → yeni cümle; 4 ışından sözleşmeye uyan ilki, yoksa **taslak** (kurala düşmez) |
| `D-*` | eğitimdeki silme kuralı, tek başına: düzenleyici öğretmenini geçiyor mu? |
| `N-*` | eşleşmiş kontrol: aynı örnek, sıra, ağırlık ve adım; düzenleme talimatı gizli |
| `E-*@rand` | aynı sayıda altyazıda rastgele uygun iddiaya aynı düzenleyici |
| `E-arb+rep` | S4 ikamesi talimata yazılır; `S-arb+rep` ile karşılaştırılır |
Sözleşme: istenen sınıf çıkar, başka iddia kaybolmaz, yeni sınıf ya da 2'den çok yeni kelime girmez, ≥ 3 kelime, edatla bitmez.

**Eğitim:** B_fit. Hedefi bozulmamış insan cümlesi olan çiftler (araya sokulmuş ifade; yanlış yazılmış sınıf), kuralla silinmiş ifadeler,
kuralla düzeltilmiş gerçek taslaklar, talimatsız kopyalar. 700 adım, bs 32, lr 5e-5, düzenleme jetonu ağırlığı 5, tohum 415. Ayar yapılmaz.

## Soru 2: öğrenilmiş yol talimatı ne zaman reddetmeli?
Aynı modele ikinci talimat: `( ? )` → `right` / `wrong`. Etiket "referansta anılma" değil, "cümledeki bu yerde doğru kelime mi":
insan cümlesindeki kelime ya da ≥ 2 referansta geçen taslak iddiası = doğru; yerine yazılmış sınıf (BLIP'in kendi alternatifi dahil)
ya da hiçbir referansta geçmeyen taslak iddiası = yanlış. Sınıflar 50/50.
- `E-bel+ask`, `E-s4+ask`: yalnız hakem `wrong` derse uygula (eşik 0, ayarlanmaz).
- `E-ask`: kapısız; bütün uygun iddialar, eşik B_fit'teki desteksiz thing oranına göre önsel düzeltmeli.
- Ablation: hakem başka bir görüntüyle sorulur; AUROC düşmezse görüntüye değil dile bakıyordur.

## Ölçüt (COCO dev, 2.000 görüntü, insan etiketi; `race.py`)
**Birincil karşılaştırma tek:** `E-bel` − `S-bel` (en çok çift). Diğer kapılar ikincil, düzeltmesiz raporlanır.
1. U ve CIDEr farkı, eşleşmiş görüntü bootstrap'i.
2. Akıcılık, iki sistemin farklı cümle verdiği görüntülerde. Altyazıcı kendi seçimini puanlamaz: birincil RoBERTa-CoLA kabul
   edilebilirliği, ikincil GPT-2 jeton başına NLL, üçüncül sözcük kuralı (`lint`). Her ölçü önce sınanır: bozulmamış B_fit referansları ile
   aynı cümlenin nesne adı tek başına silinmiş hali ("a man in a red is riding", kesin bozuk); AUROC < 0,75 olan ölçü karar için kullanılmaz.
3. Adı gizli çiftler (`out/pairs_blind.csv`) Rota 4'ün okuması için.

## Karar ve vazgeçme
- **Adım 250 kapısı:** ayrılmış görüntülerde düzenleme-jetonu CE'si talimatla, talimatsızın 0,7 katından büyükse **ya da** 48 silmenin
  %50'sinden azı sözleşmeye uyuyorsa eğitim 3 koduyla durur, betik GPU'yu bırakır.
- **Düzenleyici kazanır:** `E-bel` U farkı ≥ 0 ve CIDEr farkı ≥ 0 (nokta) ve geçerli birincil akıcılık farkının GA'sı 0'ın üstünde.
  Birincil ölçü geçersizse ikincil kullanılır; o da geçersizse kör yapay zekâ hakem (Rota 4) karar verir; insan sonucu diye yazılmaz.
- **Vazgeç:** kazanmazsa 24 Aralık akşamı durur; `E` satırları olumsuz sonuç olarak kalır. `E` `D`'yi geçmiyorsa "öğrenme bir şey katmadı" yazılır.
- **Reddetme yaşar:** `E-bel+ask` U'su `E-bel`'den büyük, kendi `@rand` eşinden iyi ve hakem AUROC GA'sı 0,5'in üstünde. Aksi halde bırakılır.
- İkinci tohum (416) yalnız kazanırsa. COCO'da uydurma, eşik ya da ayar yok; test kapalı.

**Değişiklik (aynı akşam, model puanı görülmeden):** ölçü sınaması önce "rastgele parça silme" idi; çoğu cümle silinince de düzgün
kaldığı için iyi bir ölçü bile geçemezdi (yalnız `lint` CPU'da denendi: AUROC 0,56). Kesin bozuk örneğe çevrildi.

**LCR-S düzeltmesine uyum (17:30 protokol eki; hâlâ hiçbir sonuç yok):** kapılar aynı kaldı; `@rand` eşi artık doğrudan
`lcr.subtract.random_twin` ile üretilir (yalnız uygulayıcı değişir). Sözleşmeye iki kural eklendi: kalan iddiaların niteleyicileri
değişemez ("in a blue soccer ball" reddedilir) ve cümle yarıdan kısa olamaz. Akıcılık yalnız **iki sistemin de** düzenlediği, farklı
cümlelerde ölçülür; yalnız birinin dokunduğu görüntüler kapsam olarak ayrıca sayılır (LCR-S özneye dokunmaz, düzenleyici dokunabilir).
`lint` sınavı: AUROC 0,73 < 0,75 → karar için kullanılmaz, yalnız raporlanır.
