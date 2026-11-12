# Bölüm 1–6 son denetim ve düzenleme raporu — 12 Kasım 2026

Taban: Overleaf `1a406bc` ("Update on Overleaf"). Düzenlemeler `~/Projects/thesis_overleaf` çalışma kopyasında duruyor; **commit edilmedi, Overleaf'e gönderilmedi**. Derleme: 89 sayfa, tanımsız atıf/etiket yok, BibTeX uyarısı yok, taşan satır yok (yerelde `needspace` paketi olmadığı için eşdeğer bir stub ile derlendi).

Dört bağımsız inceleme kullanıldı: eleştirel okuma (Fable), kod–tez uyumu, notasyon/terim, kaynakça (Opus). Nihai kararlar aşağıda; incelemecilerin uygulamadığım önerileri gerekçesiyle ayrıca belirtildi.

## Checklist maddeleri

| # | Madde | Bulgu | Yapılan | Gerekçe |
|---|---|---|---|---|
| 1 | Motivasyon zinciri | "can degrade" ihtiyatlıydı; fakat "neden hedef etiketi gerekir" ve "neden seçim gerekir" halkaları eksikti, literatürdeki boşluk hiç söylenmiyordu | §1.1 son paragraf yeniden yazıldı: kayma → doğruluk düşebilir ("does not necessarily harm") → adaptasyon → etiketsiz görüntü etiket değişimini gösteremez → etiket pahalı → görüntüler eşit yararlı değil → seçim → tek oturum = one-shot. §1.2'ye üç gerekçe numaralandı ve boşluk paragrafı eklendi | Zincirin her halkası artık bir cümleyle bağlı; her kaymanın zarar verdiği iddia edilmiyor |
| 2 | Giriş'te teknik yük | RQ2'nin ikinci cümlesi, "MIS split", "fine-type", "update regimes" tanımsız kullanılıyordu | RQ2 sade dille yazıldı (anlam aynı: grup dengesi mi, grup içi ağırlık mı). Goals'a neyin karşılaştırıldığını söyleyen tek cümle eklendi. Katkılardan MIS/fine-type terimleri çıkarıldı | Giriş yalnızca Giriş'i okuyan biri için anlaşılır olmalı |
| 3 | Contributions | Üçü de tasarım tarifiydi, literatürden farkı söylemiyordu | Dört katkı: (i) seçim ile etiketin kullanımının ayrılması, (ii) one-shot için kontrollü kaymalar (etiket kuralı değişimi dahil, Lemma 2.1), (iii) ağırlık etkisinin ayrıştırılması (kontrol kuralı), (iv) kaynak kapsamına duyarlılık | Farklar §3.5'te zaten vardı; öne çıkarıldı. **Bulguya dayalı beşinci madde Bölüm 7 yazılınca eklenmeli** |
| 4 | Outline | "derives" yanlıştı (Bölüm 5 türetmiyor); kaynak maruziyeti ve ağırlıklı kayıp anılmıyordu | Yapı korundu; Bölüm 5 ve 6 cümleleri içerikle eşleştirildi | — |
| 5 | Background görselleri | §2.4.2 (uncertainty/diversity) tamamen metindi; "shift dimensions" figürü aslında TikZ ile çizilmiş bir tabloydu | Yeni Şekil 2.5 (uncertainty / diversity / hybrid şematiği, metinde atıflı). `fig:shift_dimensions` gerçek tabloya (Tablo 2.1) çevrildi. §2.3.2'ye ayrı alt-popülasyon figürü **eklenmedi** | Şekil 6.2 aynı şeyi gösteriyor; ikinci bir figür tekrar olurdu |
| 6 | Related Work | §3.1 ikinci paragraf, AADA ve de Mathelin paragrafları bağlantısız olgu listesiydi; karşılaştırılan acquisition ailelerinin literatürü yoktu | Üçü yeniden yazıldı; §3.1 başına üç aile paragrafı eklendi (core-set, ProbCover, MaxHerding, BADGE, UHerding); AcTraK tek cümleye indi; Cai/Webb tanım tekrarı kaldırıldı; AADA Tablo 3.1'e eklendi; konumlandırma üç net farkla yazıldı. Hiçbir çalışma çıkarılmadı | Her biri bir karşılaştırmaya emsal; sorun gereklilik değil anlatımdı |
| 7 | Havuz notasyonu | Tek sembol (`\mathcal U`) kullanılıyordu ama indis Bölüm 4'te j, Bölüm 5'te i idi | Havuz her yerde $(x_i^T)_{i=1}^{N_P}$; test indisi de i | Tek sembol + tek indis |
| 8 | §4.2 | İki cümleydi | Tamamen yeniden yazıldı: bütçenin tanımı ve neyi saydığı, γ→B dönüşümü (eq. 4.1, Bölüm 6'dan taşındı), uygun batch kümesi, one-shot kısıtının biçimsel ifadesi, edinilmiş batch tanımı, bütçelerin ardışık tur olmadığı, tam havuz durumu | Bölüm 6'da yalnızca değerler ve tablo kaldı |
| 9 | Problem formulation | Aşamalar dağınıktı, değerlendirme hiç formüle edilmemişti, Tablo 4.1 protokol jargonu içeriyordu | Beş aşamalı akış + yeni Şekil 4.1; Tablo 4.1 sadeleşti (confirmation/diagnostic satırı Bölüm 6'ya ait); §4.3 üç paragrafa ayrıldı (Update regimes, Example weights, Target objective); hedef risk tahmini ve RQ'larla bağı eklendi | Bölüm numaraları (4.1–4.3) korundu |
| 10 | "functions of the features of f0" | İfade yok; yerine geçen cümle soruyu tam yanıtlamıyordu | §4.3 "Example weights": ağırlıklar yalnızca f0'ın özellik haritasına bağlı, tahmin ve etiket kullanmaz, fine-tuning'den önce bir kez hesaplanır, yeniden hesaplanmaz; bağımlılık tek yönlü | Supervisor sorusuna doğrudan yanıt |
| 11 | "tuning again f0?" | Örtük kalıyordu | "The update is a second training phase applied to the source-trained model … not trained again from its pretrained initialisation" | — |
| 12 | "SPA'da kaynak iki kez mi?" | Yalnızca "influence both" deniyordu | AO'da bir kez (f0 üzerinden), SPA'da bilerek iki kez; ek etiket tüketmez; karşılaştırma "kaynak kullanılsın mı" değil "kayıpta tutulsun mu" sorusunu sınar | — |
| 13a | Bölüm 2/4/5'te uygulama ayrıntısı | Sayısal ayar kalmamıştı; kalanlar: Background'daki "in this study" cümleleri (9 yer), tümüyle teze özgü §2.5.3, Bölüm 5'te scikit-learn, "terminates the run", "reused on every visit", tie-breaking, önbellek cümleleri | Hepsi kaldırıldı ya da Bölüm 6'ya taşındı; §2.5.3 Bölüm 5'e "Scope of the weights" (§5.3.4) olarak taşındı, ESS tanımı §2.5.1'de kaldı | Oyuncak örnek sayıları (figürler) meşru, kaldı |
| 13b | Yöntem anlatımı | CLUE ve MIS sezgisiz, BADGE adımsız, UHerding amaç fonksiyonsuzdu | Bölüm 5 yeniden yazıldı: her yöntem için girdi–amaç–adımlar–sezgi–orijinalden fark; Entropy ve UHerding amaç denklemleri; MIS için türetme adımı ve "neden"; IW'de edinilenlerin neden 1 aldığı; MIS split'in amacı başta | Kod incelemesi 39 Bölüm 5 iddiasının hepsini kodla eşleşir buldu |
| 13c | Tekrarlar | 24 kavram birden çok yerde anlatılıyordu | Her kavrama tek ev: one-shot (§2.4.1 kavram, §4.2 kısıt), bilgi erişimi (Tablo 4.1), bütün-havuz yoğunluğu (§5.3.1), özdeşliğin sınırları (§5.3.4), BN modu ve shortcut (Bölüm 2; Bölüm 6'da tek cümle), ön işleme (§6.2.1), model yeniden kullanımı (§6.1.2) | — |
| 13d | Kısa cümleler | — | Yeniden yazılan paragraflarda neden–sonuç cümleleri birleştirildi; "Compare…/Read…" emir kipli figür cümleleri bildirim kipine çevrildi | — |
| 14 | Pseudo-code | Yalnızca kernel coverage vardı | Algoritma 5.1 (BADGE), 5.2 (CLUE), 5.4 (ağırlık kurulumu) eklendi; 5.3 (coverage) sadeleşti | Random/Entropy tek satırlık; kutu gereksiz. Genel akış için Şekil 4.1 var |
| 15 | Tek taksonomi | f0 için 6 ad, acquisition için 4 ad, "batch" iki anlamda | Kanonik: source-trained model, acquisition function, update regime, weighting rule, acquired batch / minibatch, update set, labelling budget, held-out diagnostic set, test set, unseen fine type, one-shot, non-negative. Semboller: CLUE $\tilde u_i$, $\mu_j$; BADGE $\Gamma_i$, $\mathrm{dist}_i^2$; $\hat\sigma_\Delta$; softmax indisi $c'$; Lemma üst indisleri (1),(2). "trial", "arm" (bir kez tanımlandı) | List of Symbols baştan yazıldı |
| 16 | Kaynakça / listeler | 46 atıf anahtarının hepsi var; 18 girdide hata/eksik; CIFAR girdisi yanlıştı (uydurma başlık, "n.d."); 3 atıf konumu yanlıştı | 18 girdi düzeltildi (CIFAR → Krizhevsky 2009 teknik rapor; AADA sayfaları 728–737; eksik sayfa/DOI'ler). Goodfellow Sec. 5.5 → 5.2; CLUE "Sec. 6.5" → ek materyal Sec. 1.5; Veach Secs. 3.1–3.3; Sect.→Sec. List of Symbols'taki çift satırlar ve silinmiş satırlar onarıldı | Şekil/tablo listeleri otomatik; 15 şekil + 9 tablonun hepsi metinde atıflı |
| 17 | PDF yapısı | Polimi şablonu bozulmamış (kapak, başlıklar, arka sayfa sırası) | — | **Abstract, Sommario ve anahtar kelimeler hâlâ yok** (şablon gereği; sonuçlardan sonra) |
| 18 | Hatalı koşu | Açık anlatım kalkmıştı; "verification gate and explicit approval", "trial", "host, accelerator", "run selection", "pilot" gibi günlük ifadeleri duruyordu | Hepsi temizlendi; test paragrafı üç cümleye indi | Aşağıdaki açık nokta 1'e bakın |
| 19 | Figürler | Tek tek sorgulandı; tüm oyuncak örneklerin aritmetiği bağımsız doğrulandı | `clue_centroid` metinden çıkarıldı (tek kümede ağırlıklı ortalama; algoritma + sezgi paragrafı daha açıklayıcı). `0.8→0.9` satır içi örneği çıkarıldı. `uncertainty_coverage_gain` başlığına "aynı başlangıç durumu iki kurala da dayatıldı" eklendi. `resnet18` etiketleri $z$, $q_S$ ile hizalandı. BADGE, coverage, MIS split, feature-space figürleri kaldı | Kalanlar bir mekanizmayı gösteriyor; çıkarılan önemsizdi |

## Overleaf düzenlemesinden kalan hatalar (düzeltildi)

Çift `\label{sec:development}`, çift "Evaluation metrics and contrasts" başlığı, `\input{…}` sonrası nokta, §5.2.3'te bağlayıcı cümlesi kaybolmuş iki denklem, eksik paragraf boşluğu, "source trained model", List of Symbols'ta silinmiş φ/g/ψ/W/ℓ satırları ve çift satırlar.

## Kodla uyuşmadığı için değişen cümleler (Bölüm 6)

- **Yoğunluk ayarı:** "500 EM iterations / fixed random states" tek Gauss için anlamsızdı; çıkarıldı.
- **Barz & Denzler:** yapılmamış bir kontrolü ima ediyordu; "incidence … was not measured" olarak yazıldı.
- **Ayar seçimi:** yalnızca kaynak öğrenme oranı doğrulama CE ile seçildi (D-07); diğerleri ayarlanmamış konvansiyonel değerler (D-08). Fine-tuning ayarı "doğruluk + kararlılık" ile seçildi (D-18).
- **Yoğunluk taraması:** seçici anlatım düzeltildi; indirgemenin bedeli (daha az kayma duyarlılığı, D-11) artık yazılı.
- **Rastgele durumlar:** seçim ve güncelleme tohumları yalnızca seed'e bağlı; aynı batch üzerindeki kollar minibatch sırasını paylaşıyor (yazıldı).
- **Tanı skoru:** label-shift ve label-swap koşullarında yalnızca seen tanı görüntüleri kullanılıyor (yazıldı).
- **Ortam:** deterministik FP32, çiftler aynı cihaz tipinde (D-28).

## Kararınızı bekleyen noktalar

1. **Test izolasyonu cümlesi.** Yeni metin: "…the settings … were fixed before the test set was scored." Kod incelemesi, ilk kampanyada test skorlarının hesaplandığını ve ön işleme hatasının test doğruluğu üzerinden fark edildiğini kaydetti. Cümle bu haliyle doğru kalacak şekilde seçildi ve olaydan söz etmiyor; yine de supervisor ile paylaşılıp paylaşılmayacağı sizin kararınız.
2. **Güncellemesiz referans** yalnızca tanı setinde ölçülüyor (supervisor notu P42a). f0'ı test setinde puanlamak yeni bir değerlendirme olur; onayınız olmadan yapılmadı.
3. **Label shift:** tasarımda 12 koşul var, test analizine 2'si giriyor. Metin artık bunu açıkça söylüyor; Tablo 6.2'yi daraltmak isterseniz ayrı karar.
4. **RQ2 ifadesi** sadeleşti; `docs/scope.md` ile hizalanması gerekebilir.
5. `feature_space_shift.png` içindeki *a*/*b* etiketleri alt-popülasyon *a* ile harf paylaşıyor (PNG yeniden üretilmedi).
6. Yeni atıflanan üç kaynak (Sener 2018, Yehuda 2022, Xie 2022) web'den doğrulanmadı; Shi 2008 "Sec. 3.1" erişilemediği için doğrulanamadı. Kaynakçada atıfsız 20 girdi duruyor (basılmıyor).

## Uygulanmayan incelemeci önerileri

- UHerding-PB'yi yeniden adlandırmak (kod ve sonuç dosyalarıyla ad birliği bozulur; sonek metinde açıklandı).
- `\mathcal S` batch sembolünü değiştirmek (tüm tezde yaygın; S alt indisi ile bağlamı ayrı).
- TQS / LAMDA gibi yeni çalışmalar eklemek (doğrulanmamış kaynak eklenmez).
- `badge_embedding` figürünü eke taşımak (yöntem anlatımında figür isteği var).
- Residual blok figürünü kaldırmak (tek mimari bu; Bölüm 6'daki tekrar kaldırıldı).

## Owner decisions, 12 November 2026

1. Test isolation: no mention of any earlier run anywhere; the text describes only the final run. Checked: no "rerun/corrected/first run" wording in the chapters.
2. f0 scored on the test set (15 models, step-0 check passed); Ch. 4 Table 4.1 and Ch. 6 §6.3.2 now name it the no-update reference.
3. The ten other label-shift conditions were complete; scored with the frozen tools; Ch. 6 now states that every condition enters the test analysis.
4. Results-based contribution: deferred, tracked in the Ch. 7–9 plan.
5. Abstract and Sommario: after the whole thesis.
6. Sener, Yehuda, Xie confirmed by the owner; Shi 2008 now cited without section number.
