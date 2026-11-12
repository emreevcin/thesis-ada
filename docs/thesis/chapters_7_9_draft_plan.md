# Bölüm 7–9 taslak planı (değişime açık) — 12 Kasım 2026

Dayanak: çekirdek resmî test skorları (45 paket), bugün puanlanan 10 label-shift koşulu (50 paket) ve f0'ın test skorları ([kayıt](../confirmation/label_shift_and_source_model_scoring_record.md)). Bütün sayılar 5 seed üzerinden ortalama ± %95 t aralığıdır. "Bütçe-ortalaması", tam havuzun altındaki 7 bütçe ve %20'ye kadar olan 4 bütçe üzerinden alınıyor (protokol §5). Aşağıdaki gözlemler yön göstermek içindir; metne girmeden önce her biri tablo/şekil ile tekrar doğrulanacak.

## Sonuçlardan çıkan ana tablo (yönlendirici)

| Soru | Gözlem | Kaynak |
|---|---|---|
| Güncelleme f0'dan iyi mi? | SPA her koşulda f0'ın üstünde. AO en küçük bütçede ρ=1 dışında her koşulda f0'ın 4–23 pp altında. | f0 skorları + Equal kollar |
| RQ1, alt-popülasyon kayması | SPA'da altı fonksiyondan beşi Random'ı +1.1–1.7 pp geçiyor (ρ=0.6, 1, class-dependent); MaxHerding-U en zayıf. | budget_averaged |
| RQ1, label shift | Kazanç her yerde < 0.5 pp; kontrolle fark yok. | label_shift budget_averaged |
| RQ1, label swap | Yalnızca kaynağa koşullu/koşulsuz MaxHerding SPA'da anlamlı (+1.0, +0.7). | budget_averaged |
| RQ1 × rejim | AO'da aktif fonksiyonlar Random'ın sıklıkla altında; etkileşim (SPA−AO) çoğunlukla pozitif. | regime interaction |
| SPA − AO | ρ=0'da +1.5, label shift'te +1.4…+5.3 (common oranı büyüdükçe artıyor); ρ=1'de −2.0, label swap'ta −4.9. | SPA − AO [equal] |
| RQ2 | IW ≈ 0 ya da hafif negatif. MIS ve MIS split ρ=1'de ≈ +0.8–0.9; MIS − MIS split ≈ 0 → etki grup payından, grup içi ağırlıktan değil. Label shift'te tek istisna: common 10'da MIS − MIS split +0.35. | RQ2 contrasts |
| Kaynak maruziyeti | f0 ρ=1'de 70.4 → 76.4 (k=10) → 79.2 (k=20). | f0 skorları + exposure contrasts |

## Bölüm 7 — Results (başlık ve anlatım sırası)

Yapı ilkesi: önce "güncelleme ne kazandırıyor" (bağlam), sonra RQ1, kaynak tekrar kullanımı, RQ2, duyarlılık analizi. Her alt bölüm aynı sırayla ilerliyor: soru → ana şekil → sayısal özet → kısa gözlem. Yorum Bölüm 8'e kalıyor.

**7.1 Reading the results** (kısa)
- Raporlanan büyüklükler, aralıkların anlamı, bütçe-ortalaması, 5 geçerli çift.
- **Tablo 7.1:** koşul başına f0 doğruluğu, tam havuz AO ve SPA doğruluğu (no-update ve tam bilgi referansları).

**7.2 What a single update achieves**
- **Şekil 7.1:** öğrenme eğrileri (ρ = 0, 0.6, 1; SPA ve AO satırları), f0 için yatay çizgi eklenmiş hali.
- **Şekil 7.2:** diğer kaymalar için aynı eğriler.
- Gözlem: AO küçük bütçede f0'ın altına iniyor; SPA inmiyor.

**7.3 RQ1: acquisition functions against random selection**
- *7.3.1 Subpopulation shift:* **Şekil 7.3**, fonksiyon başına Random'a göre kazanç (forest plot, SPA ve AO yan yana; ρ = 0.6, 1, matched uniform, class-dependent).
- *7.3.2 Label shift:* **Şekil 7.4**, ısı haritası (satır: rare/common × oran 2/5/10 ve kontrolleri; sütun: fonksiyon; hücre: kazanç, anlamlılık işaretli), SPA ve AO iki panel.
- *7.3.3 Pure posterior drift:* **Şekil 7.5**, değişen ve değişmeyen fine type'larda doğruluk (mevcut `posterior_swap_slices`) ve kazanç.
- *7.3.4 Dependence on the update regime:* **Tablo 7.2**, etkileşim (SPA kazancı − AO kazancı), koşul × fonksiyon.

**7.4 Reusing the source examples**
- **Şekil 7.6:** aynı batch üzerinde SPA − AO, bütçeye karşı (koşul grupları ayrı panellerde, sıfır çizgili).
- **Şekil 7.7:** label shift'te SPA − AO'nun oran r ile değişimi (rare vs common).

**7.5 RQ2: weighting rules**
- *7.5.1 What the weights do:* **Şekil 7.8**, etiketsiz tanılar (α ve ESS payı; mevcut `weight_diagnostics`), α/β oranı.
- *7.5.2 Weighted against equal updates:* **Şekil 7.9**, IW, MIS, MIS split − Equal (mevcut forest plot, 12 label-shift koşuluyla genişletilmiş).
- *7.5.3 Share against within-group variation:* **Şekil 7.10**, iki panel: MIS − MIS split (grup içi) ve MIS split − Equal (pay), koşul başına.

**7.6 Sensitivity to source exposure**
- **Tablo 7.3:** k = 0, 10, 20'de f0 ve güncellemelerin doğruluğu.
- **Şekil 7.11:** rejim ve ağırlık kontrastlarının k ile değişimi (mevcut `exposure_change`).

**7.7 Summary of the results:** **Tablo 7.4**, koşul ailesi × soru, yön ve anlamlılık. Bölüm 8 bu tablodan başlıyor.

Ek (Appendix B): bütçe başına kontrast tabloları, kayıp (cross-entropy) sonuçları, makro sınıf recall'u, alt grup skorları.

## Bölüm 8 — Discussion

- **8.1 When deliberate selection pays off:** alt-popülasyon kaymasında belirsizlik ve hibrit fonksiyonlar Random'ı geçiyor. Label shift'te yeni görünüm yok, seçim fark yaratmıyor. Label swap'ta yalnızca kapsama tabanlı fonksiyonlar etkilenen bölgeye ulaşıyor (Lemma 2.1 ile ilişki: etiketsiz bilgi değişimi gösteremiyor, ama kapsama şans eseri değil yapı gereği ulaşıyor olabilir; hipotez, test edilecek). Hacohen et al.'ın bütçe bulgusuyla karşılaştırma.
- **8.2 The role of the source data in the update:** SPA'nın küçük bütçede koruduğu, AO'nun f0'ın altına düşmesi (aşırı uyum / az örnek). SPA − AO'nun ρ=1 ve swap'ta işaret değiştirmesi: kaynak eski karar kuralını ya da eksik görünümü taşıyınca zarar veriyor (negatif transfer, Wang et al.).
- **8.3 Why weighting changes little:** etki büyük ölçüde grup payından geliyor (MIS ≈ MIS split). IW'nin kaynak satırlarını yeniden dağıtması, payı değiştirmeden işe yaramıyor. PCA-8 yoğunluğun düşük kayma duyarlılığı, Byrd & Lipton bulgusu ve sınırlı adım sayısı birlikte tartışılacak.
- **8.4 Source coverage of new subpopulations:** k ile f0'ın iyileşmesi ve kontrastlardaki değişim; "hiç yok" ile "nadir" ayrımı.
- **8.5 Practical guidance:** ne zaman SPA, ne zaman hangi fonksiyon, ne zaman ağırlık gereksiz (yalnızca destekli bulgular).
- **8.6 Limitations and threats to validity:**
  - Tek veri kümesi (CIFAR-100 alt kümesi), 32×32 görüntü, tek omurga.
  - 5 seed, çoklu karşılaştırma düzeltmesi yok.
  - Sabit ince ayar reçetesi.
  - PCA-8 yoğunluk.
  - Ölçülmemiş yakın-kopyalar.
  - Seçimin tek turlu olması.
  - Doğal kaymaların (PACS) yokluğu.

## Bölüm 9 — Conclusion

- **9.1 Summary:** problem ve yaklaşım, tek paragraf.
- **9.2 Answers to the research questions:** RQ1 ve RQ2 için birer kısa, kanıta bağlı yanıt.
- **9.3 Contributions revisited:** §1.4 maddeleri, sonuçla birlikte. Bulguya dayalı katkı maddesi §1.4'e de burada eklenecek (beklemede, unutulmayacak).
- **9.4 Future work:**
  - Doğal kaymalar.
  - Etiket bilgisini kullanan ağırlıklar.
  - Yinelemeli acquisition ile karşılaştırma.
  - Farklı yoğunluk tahmincileri.
  - Ön-ince ayar bütçe paylaşımı.

## Şekil üretimi notları

- Mevcut 7 şekil (`figures/confirmation_official_test/`) yeniden kullanılabilir. Eksen etiketlerindeki "official-test" ifadesi tezde "test" olarak değişecek, f0 çizgisi eklenecek, label-shift koşulları dahil edilecek.
- Yeni: label-shift ısı haritası, SPA − AO bütçe eğrisi, oran trendi, pay/grup-içi ayrıştırma paneli.
- Hepsi `src/figures.py` ve `docs/figure_style.md` ile, sabit yöntem renkleriyle çizilecek.

## Açık kalanlar (unutulmamalı)

1. §1.4'e bulguya dayalı katkı maddesi (Bölüm 7 bittikten sonra).
2. Abstract, Sommario ve anahtar kelimeler (bütün tez bitince).
