# 38. Aşama — Bağımsız test öncesi kilitli deney protokolü

**Durum:** Ön kayıt niteliğinde protokol taslağı. 2026-11-10 tarihinde, bağımsız test çıktıları incelenmeden hazırlandı. **Bu aşamada test verisi okunmadı, eğitim veya tahmin yapılmadı.** Bağımsız test uygulamasına başlamadan önce bu belgenin değişmez sürümünü saklayın.

## 1. Araştırma kapsamı
- **AS1:** Önceden belirlenmiş dört stratejinin gelecekteki kronolojik dönemdeki tahmin doğruluğunu karşılaştırmak.
- **AS2:** Hata düzeylerinin test dönemi içinde nasıl değiştiğini betimlemek. Bu, koşullu concept drift'in doğrudan testi veya nedensel açıklaması değildir.
- **AS3:** Aylık yeniden eğitimin, aynı model ailesinin sabit sürümüne göre performans farkını ve ek `fit()` maliyetini karşılaştırmak.

## 2. Kesin veri sınırları (UTC)
- **Eğitim/veri geliştirme ve nihai başlangıç eğitim havuzu:** `2023-10-09T00:00Z <= t < 2025-10-09T00:00Z`. İlk yılın ardından gelişme aşamalarında kullanılan 2024-10-09–2025-10-08 dönemi, bağımsız testten **önce** olduğu için nihai başlangıç eğitimine dahil edilebilir.
- **Bağımsız son test:** `2025-10-09T00:00Z <= t < 2026-06-30T22:00Z` (orijinal saat ekseninin son saati 2026-06-30 21:00 UTC; 6.358 takvim saati).
- **Kurumlar:** Yalnızca ilk eğitim yılındaki kapsama kuralıyla önceden seçilmiş 276 kurum. Test kapsamasına veya test hata sonuçlarına bakarak kurum seçilmeyecek.
- **Saatlik girdiler:** Aynı kurumdaki `n_flows(t-1)`, `n_flows(t-24)`, `n_flows(t-168)`; hedef `n_flows(t)`. Özellik ve hedefe `log1p` dönüşümü. Test içindeki geçmiş saatler, *yalnızca tahmin anında mevcut olduğu varsayılan gözlem* olarak gecikme girdisi olabilir; gelecek gözlem ve hedef kullanılamaz. Bu yöntem **her saat güncellenen gerçekleşmiş geçmişe dayalı tek-adım ileri tahmin** olup, test başlangıcında tüm ufkun çok adımlı tahmini değildir.
- **Eksik gözlem:** Eksik hedef veya üç gecikmeden biri eksikse saat dışlanır; eksikler sıfır yapılmaz, doldurulmaz. Dört strateji daima aynı kurum-saat örneklerinde karşılaştırılır. Her değerlendirme penceresinde en az 100 geçerli örnek eşiği, geliştirme çalışmalarından aynen korunur. Eşik altında kalan kurum-pencere dört strateji için birlikte çıkarılır; çıkarılma ve kapsam oranı raporlanır. Testte boş kalan kurumlar sessizce çıkarılmaz; kurum kapsamı ve nedenleri ayrıca raporlanır.

## 3. Dört önceden sabitlenen strateji
1. **S1 — ridge_sabit:** Ridge `alpha=1.0`, `fit_intercept=True`, `solver='svd'`. 2025-10-09 öncesi uygun verilerle **bir kez** eğitilir; tüm testte sabittir.
2. **S2 — ridge_aylik_expanding:** Aynı Ridge ayarları; test başlangıcında S1 ile aynı model, sonraki pencerelerin başında yalnızca o tarihten önceki bütün uygun geçmiş gözlemlerle yeniden eğitilir.
3. **S3 — hgb_sabit:** scikit-learn `HistGradientBoostingRegressor(loss='squared_error', learning_rate=0.06, max_iter=100, max_leaf_nodes=15, max_depth=5, min_samples_leaf=50, l2_regularization=1.0, early_stopping=False, random_state=42)`. 2025-10-09 öncesi uygun verilerle **bir kez** eğitilir ve sabit kalır.
4. **S4 — hgb_aylik_expanding:** Aynı HGB ayarları; test başlangıcında S3 ile aynı model, sonraki pencerelerin başında yalnızca o tarihten önceki uygun geçmiş gözlemlerle yeniden eğitilir.

**Birincil önceden seçilmiş strateji S4 (aylık HGB)**: Seçim 37. aşamadaki geliştirme sonuçlarına dayanır. S1, S2, S3 önceden sabitlenen karşılaştırıcılardır. Testte ek algoritma, parametre araması veya yeni güncelleme eşiği uygulanmaz.

## 4. Aylık kesimler ve geçmiş veri disiplini
- Geliştirme ile birebir uyum için pencereler takvim ayının 1'i değil **ayın 9'u 00:00 UTC** başlangıcına göre tanımlanır.
- Test pencereleri 2025-10-09, 11-09, 12-09, 2026-01-09, 02-09, 03-09, 04-09, 05-09, 06-09 başlangıçlıdır. Son pencere 2026-06-30T22:00Z anında sona eren **kısmi** penceredir. Bütün pencerelerin gün sayısı ve kapsamı ayrıca raporlanır.
- Bir pencereyi tahmin eden modelin eğitime kabul ettiği hedef zaman damgaları **kesinlikle pencere başlangıcından küçüktür**. Güncelleme her kurum için geçmiş veriyi genişleterek kullanır; kayan pencere değildir. İlk pencere sabit ve güncellenen sürümde aynı ilk modelden üretilir.
- Eğitim verisine katılan bir saat için hedef ve üç gecikmenin tamamı gözlenmiş olmalıdır. Tahmin sınırı, aynı tarihli gelecekteki hedef değerlerine dayanamaz.
- Geliştirmede kullanılan tahmin sonrası dönüşüm korunur: `expm1(clip(pred_log, 0, max(train_log_target) + ln(10)))`. Üst sınır yalnızca modelin eğitildiği geçmiş veriden hesaplanır.

## 5. Önceden sabitlenen değerlendirme ölçütleri
- **Birincil ölçüt:** Her kurum için tüm uygun test saatlerinin tek parçada hesaplanan SMAPE değeri; 276 önceden seçilmiş kurumun **medyanı**. Bütün kurumların testte yeterli geçerli gözlemi yoksa fiilen değerlendirilen kurum sayısı ayrıca bildirilir.
- **SMAPE formülü:** Saat başına `200*abs(y-yhat)/(abs(y)+abs(yhat))`; her ikisi 0 ise katkı 0. Kurum SMAPE'si uygun saatlerin aritmetik ortalamasıdır.
- **İkincil ölçütler:** Kurum başına MAE; `100*sum(abs(y-yhat))/sum(abs(y))` ile WAPE (payda 0 olduğunda tanımsız olarak raporlanır); RMSE; değerlendirme saati sayısı ve kapsam yüzdesi; toplam ve kurum başı `fit()` süreleri ve model eğitim olayları. WAPE ve SMAPE **aylık metrik ortalamalarından türetilmez**; tüm dönem tahmin ve gerçeklerinden yeniden hesaplanır.
- **Birincil eşleşik karşılaştırmalar:** S4–S3 (HGB aylık güncelleme etkisi), S2–S1 (Ridge aylık güncelleme etkisi), S4–S2 (güncellenen model aileleri), S4–S1 (basit sabit referans). Negatif SMAPE farkı ilk strateji lehinedir. Kurum bazlı eşleşik farkların medyanı, farkı negatif olan kurum sayısı ve dağılım çeyrekleri raporlanır. **Medyanların farkı, eşleşik farkların medyanından ayrılır.**
- **Belirsizlik:** Kurum düzeyinde eşleşik farkların dağılımı ve uygun olduğunda kurumları yeniden örnekleyen, tohum ve tekrar sayısı önceden sabitlenen bootstrap %95 aralıkları; kurumlar arası ortak şoklar olabileceğinden bu aralıklar kurumlar arası tam bağımsızlık varsayımına dayalı kesin genelleme kanıtı değildir. Bu protokolde tekrar sayısı **2000**, RNG tohumu **20261110** olarak sabitlenmiştir.
- **Dönemsellik:** Test pencere bazında hata ve performans farkları betimleyici olarak verilir. Son kısmi ay tam aylarla doğrudan eşit süreli karşılaştırılmaz. Ortak kesinti saatleri ve lag kaynaklı kapsam kaybı ayrı raporlanır.

## 6. Analiz disiplini ve kapanış
- Bağımsız test yalnızca bir defa önceden belirlenen karşılaştırma için açılır; testteki sonuçlara göre `alpha`, HGB parametreleri, lag seçimi, ayın 9'u kuralı, minimum örnek sayısı veya kurum kümesi değiştirilmez.
- Test sonucu beklentiyi doğrulamazsa bu da nihai bulgu olarak raporlanır. Sonradan yapılan her çalışma yeni/keşifsel analiz olarak ayrı etiketlenir; testin bağımsızlık iddiası tekrar edilmez.
- Kullanıcı kodu Colab'da çalıştırmadan önce bu protokolün sürümünü, veri arşivinin kimliğini ve yürütme ortamı sürümlerini kaydetmelidir.
- **Donanım:** CPU; mevcut scikit-learn Ridge ve HistGradientBoostingRegressor GPU'yu otomatik kullanmaz.

## 7. Ön kontroller
- Hazırlanan geliştirme raporunda 276 kurum, 3.297 kurum-ay, strateji başına 2.393.192 uygun kurum-saat bulunduğu teyit edildi (37. aşama).
- 2025-10-09 ve sonrasındaki orijinal test hedefleri bu belge hazırlanırken **okunmadı**.
- 38. aşama yalnızca bu önceden belirlenmiş protokolün kilitlenmesidir; 39. aşama bağımsız test yürütmesidir.
