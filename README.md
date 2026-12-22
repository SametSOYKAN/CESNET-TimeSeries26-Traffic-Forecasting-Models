# CESNET-TimeSeries26  ·  Yeniden üretim kılavuzu

Samet Soykan ve Filiz Ersöz | Özel çalışma arşivi | 22 Aralık 2026

## Hızlı başlangıç

ZIP dosyasını tamamen açın. Windows'ta uzun dosya yollarından kaçınmak için kısa bir klasör adı kullanın. Aşağıdaki komutları bu dosyanın bulunduğu TNSM_Replication klasöründe çalıştırın. Doğrulanan ortam CPython 3.12.16, NumPy 2.3.5, pandas 2.2.3 ve SciPy 1.17.0 sürümlerini kullanır. Kurulum için internet veya yerel paket önbelleği gerekir. Sonuçları hesaplamak için GPU, bulut hesabı veya internet gerekmez.

### Windows PowerShell

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe reproduce.py

### Linux ve macOS

    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python reproduce.py

Normal Python kipini kullanın. Denetimleri devre dışı bırakan -O seçeneğini kullanmayın. Hata durumunda işlemi durduran kontroller, ilk olarak SHA256SUMS.txt kaydını ve aday seçim kurallarını sınar. Özgün dosyaların satır sonlarını değiştirmek de bütünlük kontrolünü etkiler.

Başarılı çalışmanın son satırı

    PASS: 37 configurations, 256 institutions, 5,248 institution-weeks. See results/.

Üretilen 24 CSV, results klasörüne yazılır. Tekrar çalıştırma bu klasördeki aynı adlı dosyaları günceller. Dağıtımdaki reference_results klasörü ve verified_run.txt, denetlenen örnek çıktıları içerir. İlk çalıştırma bu klasöre ihtiyaç duymaz. Ondalık ayracı noktadır. GUN günlük tahminleri, HAFTA yedi günlük tahminlerin toplamını belirtir. Dosyalarda kurum_id anonim kurum kodu, tau_utc pazartesi 00.00 UTC başlangıcı, gercek gözlenen akış sayısıdır. Akış sayıları tablolarda yuvarlanmadan önce hesaplanır.

## Hangi sonuç nerede?

| Makale | CSV veya girdi | Denetim |
| --- | --- | --- |
| Tablo II, III-B | eligibility.csv, data/validation_mask.tsv, data/protocol.json | 9.953 aday, 5.248 uygun kurum-hafta, doğrulamada 255, testte 256 ve iki dönemde ortak 252 kurum |
| Tablo III ve IV | macro.csv, institution_scores.csv, defined_counts.csv | 22 önceden belirlenen ve 15 keşifsel yapılandırma. 109 tahmin sütunundan kurum temelinde 37 yapılandırma ve iki hedef |
| Şekil 1–4 | figure_intervals.csv | Şekil 1 ve 2 için bin akış cinsinden 42 noktasal aralık. Şekil 3 ve 4 için hesaplanan 42 ek aralığın birimi yüzdedir |
| Birincil analiz | family378.csv, unique358.csv, nemenyi.csv | Ortak 378 sınama, yinelenen çiftler çıkarıldığında 358 sınama ve Nemenyi kararları |
| Tablo V | family14.csv, family42.csv | Her hedefte ayrı düzeltme. Aynı çiftin iki ailede bulunması bağımsız bir tekrar oluşturmaz |
| IV-D ve IV-E | cancellation.csv, seed_variation.csv | Haftalık toplamda dengelenen mutlak hata ve beş tekrardaki değişkenlik |
| Tablo VI, Şekil 6 | period_GUN.csv, period_HAFTA.csv, period_pairs.csv | Ortak 252 kurumda doğrulama ve test. 358 çiftin 78’inde daha düşük MAE veren model değişir |
| Şekil 7 ve Tablo VII | training_ratios.csv, training_cost.csv | Kayıtlı eğitim hataları ve süreler. Test MAE değerleri tahminlerden yeniden hesaplanır |
| Şekil 8 ve 9 | ranks_*.csv, case26.csv | Model sıraları, birincilik sayıları ve 26 numaralı kurumun hata dağılımı |
| Tablo VIII | transitions.csv | R günlük girdili yerel Ridge’i, N Naif-7’yi gösterir. İlk iki satırda hedef, son iki satırda dönem değişir |
| V-C | asymmetric.csv | Eksik ve fazla tahminin kayba ayrı katkıları. Makaledeki örnekte ağırlıklar sırasıyla 2 ve 1’dir |

## Yöntem ve dosya kapsamı

1. Aday seçiminde 47.06A çıktısındaki geçmiş, hedef, günlük toplam tutarlılığı, 631 günlük kapsama ve son mevsimsel gecikme bayrakları kullanılır. Uygunluk kararı ve ilk elenme gerekçesi yeniden hesaplanır. Eğitimde 269 kurum, doğrulamada 1.484 kurum-hafta ve tarihsel testte 36.736 kurum-gün vardır. Adayın uygunluğu tüm hedef haftası gözlendikten sonra kesinleşir.
2. 06B, 06C, 07A ve 07B adlarıyla başlayan günlük ve haftalık dosyalar sırasıyla yerel, global, ek modeller ve simetrik karşılaştırma aşamalarından gelir. Günlük ve haftalık kayıt anahtarları, gerçek değerler ve tüm tahmin toplamları karşılaştırılır. Her tohumun hatası ayrı hesaplanır. Kurum içinde hataların ortalaması alınır ve kurumlara eşit ağırlık verilir.
3. İki yönlü Wilcoxon sınaması ve Holm düzeltmesi ham tarihsel hatalardan hesaplanır. Arşivdeki test dosyaları hem çiftlerin önceden kaydedilmiş sırasını verir hem de hesapları karşılaştırmaya yarar. Fark, cmp eksi ref yönündedir. Kurum düzeyinde yerine koyarak 10.000 bootstrap örneklemi alınır. Tohum 47’dir. 2,5 ve 97,5 yüzdelikleri her tahmin içindir. Birden çok tahmin için eşzamanlı güven garantisi vermez. Haftalar ve tohumlar yeniden örneklenmez.
4. V-C için işaretli hata gerçek eksi tahmindir. Haftalık işaretli hatalar toplanır ve kayıp bu toplama uygulanır. Her satırdaki under ve over, olay başına koşullu hata yerine tüm gözlemlerin ortalamasına katkıyı gösterir. 1 ve 1 ağırlıkları MAE’yi verir. 2 ve 1 senaryosu makalede tartışılır. Ters yönlü 1 ve 2 sonucu yalnızca ek duyarlılık bilgisidir. Bu senaryolar gözlenmiş maliyetlere dayanmaz.
5. Denetim kayıtlarında 07A ve 07B tamamlanmıştır. data/07B_protocol.json dosyasında local_batch 32 ve local_epochs 40'tır. 512 çekimle her yerel ağ 640 güncelleme yapar. Bir global ağ turunda 269 kurumdan 64'er çekimle 17.216 örnek, her biri 64 örnek içeren 269 mini yığın vardır. Sekiz turda 2.152 güncelleme yapılır. Yalnızca bu ayarlara uyan 47_07B betiği arşive alınmıştır.

## İsteğe bağlı ham veri kontrolü

Resmî veri kaydı [CESNET-TimeSeries26, Zenodo](https://doi.org/10.5281/zenodo.21945629). Ham institutions.tar.gz arşivi bu ZIP'e eklenmedi. Aşağıdaki komutlarda sanal ortamın Python yorumlayıcısını kullanın. İlk komut, üç farklı çözünürlükteki sentetik gözlemlerle dosya okumayı, eksik ve yinelenen kayıtları ve toplam tutarlılığını sınar. İkinci komut için ham arşivin konumunu belirtin.

    python mask.py --self-test
    python mask.py "/path/to/institutions.tar.gz"

Tam arşiv seçeneği 47.05K protokolündeki SHA-256 değerini kontrol eder. Üç zaman eksenini ve 269 aday kurumun serilerini okuyarak aday kararları ve uygun satırları kayıtlı dosyalarla karşılaştırır. Bu teslimde sentetik arşiv testi ve kayıtlı 9.953 aday satırının denetimi çalıştırıldı. Ham arşivin tamamı tekrar okunmadı.

## Eğitim betiklerinin sınırları

original_scripts klasörü 45 özgün proje betiği içerir. Bunlar otomatik olarak çalışmaz. 47_01–47_04 veri hazırlama, pilotlar ve örneklem çizelgesini, 47_05 eğitim ve tarihsel test öncesi kontrolleri, 47_06 maskeyi ve test değerlendirmesini, 47_07A ve 47_07B keşifsel modelleri belgeler. Pilotları nihai analizden ayırmak için data/protocol.json içindeki iki panel ve 07A ile 07B kayıtları esas alınmalıdır.

Özgün eğitim iş akışı Colab dizinleri, ham kurum serileri, model dosyaları, ara kayıtlar ve sürüme bağlı eğitim ortamlarına dayanır. Bazı betikler çıktı dizinlerine yazar veya mevcut kayıtları kullanarak devam eder. Kopya bir çalışma alanı ve doğru girdi yolları olmadan bu betikleri topluca çalıştırmayın. requirements.txt yalnızca taşınabilir analiz kodunun gereksinimlerini içerir. Bu arşivde tüm model ağırlıkları ve eğitim ortamları bulunmaz. Eğitim, donanım süreleri ve doğrulama tahminleri baştan oluşturulmadı. Eğitim hataları, ölçülmüş süreler ve doğrulama dönemi kurum MAE değerleri kayıtlı girdilerdir.

## English quick guide

Extract the complete archive before running the commands above in this directory. Use CPython 3.12 with the pinned versions in requirements.txt. Run reproduce.py without optimization. No network connection, GPU, cloud account, or external dataset is needed after installing the packages. The script checks file integrity, replays the recorded eligibility decisions, and scores archived forecasts on a CPU. It writes 24 CSV files under results. Reference outputs are under reference_results.

Data keys are institution ID, Monday forecast origin in UTC, and day index for daily rows. GUN and HAFTA denote daily counts and weekly totals. Errors are scored separately for each seed before averaging within an institution. Institutions receive equal weight. The 378 primary entries contain 358 unique target-specific contrasts. The exploratory families contain 42 and 14 comparisons per target, with overlap. See family378.csv, unique358.csv, family42.csv, and family14.csv. Figure intervals are pointwise institution-bootstrap percentiles. Figs. 1 and 2 use thousands of flows. Figs. 3 and 4 use percentages. The asymmetric loss scenario in Section V-C doubles the contribution of shortfalls. Its weights are hypothetical.

The optional mask.py command expects the exact institutions.tar.gz from the linked Zenodo dataset. Its synthetic tests and the replay from saved eligibility flags were run for this release. Full raw-archive reconstruction and model refitting were not run. The original project scripts are for inspection. They depend on the original directory structure, intermediate manifests, model artifacts, and training environments. They are outside the portable CPU workflow. The public DOI identifies the dataset only. This private author archive has no public code DOI.
