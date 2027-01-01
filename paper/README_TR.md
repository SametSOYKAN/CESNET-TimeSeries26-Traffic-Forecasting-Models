# CESNET-TimeSeries26 · Makale ekleri ve deney kodları

[Ek Tablolar S1–S5](supplement/CESNET_TNSM_S1_S5_TR.pdf) · [English tables](supplement/CESNET_TNSM_S1_S5_EN.pdf) · [Sayısal dosyalar](supplement/) · [Kod lisansı](../LICENSE)

Samet Soykan ve Filiz Ersöz

[116 ana betiğin](../docs/SIRA.md) sırası korunmuştur. Bu klasördeki 19 Python dosyası, makalenin ek analizleri, istatistiksel kontrolleri, şekilleri ve ek tabloları içindir. Tarihsel test dönemi daha önce incelenmiştir. Ek deneyler geriye dönük duyarlılık analizidir.

## Ham veri olmadan kontrol

Depo kökünden Python 3.12 ile çalıştırın. Kontrollerde `assert` kullanıldığından `-O` seçeneğini kullanmayın. İlk komut yalnızca Python standart kütüphanesini gerektirir.

```sh
python paper/run.py check
python -m pip install -r requirements.txt
python paper/run.py verify
```

| Makale bölümü | Dosya ve kontrol |
|---|---|
| Ek Tablo X ve S1–S2 | [112 test satırı](supplement/S1_S2_112.tsv). Her hedefte A01–A42 ve B01–B14 karşılaştırmaları bulunur. Dört ortak çift birer kez sayıldığında hedef başına 52 çift kalır. |
| IV-E ve S3 | [Ölçüm dönemi](supplement/S3_I26_15.csv), [medyanlar](supplement/S3_daily_medians.csv), [üst sınır](supplement/S3_cap.tsv) ve [yeniden eğitim](supplement/S3_refit.tsv). |
| IV-E ve Şekil 7–9 | [Profil sonuçları](inputs/profile_comparison.csv), [kurum hataları](inputs/institution_scores.csv) ve [analiz kodları](iv_e/). |
| S4 | [37 yapılandırma ve 74 sonuç satırı](supplement/S4_macro.csv). |
| IV-F ve S5 | [Ayar planı](iv_f/plan.json), [doğrulama](supplement/S5_validation.csv), [seçim](supplement/S5_selection.json), [test](supplement/S5_test.csv) ve [4. ve 8. tur](supplement/S5_checkpoints.csv). |

S1–S2 farkı karşılaştırılan modelden referans çıkarılarak hesaplanır. Holm düzeltmesi her hedef ve aile için ayrı yapılır. Birincil 378 test ve tekilleştirilmiş 358 hipotez bu iki keşifsel aileden ayrıdır. `verify` komutu 18.944 kurum düzeyi puan kaydını, uygunluk göstergelerini, Wilcoxon ve Holm sonuçlarını, birincil karşılaştırmaların 10.000 tekrarlı bootstrap aralıklarını, sıra testlerini, S4 sonuçlarını ve S5 tohum ortalamalarını denetler. Bu işlemde model eğitilmez.

Profil tablosunda iki dönemin aynı 18 ana modeli karşılaştırılır. Doğrulamada 255, tarihsel testte 256 kurum vardır. Eksik gün oranı ve değişim katsayısı eğitim döneminden hesaplanmıştır. Bu gruplar örtüşebilir. 252 ortak kurumla yapılan dönem karşılaştırması ayrıdır. Yöntem ve kontroller [doğrulama kaydında](VERIFICATION.md) açıklanmıştır.

## Günlük modelleri yeniden eğitme

J. Koumar, K. Hynek, K. Jeřábek ve P. Šiška tarafından yayımlanan [CESNET-TimeSeries26](https://doi.org/10.5281/zenodo.21945629) ana koleksiyonunun kurumsal günlük HDF5 dosyasını açın. Aşağıdaki örnek yolu dosyanın konumuna göre değiştirin. Windows’ta da komutlar depo kökünden çalıştırılır. Her deney için yeni bir çıktı dizini kullanın.

```sh
python -m pip install -r paper/requirements.txt
python paper/run.py iv-e --daily "../CESNET-TimeSeries26-institutions-1_day.h5" --out work/olcum01
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python paper/run.py iv-f --daily "../CESNET-TimeSeries26-institutions-1_day.h5" --out work/ayar01
```

Dosyanın SHA-256 özeti ve 996 UTC tarihi kontrol edilir. Eksik gözlemler sıfırla doldurulmaz. 269 eğitim kurumu, ortak maskeler ve örnekleme sırası sabit tutulur. Günlük dosyadan daha kısa zaman çözünürlüklerinin uygunluğu türetilmez.

**IV-E.** 21 Mayıs–4 Haziran 2024 tarihleri arasındaki 15 güne denk gelen hedef ve gecikmeli girdiler takvim korunarak eğitimden çıkarılır. L-Rd, L-Hd ve G-Rd yeniden eğitilir. N7 aynı kalır. Ana karşılaştırma için `Test` ve `masked` satırları kullanılır. `padded` bir gün daha içerir. Ölçüm dönemiyle eşzamanlılık, akış sayısındaki artışın nedenini kanıtlamaz. Özgün günlük tahmin arşivi de varsa `iv-e` komutuna `--archive "../CESNET_Replication/date_exclusion/inputs/archive.tsv.gz"` eklenebilir. Bu dosya olmadan yalnız arşivdeki tek tek günlük tahminlerle ek karşılaştırma atlanır.

**IV-F.** İlk 631 gün eğitimde kullanılır. Sonraki 100 günde günlük makro MAE’ye göre yedi model için birer ayar seçilir. Dört sinir ağında beş tohumun ortalaması alınır. Seçim 265 günlük tarihsel testten önce kaydedilir. Aynı ayarlar haftalık hedef için de kullanılır. Öğrenme hızı taraması sekiz turda yapılır. 4. ve 8. tur yalnız 0,001 için karşılaştırılır. Uyarlamalı erken durdurma sınanmamıştır. Üç L2 katsayısı da üst sınır olan 10’da seçilmiştir. CPU sonuçları ile özgün L4 sonuçları ayrı değerlendirilir.

## Şekiller ve kullanım izni

`python -m pip install -r paper/requirements-render.txt` ve ardından `python paper/run.py render --out work/sekiller01` çalıştırıldığında her iki dilde dokuzar şekil, yedi sayfalık İngilizce ek ve beş sayfalık Türkçe ek kayıtlı sonuçlardan oluşturulur. Gerekirse `LIBERATION_SANS_DIR` değişkenini LiberationSans-Regular.ttf ve LiberationSans-Bold.ttf dosyalarının bulunduğu klasöre ayarlayın.

[Özgün iş akışındaki](../README_TR.md) 24 tablonun yeniden puanlanması için eşleşen arşiv tahminleri gerekir. Bu paket ham veri setini, tam tahmin arşivini, öğrenilmiş ağırlıkları ve hesap bilgilerini içermez. 37 yapılandırmanın tamamı yeniden eğitilmez.

Özgün araştırma kodu [LICENSE](../LICENSE) koşullarıyla ticari olmayan amaçlarla ücretsiz kullanılabilir, değiştirilebilir ve paylaşılabilir. Ticari kullanım, **Samet Soykan ve Filiz Ersöz’ün her ikisinin de imzaladığı** ayrı bir yazılı lisansı gerektirir. Gerekli diğer izinler saklıdır. CESNET verileri, üçüncü taraf içerikleri, makale, şekiller ve ek tablolar bu kod lisansının kapsamı dışındadır.
