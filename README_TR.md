# CESNET-TimeSeries26 | Kurumsal IP akış tahmini

[English](README.md) · [**116 betiğin sırası**](docs/SIRA.md) · [CSV listesini aç](docs/SIRA.csv) · [133 Colab hücresi](docs/COLAB.md) · [Sürüm kararları](docs/KILAVUZ.md) · [PDF dizini](docs/GitHub_Kod_Sirasi.pdf)

Çalışma, kurumların gelecek yedi gündeki IP akış sayılarını 10 dakikalık, saatlik ve günlük girdilerle tahmin eder. Modeller aynı kurum ve haftalarda karşılaştırılır. Yedi günlük tahminin toplamı haftalık tahmini verir. Tarihsel test dönemi daha önce incelenmiştir.

## Hakem incelemesine buradan başlayın

[Hakem kılavuzu](review/README.md) · [Veri kaynağı ve kullanım koşulları](DATA_NOTICE.md) · [Türkçe ek tablolar](paper/supplement/CESNET_TNSM_S1_S5_TR.pdf)

Depo kökünde, temiz bir Python 3.12 ortamında çalıştırın.

```sh
python -m pip install -r requirements.txt
python review/check.py
```

Bu kontrol için ham veri veya GPU gerekmez. Tablo VIII’in ilk satırı için günlük tahmin gerektiğinden standart çalıştırmada o satır atlanır. Günlük HDF5 verisi ile [IV-E deneyini](paper/README_TR.md) çalıştırdıktan sonra `python review/check.py --event work/olcum01` komutu dört satırı da kontrol eder. Tablo IX’un tamamı arşivdeki kurum puanlarından doğrulanır. Yeni kontrol, özgün 116 betiğin ve makale eklerindeki 19 betiğin dışındadır.

## Makale sonuçlarını inceleme

[Ek Tablolar S1–S5](paper/supplement/CESNET_TNSM_S1_S5_TR.pdf) · [İngilizce ekler](paper/supplement/CESNET_TNSM_S1_S5_EN.pdf) · [IV-E](paper/iv_e/) · [IV-F](paper/iv_f/) · [Çalıştırma kılavuzu](paper/README_TR.md) · [Kod lisansı](LICENSE)

116 ana betiğin numaraları korunmuştur. Makale analizleri ve kontrolleri ayrı `paper/` dizinindedir. `python paper/run.py check` ile başlayın. `requirements.txt` kurulduktan sonra `python paper/run.py verify` komutuyla ham veriye gerek kalmadan sonuçları denetleyebilirsiniz.

## Nereden başlamalıyım?

| Amacım | İzleyeceğim yol |
|---|---|
| Makaledeki arşivlenmiş sonuçları doğrulamak | **115–116** için aşağıdaki `replay` komutu |
| Modellerin nasıl eğitildiğini anlamak | **049–104** arası veri, maske, eğitim ve protokol incelemesi |
| Tarihsel testi incelemek | **106 → 108 → 109 → 110 → 111** |
| Ek model, maliyet ve yerel–global karşılaştırmasını görmek | **112 → 113**. 114 aynı kontrolün alternatif sürümüdür. |
| Tezin önceki saatlik çalışmasını izlemek | **001–048**. Önce [39. adım notunu](docs/KILAVUZ.md) okuyun. |

## Hızlı kontrol

Kök klasörde şu iki komut yalnızca Python gerektirir. İkincisi örnek olarak tarihsel test bölümünü gösterir. Tüm listeyi görmek için `--phase 10` bölümünü kaldırın.

```sh
python workflow.py check
python workflow.py list --phase 10
```

### Windows PowerShell

Kısa bir klasör yolu kullanın. Python 3.12 ile ayrı bir ortam oluşturun.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe workflow.py self-test
.\.venv\Scripts\python.exe workflow.py replay --input "..\Soykan_Ersoz_TNSM_R1.zip" --out work/run01
```

### Linux ve macOS

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python workflow.py self-test
.venv/bin/python workflow.py replay --input "../Soykan_Ersoz_TNSM_R1.zip" --out work/run01
```

İlk üç komut veri arşivi gerektirmez. Son komut, erişiminiz olan arşivin gerçek yolunu gerektirir. `--input` için arşiv, çıkarılmış tekrar üretim klasörü veya içindeki `data` dizini verilebilir. Her yeni çalışmada farklı bir çıktı yolu kullanın. Mevcut klasörün üzerine yazılmaz. 24 tablo `work/run01/results/` altında oluşur. Sonuçlar yeniden hesaplanırken model eğitilmez.

## Klasörler

| Bölüm | Sıra | İçerik | Betik |
|---|---|---|---:|
| 01 | 001–024 | [Veri kalitesi ve takvim](src/01_data/) | 24 |
| 02 | 025–038 | [Saatlik tez deneyleri](src/02_hourly/) | 14 |
| 03 | 039–048 | [Kaynak ve düzeltme denetimleri](src/03_audits/) | 10 |
| 04 | 049–056 | [Üç çözünürlük, ortak maske ve Ridge](src/04_panel/) | 8 |
| 05 | 057–065 | [Global eğitim tasarımı ve ilk deneyler](src/05_design/) | 9 |
| 06 | 066–076 | [Yerel modeller ve hata analizi](src/06_local/) | 11 |
| 07 | 077–088 | [Global modeller ve ortak eğitim sırası](src/07_global/) | 12 |
| 08 | 089–094 | [Strateji, tohum ve doğrulama](src/08_strategy/) | 6 |
| 09 | 095–104 | [Test öncesi denetim ve sabit protokol](src/09_protocol/) | 10 |
| 10 | 105–111 | [Tarihsel test ve dönemler arası karşılaştırma](src/10_historical/) | 7 |
| 11 | 112–114 | [Keşifsel modeller ve maliyet](src/11_extensions/) | 3 |
| 12 | 115–116 | [Kayıtlı tahminleri yeniden puanlama](replication/) | 2 |

Sayılar arşive alınan sürümleri de içerir. 106 araştırma ve yardımcı betik `src/`, sekiz tarihsel dosya [archive/](archive/README.md), iki yeniden üretim betiği `replication/` altındadır. Yeni `workflow.py` aracı bu sayılara dahil değildir.

[Uygulama kılavuzu](docs/KILAVUZ.md) hangi sürümlerin birlikte çalıştırılmaması gerektiğini açıklar. [Test kaydı](docs/CHECKS.md) doğrulama kapsamını ve ortam sürümlerini gösterir. Tam veri seti, tahmin arşivleri, öğrenilmiş ağırlıklar ve kişisel Drive bağlantıları pakete eklenmemiştir. Kurum 26 için 15 günlük seçki ve özetler [veri notunda](DATA_NOTICE.md) açıklanmıştır.

## Kodun kullanım koşulları

Özgün kod [LICENSE](LICENSE) koşullarıyla ticari olmayan amaçlarla ücretsiz kullanılabilir, değiştirilebilir ve paylaşılabilir. Ticari kullanım için Samet Soykan ve Filiz Ersöz tarafından birlikte imzalanan ayrı bir yazılı lisans gerekir. İlave hak sahibi izinleri saklıdır. Bu kod lisansı, CESNET veri seti ile üçüncü taraf materyallerini ve bilimsel yayınları kapsamaz.
