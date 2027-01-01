# Sürüm seçimi ve çalıştırma notları

[Başlangıç](../README_TR.md) · [Betik listesi](SIRA.md) · [Hücreler](COLAB.md)

## Üç numara nasıl okunur?

Örneğin **054**, deponun inceleme sırasıdır. Özgün deney kodu **47.04A**, Colab hücresi **57**’dir. Sıra numarası dosya adına eklenmedi. Betikler birbirlerini özgün adlarıyla arar ve bazı deneyler kaynak dosya özetlerini denetler.

## Veri ve ortam

- Kayıtlı sonuçları yeniden hesaplamak için `workflow.py replay` yeterlidir. Uyumlu kayıt paketi ayrıca sağlanmalıdır. `replication/SHA256SUMS.txt` içindeki 24 veri girdisi eksiksiz olmalıdır.
- Ham veriden tarihsel maskeyi bağımsız denetlemek için başarılı bir `replay` sonrasında **kopya çalışma dizinindeki** betiği kullanın. Örnek komut `python work/run01/mask.py "/veri/institutions.tar.gz"`. Bu işlem özgün kurum arşivini gerektirir.
- Colab kodları genellikle `/content/drive/MyDrive/Colab Notebooks/` altında `06_Python_Kodları` ve `03_Deneyler` dizinlerine başvurur. Kurum verisinin adı `CESNET-TimeSeries26/institutions.tar.gz` olarak geçer. Betik bazında veri kökünü, önceki çıktı klasörünü, kaynak sürümünü, RAM ve GPU gereksinimini kontrol edin.
- `python workflow.py prepare --out work/colab01`, 106 `src` dosyasını ve üç destek belgesini tek bir `06_Python_Kodları` klasörüne kopyalar. Deneylere özel girdiler ve eski çıktı dizinleri ayrıca gereklidir. Mevcut Drive dizinlerinin üzerine kopyalamayın. Ortam onaylarını, dosya özetlerini ve tek kullanımlık test kilitlerini koruyun.

## Özgün çalışma akışı

| Sıra | Karar ve gerekçesi |
|---|---|
| 001–024 | Veri kalitesi, toplulaştırma ve takvim incelemeleri. Girdi dosyalarının hangi zaman aralıklarını kapsadığını önce kontrol edin. |
| 025–038 | Önceki saatlik tez çalışması. 38 numaralı protokolün JSON ve Markdown belgeleri `support/` altındadır. Özgün 33 ve 44–46 numaraları için bağımsız Python dosyası saptanmadı. |
| 037 | Eski 39. deneyin kilitli özgün kaynağı. Colab’ın **41. hücresinde** `39_Dort_Strateji_Bagimsiz_Kronolojik_Test_DUZELTILMIS.py` bulunamadığından `FileNotFoundError` kayıtlıdır. Düzeltilmiş dosya envanterde yoktur. 41. hücre ile 41 numaralı deney farklıdır. |
| 039–048 | Denetim ve düzeltme dalı. 042–044, 046 numaralı yöneticinin kaynaklarıdır. 045 yalnızca arşiv örneğidir ve eksik 39 sürümü yerine kullanılamaz. 047 ve 048 oluşturulmuş çıktılardır. |
| 049–054 | Makalenin veri bölmesi, kaynak tutarlılığı, takvim ve maske kontrolleri. 050 eski sürümdür. 051 düzeltilmiş kaynaktır. 054, 47.04A ortak maskesini üretir. |
| 055–056 | 47.04B aynı dosyayla 5 kurum × 3 hafta, 5 × 13 ve 270 × 13 kapsamlarında çağrılmıştır. Hücreler 58–60’ta `CESNET47B_N_INST` ve `CESNET47B_N_WEEKS` ayarlarına bakın. 056 kayıtlı sonuçları inceler. |
| 057–065 | 47.03B, 47.04A çıktılarındaki özeti, kohortu ve ortak maskeyi okur. Bu nedenle dosya adı sırasına göre daha erken görünen 057, 054’ten sonra yer alır. Uzantısız 47.03G dosyasına yalnızca `.py` eklendi. |
| 066–076 | HGB ve SARIMA pilotları, tam deneyler ve yakınsama denetimleri. Ardından üç yerel model, belirsizlik ve dengeli panel incelenir. |
| 077–088 | 47.04T için 080 sürümünü izleyin. 084 ve 085 yardımcılarını 086 yöneticisi kullanır. 04X öncesinde `support/47_04X_KULLANIM_NOTU.txt` dosyasını okuyun. 04Y ve 04Z ortak eğitim penceresine ve örnekleme sırasına geçer. |
| 089–094 | Doğrudan ve özyinelemeli stratejiler, çoklu tohum eğitimi ve doğrulama analizi. |
| 095–104 | 05I sürümleri aynı görevin tanı, yakınsama ve ortam geçişi kayıtlarını içerir. İlk kaynak dosyalar sonraki kontrollerde kullanılabilir. 05J doğrulama amaçlıdır. 05K tarihsel testin girdilerini sabitler. |
| 106 → 108 → 109 → 110 → 111 | 06A v1.1 ile maskeyi, 06B v1.1 ile yerel tahminleri, 06C ile global çıkarımı, 06D ile ölçüt ve testleri, 06E ile dönem karşılaştırmasını izleyin. 105 ve 107 eski sürümlerdir. 06D’nin 133. hücredeki tekrarı yeni bir test dönemi oluşturmaz. |
| 112–114 | 07A ek modelleri ve maliyeti kapsar. 07B’nin 113 numaralı sürümü R1 kaynak kaydıyla eşleşir. 114 devam destekli alternatiftir. Aynı çıktı konumunda iki sürümü peş peşe çalıştırmayın. |
| 115–116 | Yeniden puanlama ayrı bir giriş noktasıdır. Önceki eğitimleri çalıştırmak gerekmez. 115 maske araçlarını sağlar. 116 kayıtlı tahminlerden tabloları yeniden hesaplar. |

## Tekrar üretimin sınırı

Tarihsel dönem daha önce incelenmiştir. Aynı tahminleri yeniden puanlamak, yeni bir kör test veya yeni bir hiperparametre araması oluşturmaz. Eski saatlik deneydeki eksik dosya 47. aşamanın kayıtlı tahminlerini puanlamak için gerekli değildir. Daha sonraki makale eklerinin tamamı bu 24 tablonun kapsamında olmayabilir.
