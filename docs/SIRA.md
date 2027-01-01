# 116 Python betiğinin inceleme sırası

[Başlangıç](../README_TR.md) · [CSV listesi](SIRA.csv) · [Colab hücreleri](COLAB.md) · [Sürüm kararları](KILAVUZ.md)

**Sıra** bu depodaki konumu, **aşama** özgün deney numarasını gösterir. İşlev bağlantısı doğrudan ilgili dosyayı açar. Önce incele sütunu, girdi ilişkilerini ve çalışma bağlamını gösteren okuma önerisidir. Bir satırın önündeki tüm betiklerin çalıştırılması gerekmez. Hücreler 1’den başlar ve dolaylı çağrıları da kapsar. Kayıtlı hatalar hücre çizelgesindedir.

Özgün arşiv kayıtlarını ve eski sürümleri de saydık. Güncel çalışma dosyaları `src/`, saklanan kopyalar `archive/`, kayıtlı tahminleri yeniden değerlendiren iki araç `replication/` altındadır.

## 01 · Veri kalitesi ve takvim

| Sıra | Aşama | İşlev ve dosya bağlantısı | Rol | Önce incele | Hücre |
|---:|---|---|---|---|---|
| 001 | 01 | [Ham veri arşivini listele](../src/01_data/01_Ham_Veri_Envanteri.py) | envanter | — | 1 |
| 002 | 02 | [Zaman dizinlerini ve örnek veriyi doğrula](../src/01_data/02_Zaman_Indeksleri_ve_Ornek_Veri_Dogrulama.py) | inceleme | 001 | 2, 4 |
| 003 | 03 | [Kurumların saatlik veri kalitesini incele](../src/01_data/03_Kurum_Saatlik_Veri_Kalitesi.py) | inceleme | 001, 002 | 3 |
| 004 | 04 | [Ortak ve kuruma özgü boşlukları ayır](../src/01_data/04_Ortak_Kesintiler_ve_Kuruma_Ozgu_Bosluklar.py) | inceleme | 003 | 5 |
| 005 | 05 | [Bildirilen kesintileri boşluklarla eşleştir](../src/01_data/05_Resmi_Kesintiler_ve_Ortak_Bosluk_Dogrulamasi.py) | inceleme | 004 | 6 |
| 006 | 06 | [Kesintilerin sınır saatlerini kontrol et](../src/01_data/06_Kesinti_Sinir_Saatleri_Dogrulama.py) | inceleme | 005 | 7 |
| 007 | 07 | [Saat değişimlerini ve kalan boşlukları incele](../src/01_data/07_Saat_Degisimi_ve_Kalan_Bosluklar.py) | inceleme | 006 | 8 |
| 008 | 08 | [Kurum bazında eksiklik desenlerini çıkar](../src/01_data/08_Kuruma_Ozgu_Bosluk_Desenleri.py) | inceleme | 007 | 9 |
| 009 | 09 | [Kapsamı ve deney adaylarını belirle](../src/01_data/09_Kurum_Kapsami_ve_Deney_Adaylari.py) | inceleme | 008 | 10 |
| 010 | 10 | [Trafik değişkenlerinin değerlerini kontrol et](../src/01_data/10_Trafik_Degiskenleri_ve_Deger_Kalitesi.py) | inceleme | 009 | 11 |
| 011 | 11 | [Değişken anlamlarını ve uç değerleri incele](../src/01_data/11_Degisken_Semantigi_ve_Uc_Deger_Denetimi.py) | inceleme | 010 | 12 |
| 012 | 12 | [Toplam ve ortalama paydalarını doğrula](../src/01_data/12_Toplam_Ortalama_Payda_Dogrulamasi.py) | inceleme | 011 | 13 |
| 013 | 13 | [10 dakikadan saatliğe toplulaştırmayı denetle](../src/01_data/13_On_Dakika_Saatlik_Toplulastirma_Dogrulamasi.py) | inceleme | 012 | 14 |
| 014 | 14 | [Eksik alt pencerelerde ortalamaları incele](../src/01_data/14_Eksik_Alt_Pencereler_ve_Ortalama_Formulleri.py) | inceleme | 013 | 15 |
| 015 | 15 | [Ortalama değişkenlerinin örtük paydasını denetle](../src/01_data/15_Ortalama_Ortuk_Payda_Dogrulamasi.py) | inceleme | 014 | 16 |
| 016 | 16 | [Paydaları değişkenler arasında karşılaştır](../src/01_data/16_Capraz_Degisken_Payda_Dogrulamasi.py) | inceleme | 015 | 17 |
| 017 | 17 | [Tam sayı paydaları ve istisnaları incele](../src/01_data/17_Payda_Tam_Sayi_ve_Istisna_Analizi.py) | inceleme | 016 | 18 |
| 018 | 18 | [Yuvarlama aralıklarını ve payda toplamlarını kontrol et](../src/01_data/18_Yuvarlama_Araliklari_ve_Payda_Toplamsalligi.py) | inceleme | 017 | 19 |
| 019 | 19 | [Saatlik ve haftalık trafik örüntülerini çıkar](../src/01_data/19_Saatlik_Haftalik_Trafik_Oruntuleri.py) | inceleme | 018 | 20 |
| 020 | 20 | [Aylık trafik profillerini karşılaştır](../src/01_data/20_Aylik_Trafik_Profili_ve_Donemsel_Degisim.py) | inceleme | 019 | 21 |
| 021 | 21 | [Ardışık aylarda takvim etkisini kontrol et](../src/01_data/21_Ardisik_Aylarda_Takvim_Dengeli_Degisim_Denetimi.py) | inceleme | 020 | 22 |
| 022 | 22 | [Çekya tatil takvimine duyarlılığı incele](../src/01_data/22_Cekya_Tatil_Takvimi_ve_Trafik_Duyarlilik_Analizi.py) | inceleme | 020, 021 | 23 |
| 023 | 23 | [Tatil ve haftanın günü etkilerini eşleştir](../src/01_data/23_Tatil_Kosullu_Eslesik_Takvim_ve_Haftalik_Sureklilik.py) | inceleme | 021, 022 | 24 |
| 024 | 24 | [Dış olayları zaman çizelgesine yerleştir](../src/01_data/24_Dissal_Olay_Envanteri_ve_Zaman_Eslestirmesi.py) | inceleme | 022, 023 | 25 |

## 02 · Saatlik tez deneyleri

| Sıra | Aşama | İşlev ve dosya bağlantısı | Rol | Önce incele | Hücre |
|---:|---|---|---|---|---|
| 025 | 25 | [Saatlik deneyin kronolojik bölmesini tanımla](../src/02_hourly/25_Deney_Protokolu_ve_Kronolojik_Bolunme.py) | analiz | 024 | 26 |
| 026 | 26 | [İlk temel modelleri eğitim ve doğrulamada incele](../src/02_hourly/26_Ilk_Tahmin_Baseline_Egitim_Dogrulama.py) | deney | 025 | 28 |
| 027 | 27 | [Ridge ve son saat tahminlerini eşleştir](../src/02_hourly/27_Ridge_Son_Saat_Naive_Eslesik_Tutarlilik.py) | analiz | 026 | 29 |
| 028 | 28 | [Ridge ile son saatin haftalık kararlılığını karşılaştır](../src/02_hourly/28_Ridge_Son_Saat_Haftalik_Kararlilik.py) | analiz | 026, 027 | 30 |
| 029 | 29 | [Geçmiş hataya göre yeniden eğitimi dene](../src/02_hourly/29_Gecmis_Hata_Tetiklemeli_Yeniden_Egitim_Pilotu.py) | pilot | 026, 028 | 31 |
| 030 | 30 | [Model yaşını ve aylık yeniden eğitimi incele](../src/02_hourly/30_Model_Yasi_Performans_Kaybi_ve_Aylik_Yeniden_Egitim.py) | deney | 025, 029 | 32 |
| 031 | 31 | [Trafik dağılımı ile tahmin hatasını karşılaştır](../src/02_hourly/31_Trafik_Dagilimi_Degisimi_ve_Tahmin_Hatasi_Iliskisi.py) | analiz | 030 | 33 |
| 032 | 32 | [Koşullu trafik ilişkisi ve hata değişimini incele](../src/02_hourly/32_Kosullu_Trafik_Iliskisi_Degisimi_ve_Model_Hatasi.py) | analiz | 031 | 34 |
| 033 | 34 | [Ridge ve ağaç modelleriyle zaman pilotunu incele](../src/02_hourly/34_Ridge_ve_Gradient_Boosting_Zamansal_Genelleme_Pilotu.py) | pilot | 030 | 35 |
| 034 | 35 | [276 kurumda iki yaklaşımı karşılaştır](../src/02_hourly/35_Ridge_ve_Gradient_Boosting_276_Kurum_Karsilastirmasi.py) | analiz | 033 | 36 |
| 035 | 36 | [HGB için sabit ve aylık eğitimi karşılaştır](../src/02_hourly/36_HGB_Sabit_ve_Aylik_Yeniden_Egitim_276_Kurum.py) | deney | 034 | 37 |
| 036 | 37 | [Dört stratejinin sonuçlarını birleştir](../src/02_hourly/37_AS1_AS2_AS3_Butunlesik_Dort_Strateji_Degerlendirmesi.py) | analiz | 030, 035 | 38 |
| 037 | 39 | [Kilitli saatlik testin ilk kaynak dosyası](../src/02_hourly/39_Dort_Strateji_Bagimsiz_Kronolojik_Test.py) | kilitli | 036 | — |
| 038 | 40 | [31 ve 32 için ortak hata değişkenlerini incele](../src/02_hourly/40_31_32_Ortak_Hata_Degiskenleri_Korelasyon_Denetimi.py) | analiz | 031, 032 | 43 |

## 03 · Kaynak ve düzeltme denetimleri

| Sıra | Aşama | İşlev ve dosya bağlantısı | Rol | Önce incele | Hücre |
|---:|---|---|---|---|---|
| 039 | 41 | [Model ve deney kayıtlarının tekrarlanabilirliğini denetle](../src/03_audits/41_Model_ve_Deney_Tekrarlanabilirlik_Denetimi.py) | denetim | 037, 038 | 44 |
| 040 | 42 | [Kayıtlı raporları envantere al](../src/03_audits/42_Rapor_Envanteri_Salt_Okunur.py) | denetim | 039 | 45 |
| 041 | 42 | [Rapor kanıt paketini oluştur](../src/03_audits/42_Gercek_Rapor_Kanit_Paketi_Hazirla.py) | denetim | 040 | 46 |
| 042 | 43-hash | [Kaydedilen eğitim ve dosya özetlerini karşılaştır](../src/03_audits/43_Kayitli_Fit_ve_Hash_Sapma_Denetimi.py) | denetim | 039, 041 | 47 |
| 043 | 43-T30 | [30. adımın düzeltme şablonu](../src/03_audits/43_D30_DUZELTME_ORNEGI.py) | şablon | 030 | 49 |
| 044 | 43-T36 | [36. adımın düzeltme şablonu](../src/03_audits/43_D36_DUZELTME_ORNEGI.py) | şablon | 035 | 49 |
| 045 | 43-D39 | [39 için arşiv örneği, çalıştırma](../archive/43_reference_only/43_D39_SADECE_ARSIVLIK_DUZELTME_ORNEGI_CALISTIRILMAZ.py) | arşiv | 037 | — |
| 046 | 43 | [Düzeltme dosyalarını birlikte yöneten betik](../src/03_audits/43_Tek_Komut_Sirali_Duzeltme_Calistiricisi.py) | yönetici | 042, 043, 044 | 49 |
| 047 | 43-D30 | [30 için oluşturulmuş birleşik çıktı](../archive/43_generated/43_Birlesik_D30.py) | çıktı | 046 | 49 |
| 048 | 43-D36 | [36 için oluşturulmuş birleşik çıktı](../archive/43_generated/43_Birlesik_D36.py) | çıktı | 046 | 49 |

## 04 · Üç çözünürlük, ortak maske ve Ridge

| Sıra | Aşama | İşlev ve dosya bağlantısı | Rol | Önce incele | Hücre |
|---:|---|---|---|---|---|
| 049 | 47.01 | [Saat, hafta ve ay hedeflerinin bölmesini incele](../src/04_panel/47_01_Saat_Hafta_Ay_Veri_ve_Bolunme_Denetimi.py) | denetim | — | 51 |
| 050 | 47.02 | [Üç çözünürlüğün ilk denetim sürümü](../archive/versions/47_02_10dk_1saat_1gun_Kaynak_ve_Tutarlilik_Denetimi.py) | eski | 049 | 52 |
| 051 | 47.02 | [Düzeltilmiş kaynak tutarlılığı denetimi](../src/04_panel/47_02_10dk_1saat_1gun_Kaynak_ve_Tutarlilik_Denetimi_DUZELTILMIS.py) | denetim | 049 | 53 |
| 052 | 47.02 EK | [Saat geçişleri ve toplulaştırma kontrolü](../src/04_panel/47_02_EK_Zaman_Gecisleri_ve_Toplulastirma_Denetimi.py) | denetim | 051 | 54 |
| 053 | 47.03 | [Kurum, gün, hafta ve ölçüt uygunluğunu denetle](../src/04_panel/47_03_YENI_Kurum_Gun_Hafta_Metrik_Uygunluk_Denetimi.py) | denetim | 052 | 56 |
| 054 | 47.04A | [Ortak kurum ve hafta maskesini oluştur](../src/04_panel/47_04_Tek_Tahmin_Baslangici_Ortak_Maske_Denetimi.py) | denetim | 053 | 57 |
| 055 | 47.04B | [Ridge pilotlarını ve tam doğrulamayı yürüt](../src/04_panel/47_04B_Ridge_Tek_Tau_Pilot.py) | pilot + tam | 054 | 58, 59, 60 |
| 056 | 47.04C | [Ridge sonuçlarını kurum bazında denetle](../src/04_panel/47_04C_Ridge_270_Kurum_Detayli_Sonuc_Denetimi.py) | denetim | 055 | 61 |

## 05 · Global eğitim tasarımı ve ilk deneyler

| Sıra | Aşama | İşlev ve dosya bağlantısı | Rol | Önce incele | Hücre |
|---:|---|---|---|---|---|
| 057 | 47.03B | [Ortak maskeyle yerel ve global tasarımı denetle](../src/05_design/47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py) | deney | 054 | 62, 97 |
| 058 | 47.03C | [Global eğitim pencerelerini ve örneklemeyi incele](../src/05_design/47_03C_Global_Train_Window_ve_Dengeli_Ornekleme_Denetimi.py) | deney | 057 | 63 |
| 059 | 47.03D | [PyTorch veri yükleyicisini denetle](../src/05_design/47_03D_Global_PyTorch_Lazy_Loader_ve_Dengeli_Batch_Denetimi.py) | denetim | 057, 058 | 64 |
| 060 | 47.03E | [LSTM ve GRU için kısa GPU eğitimi](../src/05_design/47_03E_Global_LSTM_GRU_GPU_Smoke_Egitimi.py) | ön deney | 057, 058 | 65 |
| 061 | 47.03F | [Birden fazla pencerede GPU eğitimi](../src/05_design/47_03F_Global_LSTM_GRU_Coklu_Pencere_GPU_Egitim_On_Deneyi.py) | ön deney | 060 | 66 |
| 062 | 47.03G | [Genişletilmiş eğitim sırasında iç denetim](../src/05_design/47_03G_Global_LSTM_GRU_Genisletilmis_GPU_Egitim_Ic_Denetimi.py) | ön deney | 061 | 67 |
| 063 | 47.04D | [Günlük global yedi çıkışlı pilot](../src/05_design/47_04D_Global_LSTM_GRU_Gunluk_Direkt_7Gun_Pilot.py) | pilot | 057, 055 | 68, 97 |
| 064 | 47.04E | [Eşleştirilmiş profil ve ufuk karşılaştırması](../src/05_design/47_04E_Global_Yerel_Eslesik_Profil_ve_Ufuk_Denetimi.py) | deney | 063, 055 | 69 |
| 065 | 47.04F | [Profilleri hacim, ufuk ve hafta bazında incele](../src/05_design/47_04F_Profil_Hacim_Ufuk_Hafta_Ayrintili_Sonuc_Incelemesi.py) | deney | 064 | 71 |

## 06 · Yerel modeller ve hata analizi

| Sıra | Aşama | İşlev ve dosya bağlantısı | Rol | Önce incele | Hücre |
|---:|---|---|---|---|---|
| 066 | 47.04G | [HGB için teknik pilot](../src/06_local/47_04G_HGB_Yerel_Tek_Tau_Teknik_Pilot.py) | pilot | 055 | 72, 73 |
| 067 | 47.04H | [HGB için kesinti sonrası devam edebilen eğitim](../src/06_local/47_04H_HGB_270_Kurum_Kesinti_Dayanikli_Tam_Deney.py) | deney | 066 | 74, 75 |
| 068 | 47.04I | [SARIMA için teknik fizibilite](../src/06_local/47_04I_SARIMA_Yerel_Teknik_Fizibilite_Pilotu.py) | pilot | 055 | 76 |
| 069 | 47.04J | [10 dakikalık SARIMA mevsimselliği](../src/06_local/47_04J_SARIMA_10dk_Hafif_Mevsimsellik_Fizibilite.py) | pilot | 068 | 77 |
| 070 | 47.04K | [SARIMA için üç çözünürlükte pilot](../src/06_local/47_04K_SARIMA_5_Kurum_3_Olcek_Ortak_Maske_Pilotu.py) | pilot | 055, 069 | 78 |
| 071 | 47.04L | [SARIMA için kurum bazında tam deney](../src/06_local/47_04L_SARIMA_270_Kurum_Kesinti_Dayanikli_Tam_Deney.py) | deney | 070 | 79, 80 |
| 072 | 47.04M | [SARIMA hata kayıtlarını ve maskeyi incele](../src/06_local/47_04M_SARIMA_5_Hata_Kok_Neden_ve_Maske_Denetimi.py) | denetim | 071 | 81 |
| 073 | 47.04N | [Yakınsama sorunlarını ve eşleşmeyi denetle](../src/06_local/47_04N_SARIMA_5_Yakinsama_Kurtarma_ve_Eslesik_Kapsam.py) | denetim | 071, 072 | 82 |
| 074 | 47.04O | [Üç yerel modeli aynı ufuklarda karşılaştır](../src/06_local/47_04O_Yerel_Uc_Model_Eslesik_Metrik_ve_Ufuk_Denetimi.py) | analiz | 055, 067, 073 | 83 |
| 075 | 47.04P | [Eşleştirilmiş farkları ve belirsizliği incele](../src/06_local/47_04P_Yerel_Model_Eslesik_Fark_Belirsizlik_ve_Ufuk_Analizi.py) | analiz | 074 | 84 |
| 076 | 47.04Q | [Kurum etkisini ve dengeli paneli incele](../src/06_local/47_04Q_Kurum_Etki_ve_Dengeli_Hafta_Duyarlilik_Analizi.py) | analiz | 074, 075 | 85 |

## 07 · Global modeller ve ortak eğitim sırası

| Sıra | Aşama | İşlev ve dosya bağlantısı | Rol | Önce incele | Hücre |
|---:|---|---|---|---|---|
| 077 | 47.04R | [Saatlik LSTM ve GRU için teknik pilot](../src/07_global/47_04R_Global_1Saat_LSTM_GRU_Direkt7_GPU_Teknik_Pilot.py) | pilot | 063 | 86 |
| 078 | 47.04S | [Saatlik modeller için eşit bütçeli eğitim](../src/07_global/47_04S_Global_1Saat_LSTM_GRU_Esit_Butce_GPU.py) | eğitim | 077, 063 | 87 |
| 079 | 47.04T | [10 dakikalık pilotun ilk sürümü](../archive/versions/47_04T_Global_10Dakika_LSTM_GRU_Direkt7_GPU_Teknik_Pilot.py) | eski | 063 | 88 |
| 080 | 47.04T | [10 dakikalık pilotun v1.2 sürümü](../src/07_global/47_04T_v1_2_Global_10Dakika_LSTM_GRU_Direkt7_GPU_Teknik_Pilot.py) | pilot | 063 | 89 |
| 081 | 47.04U | [10 dakikalık modelleri sabit K ile eğit](../src/07_global/47_04U_Global_10Dakika_LSTM_GRU_Sabit_K_GPU.py) | eğitim | 080, 063 | 90 |
| 082 | 47.04V | [Altı modeli üç çözünürlükte eşleştir](../src/07_global/47_04V_Alti_Model_Uc_Olcek_Eslesik_Karsilastirma.py) | analiz | 074, 063, 078, 081 | 91 |
| 083 | 47.04W | [Eşleştirilmiş sonuçların belirsizliğini incele](../src/07_global/47_04W_Alti_Model_Eslesik_Istatistiksel_Belirsizlik.py) | analiz | 082 | 92 |
| 084 | 47.04X | [Günlük yardımcı betik, 086 üzerinden çağrılır](../src/07_global/47_04X_D_Ortak269_Worker.py) | yardımcı | 063 | 93, 94 |
| 085 | 47.04X | [Saatlik yardımcı betik, 086 üzerinden çağrılır](../src/07_global/47_04X_S_Ortak269_Worker.py) | yardımcı | 078, 063 | 93, 94 |
| 086 | 47.04X | [Ortak 269 kurum kontrolünü yönet](../src/07_global/47_04X_Global_Ortak_269_Kurum_Kontrolu.py) | yönetici | 082, 081, 084, 085 | 94 |
| 087 | 47.04Y | [Ortak eğitim pencerelerini belirle](../src/07_global/47_04Y_Ortak_269_Kurum_Ortak_Egitim_Penceresi_Denetimi.py) | deney | 057, 086 | 96 |
| 088 | 47.04Z | [Sabit sırayla ortak pencere eğitimi](../src/07_global/47_04Z_Global_Ortak_Pencere_Sabit_Sira_GPU.py) | eğitim | 087, 063 | 97 |

## 08 · Strateji, tohum ve doğrulama

| Sıra | Aşama | İşlev ve dosya bağlantısı | Rol | Önce incele | Hücre |
|---:|---|---|---|---|---|
| 089 | 47.05A | [Yerel modellerde doğrudan ve özyinelemeli tahmin](../src/08_strategy/47_05A_Yerel_Direct7_Recursive_Gunluk_Kontrolu.py) | analiz | 088 | 98 |
| 090 | 47.05B | [Strateji hatalarını incele](../src/08_strategy/47_05B_Strateji_Hata_Kok_Neden_Denetimi.py) | analiz | 089 | 99 |
| 091 | 47.05C | [Global özyinelemeli ve MIMO tahminler](../src/08_strategy/47_05C_Global_Gunluk_Recursive_MIMO_Kontrolu.py) | analiz | 088 | 100 |
| 092 | 47.05D | [Birden çok tohumla global eğitim](../src/08_strategy/47_05D_Global_Coklu_Seed_Kararlilik_GPU.py) | eğitim | 087, 088, 091 | 101 |
| 093 | 47.05E | [Tohum sonuçlarını eşleştir ve karşılaştır](../src/08_strategy/47_05E_Guncel_Coklu_Seed_Eslesik_Istatistik.py) | analiz | 082, 089, 092 | 102 |
| 094 | 47.05F | [Eğitim profilleriyle başarı ilişkisini incele](../src/08_strategy/47_05F_Train_Kurum_Profili_Model_Basarisi.py) | analiz | 087, 093 | 103 |

## 09 · Test öncesi denetim ve sabit protokol

| Sıra | Aşama | İşlev ve dosya bağlantısı | Rol | Önce incele | Hücre |
|---:|---|---|---|---|---|
| 095 | 47.05G | [Tarihsel test öncesi envanteri kontrol et](../src/09_protocol/47_05G_Tarihsel_Test_Oncesi_Protokol_Denetimi.py) | denetim | 094, 093 | 104 |
| 096 | 47.05H | [Ridge ve HGB doğrulamasını yeniden üret](../src/09_protocol/47_05H_Ridge_HGB_Dogrulama_Tekrar_Uretimi.py) | denetim | 095, 055, 067 | 105 |
| 097 | 47.05I | [SARIMA doğrulamasının kaynak sürümü](../src/09_protocol/47_05I_SARIMA_Dogrulama_Tekrar_Uretimi.py) | kaynak | 096, 073 | 106 |
| 098 | 47.05I | [Tek bir görevdeki farkı denetle](../src/09_protocol/47_05I_v1_1_SARIMA_Tek_Gorev_Fark_Denetimi.py) | tanı | 097 | 107 |
| 099 | 47.05I | [Sapma kayıtlarını ve tekrar üretimi incele](../src/09_protocol/47_05I_v1_2_SARIMA_Tekrar_Uretimi_Inceleme.py) | tanı | 097, 098 | 108 |
| 100 | 47.05I | [Yakınsama sorunlarından sonra devam et](../src/09_protocol/47_05I_v1_3_SARIMA_Yakinsama_Kurtarma_Devam.py) | devam | 099 | 110 |
| 101 | 47.05I | [Ortam ve dosya listesini denetle](../src/09_protocol/47_05I_v1_3_Manifest_Ortam_Denetimi.py) | denetim | 100 | 111 |
| 102 | 47.05I | [Python geçişi sonrası kayıtları koruyarak devam et](../src/09_protocol/47_05I_v1_4_SARIMA_Python_Ortam_Gecisi_Devam.py) | denetim | 100, 101 | 112 |
| 103 | 47.05J | [Yerel stratejileri ve global kayıtları doğrula](../src/09_protocol/47_05J_Yerel_Strateji_Global_Checkpoint_Denetimi.py) | denetim | 095, 089, 092, 102 | 113, 132 |
| 104 | 47.05K | [Tarihsel test protokolünü ve girdi listesini sabitle](../src/09_protocol/47_05K_Nihai_Tarihsel_Test_Protokolu.py) | protokol | 096, 102, 103 | 114 |

## 10 · Tarihsel test ve dönemler arası karşılaştırma

| Sıra | Aşama | İşlev ve dosya bağlantısı | Rol | Önce incele | Hücre |
|---:|---|---|---|---|---|
| 105 | 47.06A | [Tarihsel maskenin ilk sürümü](../archive/versions/47_06A_Tarihsel_Test_Ortak_Maske_Denetimi.py) | eski | 104 | 115 |
| 106 | 47.06A | [Tarihsel ortak maskeyi doğrula](../src/10_historical/47_06A_v1_1_Tarihsel_Test_Ortak_Maske_Denetimi.py) | tarihsel | 104 | 116 |
| 107 | 47.06B | [Yerel tahminlerin ilk sürümü](../archive/versions/47_06B_Yerel_Tarihsel_Test_Tahminleri.py) | eski | 106 | 117, 131 |
| 108 | 47.06B | [Yerel tahminler için ortam geçişini denetle](../src/10_historical/47_06B_v1_1_Yerel_Tarihsel_Test_Ortam_Gecisi.py) | tarihsel | 106 | 118 |
| 109 | 47.06C | [Global modellerin kayıtlı ağırlıklarıyla tahmin üret](../src/10_historical/47_06C_Global_Tarihsel_Test_Tahminleri.py) | çıkarım | 106, 108, 092, 103 | 119, 123 |
| 110 | 47.06D | [Kayıtlı tahminleri puanla ve testleri hesapla](../src/10_historical/47_06D_Tarihsel_Test_Metrik_ve_Istatistik.py) | analiz | 106, 108, 109 | 125, 133 |
| 111 | 47.06E | [Doğrulama ve tarihsel testi karşılaştır](../src/10_historical/47_06E_Dogrulama_Test_Genelleme_Analizi.py) | analiz | 093, 110 | 126 |

## 11 · Keşifsel modeller ve maliyet

| Sıra | Aşama | İşlev ve dosya bağlantısı | Rol | Önce incele | Hücre |
|---:|---|---|---|---|---|
| 112 | 47.07A | [Ek modelleri ve hesaplama maliyetini incele](../src/11_extensions/47_07A_TNSM_Ek_Modeller_ve_Maliyet_Deneyi.py) | keşifsel | 087, 106, 108, 109 | 128 |
| 113 | 47.07B | [Yerel ve global modellerin simetrik karşılaştırması](../src/11_extensions/47_07B_Simetrik_Yerel_Global_Kontrol.py) | keşifsel | 112, 092 | 129 |
| 114 | 47.07B | [Aynı karşılaştırmanın devam destekli v2 sürümü](../archive/versions/47_07B_v2_Simetrik_Yerel_Global_Kontrol.py) | alternatif | 112, 092 | — |

## 12 · Kayıtlı tahminleri yeniden puanlama

| Sıra | Aşama | İşlev ve dosya bağlantısı | Rol | Önce incele | Hücre |
|---:|---|---|---|---|---|
| 115 | mask | [Ham veriden maske denetimi ve sentetik test](../replication/mask.py) | maske | — | — |
| 116 | reproduce | [Kayıtlı tahminlerden 24 tabloyu yeniden üret](../replication/reproduce.py) | puanlama | 115 | — |
