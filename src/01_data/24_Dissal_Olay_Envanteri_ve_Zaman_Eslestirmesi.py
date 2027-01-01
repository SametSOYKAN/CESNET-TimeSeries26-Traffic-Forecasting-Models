# -*- coding: utf-8 -*-
"""24 CESNET-TimeSeries26 - kaynakli dissal olay envanteri ve zaman eslestirmesi.

Salt okunur girdiler: 22_Takvim_Saatlik_Isaretler.tsv ve istege bagli 23. asama.
Ciktilar sadece 01_Veri_Analizi icine yazilir. Indirme, model egitimi,
kuruma olay atamasi, anomali etiketi veya nedensellik iddiasi yapilmaz.

Kapsam: yalnizca tarihleri kamu kurumu kaynaklarindan kontrol edilmis az sayida
ornek olay. Butun afetler, secimler, hava olaylari veya sinavlarin tam listesi DEGIL.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
OUT = ROOT / '01_Veri_Analizi'
CAL = OUT / '22_Takvim_Saatlik_Isaretler.tsv'
if not CAL.is_file():
    raise FileNotFoundError(f'Gerekli 22. asama takvim dosyasi yok: {CAL}')
OUT.mkdir(parents=True, exist_ok=True)

print('='*78)
print('24 - KAYNAKLI DISSAL OLAY ENVANTERI VE ZAMAN EKSENI ESLESTIRMESI')
print('Olaylar ulke/bolge duzeyindedir; anonim kuruma dogrudan atfedilmez.')
print('Meteoroloji sayisal gozlemleri ve idari izin kararlari henuz yuklenmez.')
print('='*78)

# Baslangic ve bitis tarihleri dahil, Europe/Prague yerel takvim gunu.
# Tarihler kaynaklardan alinir. Sel olayi icin secilen 12-16 Eyl araligi,
# resmi raporda belirtilen en yogun yagis gunleri; afetin butun suresi DEGIL.
E = [
    dict(id='CZ_2024_FLOOD_MAIN_RAIN',tur='sel_siddetli_yagis',ad='Eylul 2024 yogun yagis/sel sureci (secili yogun gunler)',
         bas='2024-09-12',bit='2024-09-16',cografi='Cekya; ozellikle Moravya ve Silezya',
         kaynak='https://en.chmi.cz/documents/d/chmi.cz/rocni_shrnuti_en_2024?download=true',
         durum='resmi_raporda_destekli',notlar='Olay penceresi yogun yagis gunleri icin secildi; bolgesel maruziyet bilinmiyor.'),
    dict(id='CZ_2024_EU_ELECTION',tur='secim',ad='Avrupa Parlamentosu secimi',
         bas='2024-06-07',bit='2024-06-08',cografi='Cekya',
         kaynak='https://csu.gov.cz/volby-2024',durum='resmi_tarih',notlar='Secim tarihi; idari tatil/izin kaniti degil.'),
    dict(id='CZ_2024_REGIONAL_ELECTION',tur='secim',ad='Bolgesel meclis secimleri',
         bas='2024-09-20',bit='2024-09-21',cografi='Cekya, Prag disi bolgeler',
         kaynak='https://csu.gov.cz/volby-2024',durum='resmi_tarih',notlar='Secim tarihi; ayni tarihlerde Senato ilk turu de var.'),
    dict(id='CZ_2024_SENATE_ROUND2',tur='secim',ad='Senato ikinci tur secimleri',
         bas='2024-09-27',bit='2024-09-28',cografi='Ilgili secim cevreleri',
         kaynak='https://csu.gov.cz/volby-2024',durum='resmi_tarih',notlar='Tum Cekya kurumlarinin dogrudan etkilenmesi varsayilamaz.'),
    dict(id='CZ_2025_PARLIAMENT_ELECTION',tur='secim',ad='Temsilciler Meclisi secimi',
         bas='2025-10-03',bit='2025-10-04',cografi='Cekya',
         kaynak='https://csu.gov.cz/volby-2025',durum='resmi_tarih',notlar='Secim tarihi; kurum tatili/etki kaniti degil.'),
    dict(id='CZ_2024_SCHOOL_START',tur='egitim_takvimi',ad='2024-2025 temel/ortaogretimde ders baslangici',
         bas='2024-09-02',bit='2024-09-02',cografi='Cekya, ilgili egitim kurumlari',
         kaynak='https://edu.gov.cz/metodicke_materialy/soubor-pedagogicko-organizacnich-informaci-pro-skolni-rok-2024-2025/',
         durum='resmi_tarih',notlar='Universitelerin veya anonim CESNET kurumlarinin takvimi olarak kabul edilmez.'),
    dict(id='CZ_2024_AUTUMN_SCHOOL_BREAK',tur='egitim_takvimi',ad='2024-2025 sonbahar okul tatili',
         bas='2024-10-29',bit='2024-10-30',cografi='Cekya, ilgili egitim kurumlari',
         kaynak='https://edu.gov.cz/metodicke_materialy/soubor-pedagogicko-organizacnich-informaci-pro-skolni-rok-2024-2025/',
         durum='resmi_tarih',notlar='Bu olay kuruma gercek tatil atamasi degildir.'),
    dict(id='CZ_2024_2025_WINTER_SCHOOL_BREAK',tur='egitim_takvimi',ad='2024-2025 Noel/yilbasi okul tatili',
         bas='2024-12-23',bit='2025-01-03',cografi='Cekya, ilgili egitim kurumlari',
         kaynak='https://edu.gov.cz/metodicke_materialy/soubor-pedagogicko-organizacnich-informaci-pro-skolni-rok-2024-2025/',
         durum='resmi_tarih',notlar='Okul tatili resmi tatilden farklidir; universite ve kurum karsiligi bilinmiyor.'),
]
events = pd.DataFrame(E).rename(columns={'bas':'baslangic_yerel_tarih','bit':'bitis_yerel_tarih'})
for c in ['baslangic_yerel_tarih','bitis_yerel_tarih']:
    events[c] = pd.to_datetime(events[c], errors='raise').dt.normalize()
assert events['id'].is_unique
assert (events['bitis_yerel_tarih'] >= events['baslangic_yerel_tarih']).all()

cal = pd.read_csv(CAL, sep='\t', encoding='utf-8-sig')
if not {'id_time','utc','prague'}.issubset(cal.columns):
    raise ValueError('22. asama takvim sutunlari eksik: id_time, utc, prague')
if cal.id_time.duplicated().any():
    raise ValueError('Takvimde id_time yineleniyor.')
cal['utc_ts'] = pd.to_datetime(cal['utc'], utc=True, errors='raise')
cal['prague_ts'] = cal['utc_ts'].dt.tz_convert('Europe/Prague')
cal['yerel_tarih'] = cal['prague_ts'].dt.tz_localize(None).dt.normalize()
cal = cal.sort_values('utc_ts').reset_index(drop=True)
if not cal.utc_ts.is_monotonic_increasing or cal.utc_ts.duplicated().any():
    raise ValueError('Saatlik zaman ekseni sirali ve tekil olmali.')
print('Zaman ekseni:', len(cal), 'saat;', cal.utc_ts.min(), '->', cal.utc_ts.max())

# Belirli tek olay icin olay oncesi / olay / sonrasi siniflandirmasi.
# Olaylar cakistiginda tek etiket zorlanmaz; matris ayridir.
BEFORE_AFTER_DAYS = 7
flags = cal[['id_time','utc_ts','prague_ts','yerel_tarih']].copy()
rows = []
for ev in events.itertuples(index=False):
    st = ev.baslangic_yerel_tarih
    en = ev.bitis_yerel_tarih
    in_event = flags.yerel_tarih.between(st, en, inclusive='both')
    before = flags.yerel_tarih.between(st-pd.Timedelta(days=BEFORE_AFTER_DAYS), st-pd.Timedelta(days=1), inclusive='both')
    after = flags.yerel_tarih.between(en+pd.Timedelta(days=1), en+pd.Timedelta(days=BEFORE_AFTER_DAYS), inclusive='both')
    flags[f'olay_{ev.id}'] = in_event.to_numpy()
    rows.append({'olay_id': ev.id, 'olay_turu': ev.tur, 'olay_adi':ev.ad,
                 'olay_referans_saat':int(in_event.sum()),
                 'oncesi_7gun_referans_saat':int(before.sum()),
                 'sonrasi_7gun_referans_saat':int(after.sum()),
                 'not':'Takvim saatleridir, kurum gozlemi veya olay maruziyeti degildir.'})

flags['herhangi_dogrulanmis_olay'] = flags.filter(regex=r'^olay_CZ_').any(axis=1)
flags['yerel_yil_ay'] = flags['yerel_tarih'].dt.strftime('%Y-%m')
monthly = flags.groupby('yerel_yil_ay',as_index=False).agg(
    referans_saat=('id_time','size'),
    belgelenmis_olay_saat=('herhangi_dogrulanmis_olay','sum'))
monthly['olay_saat_yuzde'] = 100*monthly.belgelenmis_olay_saat/monthly.referans_saat

# Eksik kaynak kategorilerini olay gibi kodlamadan bagimsiz envanter olarak birak.
missing = pd.DataFrame([
    {'kategori':'meteoroloji_olcumleri','durum':'henuz_aktarilmadi','kaynak':'https://opendata.chmi.cz/',
     'gereken':'Saatlik istasyon sicaklik, yagis, kar ve ruzgar; bolge/istasyon kapsami ve kaynak zaman damgasi'},
    {'kategori':'idari_izin_ve_kapanma','durum':'olay_tarihi_dogrulanmadi','kaynak':'https://portal.gov.cz/',
     'gereken':'Belge tarihleri, yetkili makam, cografi kapsam, kararin baslangic/bitis saati'},
    {'kategori':'sinav_donemleri','durum':'kurum_bazli_takvim_bilinmiyor','kaynak':'https://edu.gov.cz/',
     'gereken':'Sinav turu, uygulanma tarihi, kurum turu; universite takvimi ayri'},
    {'kategori':'deprem_diger_afet','durum':'kapsamli_tarih_dogrulamasi_yapilmadi','kaynak':'',
     'gereken':'Resmi olay bulteni, koordinat, siddet, tarih-saat, etki bolgesi'},
    {'kategori':'yol_kapanmasi_ulasim','durum':'olay_tarihi_dogrulanmadi','kaynak':'',
     'gereken':'Yerel karar, baslangic-bitis tarihi ve bolgesi'},
])

# Bayraklar istatistiksel sonuca atif yapmaz; sadece dosya eslestirmesi.
flags_out = flags[['id_time','utc_ts','prague_ts','yerel_tarih','yerel_yil_ay','herhangi_dogrulanmis_olay'] + [c for c in flags.columns if c.startswith('olay_CZ_')]].copy()
for c in ['utc_ts','prague_ts','yerel_tarih']:
    flags_out[c] = flags_out[c].astype(str)
events_out = events.copy()
for c in ['baslangic_yerel_tarih','bitis_yerel_tarih']:
    events_out[c] = events_out[c].dt.strftime('%Y-%m-%d')

outputs = {
 '24_Dogrulanmis_Dissal_Olay_Envanteri.tsv':events_out,
 '24_Olay_Saatlik_Takvim_Eslesmesi.tsv':flags_out,
 '24_Olay_Pencere_Kapsami.tsv':pd.DataFrame(rows),
 '24_Olay_Aylik_Takvim_Kapsami.tsv':monthly,
 '24_Henuz_Dogrulanmamis_Faktorler.tsv':missing,
}
for filename,df in outputs.items():
    path=OUT/filename
    df.to_csv(path,sep='\t',index=False,encoding='utf-8-sig')
    print('Kaydedildi:',path,'| satir:',len(df))

report = {'analiz':'24 kaynakli dissal olay envanteri ve yerel takvim eslestirmesi',
 'olusturma_utc':datetime.now(timezone.utc).isoformat(),
 'saatlik_zaman_sayisi':int(len(cal)), 'dogrulanmis_secili_olay_sayisi':int(len(events)),
 'herhangi_olayla_ortusen_saat':int(flags.herhangi_dogrulanmis_olay.sum()),
 'olay_oncesi_sonrasi_gun':BEFORE_AFTER_DAYS,
 'notlar':['Envanter secilmis olaylardan olusur, tum olaylarin listesi degildir.',
          'Kurum konumu ve kimligi bilinmedigi icin olay maruziyeti kurulmaz.',
          'Hava olcumu, afet hasari, idari izin, secim etkisi ve sinav etkisi uydurulmaz.',
          'Bu asamada kurum trafik verisi okunmadi, istatistiksel nedensellik test edilmedi.',
          'Cakisan olaylar ayri bayraklarla saklanir; gunler ve saatler Europe/Prague ile etiketlenir.']}
(OUT/'24_Dissal_Olay_Envanteri_Raporu.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n=== SECILI DOGRULANMIS OLAYLAR ===')
print(events_out[['id','tur','baslangic_yerel_tarih','bitis_yerel_tarih','cografi']].to_string(index=False))
print('\n=== OLAY TAKVIM PENCERELERI ===')
print(pd.DataFrame(rows)[['olay_id','olay_referans_saat','oncesi_7gun_referans_saat','sonrasi_7gun_referans_saat']].to_string(index=False))
print('\n=== YUKLENMEYEN/DOGRULANMAYAN DIS ETKENLER ===')
print(missing[['kategori','durum']].to_string(index=False))
print('\n24 TAMAMLANDI. Ham arsiv degistirilmedi; model kurulmadı; olay etkisi iddia edilmedi.')
