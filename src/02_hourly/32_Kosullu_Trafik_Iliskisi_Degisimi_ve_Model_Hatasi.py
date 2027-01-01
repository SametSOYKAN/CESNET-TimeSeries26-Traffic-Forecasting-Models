# -*- coding: utf-8 -*-
"""32 - CESNET-TimeSeries26 / kosullu iliski degisimi PILOTU.

Sorular: P(log1p(n_flows_t) | log1p(n_flows_t-1) dilimi, UTC gun parcasi)
  2023-10-09--2024-10-08 ilk egitim yili ile gelistirme-ici sonraki aylarda
  ne kadar farkli? Fark model hatasi ve aylik yeniden egitim kazanciyla iliskili mi?

Yalniz ilk yil ile tanimlanan 6 log-lag1 dilimi x 4 UTC saat araligi
(24 kosul hucresi). Her hucrede log-hedef ortalama farki hesaplanir.
Ay-agirlikli mutlak kosullu fark + eslesen aylik ornek kapsami raporlanir.
Ayni ilk-yil bolumlerinin profiliyle karsilastirildigindan sonucu
'kesin P(Y|X) drift' diye yorumlamak YANLISTIR. Orneklem hata payi,
mevsimsellik, gozlenmeyen lag24/168 ve olcum degisimi karisabilir.

30 asamasinin EXACT cohort/lag maskesini kullanir; test n_flows RAM'e alinmaz.
Onceden raporlanan 30/31 kurum-ay degerleriyle birebir eslestirir.
Yeni model egitilmez, p-degeri/alarm yok, esik optimize edilmez.
"""
from __future__ import annotations
import io
import json
import tarfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz'
OUT = ROOT/'03_Deneyler'
FIRST = pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END = pd.Timestamp('2024-10-09T00:00:00Z')
TEST_START = pd.Timestamp('2025-10-09T00:00:00Z')
N, EXPECTED_INST = 23902, 285
LAGS = (1,24,168)
MIN_MONTH = 100
N_BINS, N_DAYPARTS = 6,4
MIN_TRAIN_CELL, MIN_MONTH_CELL = 30,8
MIN_MONTH_MATCH = 0.70
SCALE_FLOOR = 0.1
files = {
  'proto':OUT/'30_Model_Yasi_ve_Yeniden_Egitim_Protokolu.json',
  'cohort':OUT/'30_Ilk_Yil_Egitim_Kapsami_ve_Adaylar.tsv',
  'month30':OUT/'30_Kurum_Ay_Model_Yasi_Metrikleri.tsv',
  'month31':OUT/'31_Kurum_Ay_Dagilim_Ve_Tahmin_Hatasi.tsv',
}
for p in [ARCHIVE, *files.values()]:
    if not p.is_file(): raise FileNotFoundError(f'Gerekli veri/rapor eksik: {p}')
proto = json.loads(files['proto'].read_text(encoding='utf-8'))
if (proto.get('ana_test_kullanildi') is not False or
    proto.get('ilk_egitim_kesimi_haric_utc') != str(TRAIN_END) or
    proto.get('degerlendirme_bitis_haric_utc') != str(TEST_START) or
    int(proto.get('min_aylik_karsilastirma_ornegi',-1)) != MIN_MONTH):
    raise RuntimeError('30. asama deney protokolu degisti; kod durduruldu')
cohort = pd.read_csv(files['cohort'],sep='\t',encoding='utf-8-sig')
cohort_ids = set(cohort.loc[cohort['ilk_egitim_bilgisiyle_aday'].astype(str).str.lower().isin(['true','1']),'kurum_id'].astype(int))
if len(cohort_ids)!=int(proto['ilk_yil_egitimle_aday_kurum']):
    raise RuntimeError('30. asama kurum secimiyle uyusmazlik')
metrics30 = pd.read_csv(files['month30'],sep='\t',encoding='utf-8-sig')
prior31 = pd.read_csv(files['month31'],sep='\t',encoding='utf-8-sig')
need30={'kurum_id','ay_sira','strateji','ortak_ornek','smape_yuzde'}
if not need30.issubset(metrics30.columns):
    raise RuntimeError(f'30 raporunda sutun eksik: {need30-set(metrics30.columns)}')
fixed = metrics30.loc[metrics30.strateji.eq('ridge_sabit_eski'),['kurum_id','ay_sira','ortak_ornek','smape_yuzde']].rename(columns={'smape_yuzde':'sabit_smape'})
updated = metrics30.loc[metrics30.strateji.eq('ridge_aylik_expanding'),['kurum_id','ay_sira','ortak_ornek','smape_yuzde']].rename(columns={'smape_yuzde':'aylik_smape'})
paired = fixed.merge(updated,on=['kurum_id','ay_sira','ortak_ornek'],validate='one_to_one')
paired['guncel_eksi_sabit_smape'] = paired['aylik_smape']-paired['sabit_smape']
prior31 = prior31[['kurum_id','ay_sira','ortak_ornek','w1_ilk_yil_haftalik_duzeltilmis_normalize']].copy()
paired = paired.merge(prior31,on=['kurum_id','ay_sira','ortak_ornek'],validate='one_to_one')
keys=set(map(tuple,paired[['kurum_id','ay_sira']].to_numpy(dtype=int)))
if len(keys)!=len(paired): raise RuntimeError('Yinelenen kurum-ay kaydi')

# Resmi UTC eksenini kaynaktan dogrula.
with tarfile.open(ARCHIVE,'r|gz') as arc:
    axis=None
    for m in arc:
        if m.name.replace('\\','/')=='institutions/times/times_1_hour.csv':
            with arc.extractfile(m) as fp: axis=pd.read_csv(io.BytesIO(fp.read()))
            break
if axis is None or len(axis)!=N or not np.array_equal(axis['id_time'],np.arange(N)):
    raise RuntimeError('Saatlik referans eksen yok veya uyumsuz')
when=pd.DatetimeIndex(pd.to_datetime(axis['time'],utc=True))
if not when.equals(pd.date_range(FIRST,periods=N,freq='h')):
    raise RuntimeError('Beklenen UTC saatlik zaman dizisi uyusmuyor')
idx_first = int(np.searchsorted(when.asi8,TRAIN_END.value))
idx_test = int(np.searchsorted(when.asi8,TEST_START.value))
if (idx_first,idx_test)!=(8784,17544): raise RuntimeError('Kesim indeksleri farkli')
bounds=[TRAIN_END+pd.DateOffset(months=i) for i in range(13)]
month_idx=[int(np.searchsorted(when.asi8,v.value)) for v in bounds]
if month_idx[-1]!=idx_test: raise RuntimeError('Aylik pencere sonu hatali')
parts=(when[:idx_test].hour.to_numpy()//6).astype(np.int16)

print('='*78)
print('32 - CESNET / GECMIS TRAFIKTEN SONRAKI SAATE KOSULLU ILISKI')
print('Ayni 30/31 kurum-aylar, ayni lag maskesi. Test yok; yeni model yok.')
print('Ilk yil lag1 6 dilim x UTC saat 4 parcasi; hucre ici log-hedef farki.')
print('Retrospektif betimsel pilot; kesin concept drift / nedensellik iddiasi YOK.')
print('='*78)

rows=[]; seen=set(); eligible=0; no_match=0
with tarfile.open(ARCHIVE,'r|gz') as arc:
    for m in arc:
        nm=m.name.replace('\\','/')
        if not (m.isfile() and nm.startswith('institutions/agg_1_hour/') and nm.endswith('.csv')): continue
        kid_str=Path(nm).stem
        if not kid_str.isdigit(): raise RuntimeError(f'Kurum adi hatali: {nm}')
        kid=int(kid_str)
        if kid in seen: raise RuntimeError(f'Cift kurum ID {kid}')
        seen.add(kid)
        if kid not in cohort_ids:
            if len(seen)%50==0: print('Taranan kurum:',len(seen))
            continue
        eligible+=1
        with arc.extractfile(m) as fp:
            data=pd.read_csv(io.BytesIO(fp.read()),usecols=['id_time','n_flows'])
        ids=data.id_time.to_numpy(dtype=np.int64)
        vals=data.n_flows.to_numpy(dtype=np.float64)
        if len(ids)!=len(np.unique(ids)) or (ids<0).any() or (ids>=N).any():
            raise RuntimeError(f'{kid}: id_time gecersiz')
        if not np.isfinite(vals).all() or (vals<0).any():
            raise RuntimeError(f'{kid}: n_flows gecersiz')
        # Bagimsiz test hedefleri seriye dahil EDILMEZ.
        select=ids<idx_test
        series=np.full(idx_test,np.nan)
        series[ids[select]]=vals[select]
        lag1=np.full(idx_test,np.nan)
        lag1[1:]=series[:-1]
        good=np.isfinite(series)&np.isfinite(lag1)
        for lag in (24,168):
            z=np.zeros(idx_test,dtype=bool)
            z[lag:]=np.isfinite(series[:-lag])
            good &= z
        tr=np.flatnonzero(good[:idx_first]);
        if len(tr)<500: raise RuntimeError(f'{kid}: ilk yil uygun ornekler 500 alti')
        xtr=np.log1p(lag1[tr]); ytr=np.log1p(series[tr])
        # Egitimden turetilen kategoriler. Degerlerin tekrar etmesi halinde
        # kategori sayisini azalt; test/validasyon bilgisi kullanilmaz.
        edges=np.unique(np.quantile(xtr,np.linspace(0,1,N_BINS+1)[1:-1]))
        bins_tr=np.searchsorted(edges,xtr,side='right')
        cell_tr=bins_tr*N_DAYPARTS+parts[tr]
        cells=(len(edges)+1)*N_DAYPARTS
        mean_tr=np.full(cells,np.nan)
        cnt_tr=np.bincount(cell_tr,minlength=cells)
        sum_tr=np.bincount(cell_tr,weights=ytr,minlength=cells)
        enough=cnt_tr>=MIN_TRAIN_CELL
        mean_tr[enough]=sum_tr[enough]/cnt_tr[enough]
        # Asiri dusuk varyansli kurumlarda uygunluk, olcek degerleri raporlanir.
        scale=max(float(np.percentile(ytr,75)-np.percentile(ytr,25)),SCALE_FLOOR)
        for ai in range(12):
            mo=ai+1
            start,end=month_idx[ai],month_idx[ai+1]
            eval_ids=np.flatnonzero(good[start:end])+start
            if len(eval_ids)<MIN_MONTH:
                if (kid,mo) in keys: raise RuntimeError(f'{kid} ay {mo}: 30 raporunda var; bu kodda yetersiz')
                continue
            if (kid,mo) not in keys: raise RuntimeError(f'{kid} ay {mo}: 30 raporunda olmayan ay')
            xx=np.log1p(lag1[eval_ids]); yy=np.log1p(series[eval_ids])
            c=np.searchsorted(edges,xx,side='right')*N_DAYPARTS+parts[eval_ids]
            cnt=np.bincount(c,minlength=cells)
            sumy=np.bincount(c,weights=yy,minlength=cells)
            goodcell=(cnt>=MIN_MONTH_CELL)&enough
            covered=int(cnt[goodcell].sum())
            cover=covered/len(eval_ids)
            delta=np.full(cells,np.nan)
            delta[goodcell]=sumy[goodcell]/cnt[goodcell]-mean_tr[goodcell]
            # Ayin kapsanan orneklerinin agirliklariyla mutlak kosullu log-fark.
            if covered and cover>=MIN_MONTH_MATCH:
                shift=float(np.dot(cnt[goodcell]/covered,np.abs(delta[goodcell]))/scale)
                signed=float(np.dot(cnt[goodcell]/covered,delta[goodcell])/scale)
            else:
                shift=signed=np.nan; no_match+=1
            rows.append(dict(kurum_id=kid,ay_sira=mo,ortak_ornek=len(eval_ids),
                egitim_kosul_hucresi=cells,egitim_dolu_hucre=int(enough.sum()),
                ay_eslesen_hucre=int(goodcell.sum()),
                ay_kapsanan_ornek=int(covered),ay_kosullu_eslesme_orani=float(cover),
                ilk_yil_log_hedef_iqr_olcek=float(scale),
                kosullu_mutlak_log_fark_normalize=shift,
                kosullu_isaretli_log_fark_normalize=signed,
                yetersiz_kapsam=bool(not np.isfinite(shift))))
        if len(seen)%50==0: print('Taranan kurum:',len(seen))
if len(seen)!=EXPECTED_INST or eligible!=len(cohort_ids):
    raise RuntimeError(f'Arsiv kurum/candidate sayisi uyusmadi: {len(seen)}/{eligible}')
shift=pd.DataFrame(rows)
if shift.empty or shift.duplicated(['kurum_id','ay_sira']).any(): raise RuntimeError('Kosullu fark raporu bos/cift')
result=paired.merge(shift,on=['kurum_id','ay_sira','ortak_ornek'],how='outer',indicator=True,validate='one_to_one')
if not result['_merge'].eq('both').all() or len(result)!=len(paired):
    raise RuntimeError('30-31 ve 32 kurum-ay eslesmesi saglanamadi')
result.drop(columns=['_merge'],inplace=True)
result.sort_values(['kurum_id','ay_sira'],inplace=True)
COL='kosullu_mutlak_log_fark_normalize'
W1='w1_ilk_yil_haftalik_duzeltilmis_normalize'

def rho(a,b):
    v=pd.DataFrame({'x':a,'y':b}).dropna()
    if len(v)<6 or v.x.nunique()<2 or v.y.nunique()<2: return np.nan
    return float(spearmanr(v.x,v.y).statistic)

month=[]
for mi,g in result.groupby('ay_sira',sort=True):
    valid=g.dropna(subset=[COL])
    month.append(dict(ay_sira=int(mi),kurum=int(len(g)),kosullu_olculen=int(len(valid)),
        kosullu_kapsam_medyan=float(g.ay_kosullu_eslesme_orani.median()),
        kosullu_fark_medyan=float(valid[COL].median()) if len(valid) else np.nan,
        marjinal_w1_medyan=float(g[W1].median()),
        sabit_smape_medyan=float(g.sabit_smape.median()),
        guncel_eksi_sabit_smape_medyan=float(g.guncel_eksi_sabit_smape.median()),
        kosullu_fark_ve_sabit_smape_rho=rho(valid[COL],valid.sabit_smape),
        kosullu_fark_ve_guncelleme_kazanci_rho=rho(valid[COL],-valid.guncel_eksi_sabit_smape)))
mo_summary=pd.DataFrame(month)
by_inst=[]
for kid,g in result.groupby('kurum_id',sort=True):
    by_inst.append(dict(kurum_id=int(kid),degerlendirilen_ay=int(len(g)),
        kosullu_olculen_ay=int(g[COL].notna().sum()),
        kosullu_ve_sabit_hata_rho=rho(g[COL],g.sabit_smape),
        kosullu_ve_yeniden_egitim_kazanci_rho=rho(g[COL],-g.guncel_eksi_sabit_smape)))
inst_summary=pd.DataFrame(by_inst)
valid=result.dropna(subset=[COL]).copy()
if valid.empty: raise RuntimeError('Hicbir kurum-ay icin kosullu fark olculemedi')
q25,q75=valid[COL].quantile([.25,.75])
lo=valid.loc[valid[COL]<=q25]
hi=valid.loc[valid[COL]>=q75]

OUT.mkdir(parents=True,exist_ok=True)
for name,tab in {
  '32_Kurum_Ay_Kosullu_Iliski_Ve_Hata.tsv':result,
  '32_Aylik_Kosullu_Iliski_Ozeti.tsv':mo_summary,
  '32_Kurum_Ici_Kosullu_Iliski_Korelasyonlari.tsv':inst_summary
}.items():
    p=OUT/name
    tab.to_csv(p,sep='\t',index=False,encoding='utf-8-sig',float_format='%.8f')
    print('Kaydedildi:',p,'| satir:',len(tab))
summary=dict(asama=32,amac='Ilk yila gore parcali kosullu trafik iliskisi degisiminin betimsel incelenmesi',
    ilk_yil_bitis_haric=str(TRAIN_END),gelistirme_bitis_haric=str(TEST_START),
    test_kullanildi=False,model_egitildi=False,kurum=int(len(inst_summary)),
    kurum_ay=int(len(result)),kosullu_olculen_kurum_ay=int(len(valid)),
    yetersiz_kapsam_kurum_ay=int(result[COL].isna().sum()),
    kosul='Egitim yilinda belirlenen lag1 log quantile dilimleri + UTC 6 saatlik gun parcasi',
    quantile_bin_hedefi=N_BINS,utc_saat_parcasi=N_DAYPARTS,
    min_egitim_hucre_ornegi=MIN_TRAIN_CELL,min_ay_hucre_ornegi=MIN_MONTH_CELL,
    min_ay_ornek_kapsam_orani=MIN_MONTH_MATCH,
    olcek='Ilk egitim yili log hedef IQR, minimum 0.1',
    kosullu_fark_q25=float(q25),kosullu_fark_q75=float(q75),
    dusuk_kosullu_grup_sabit_smape_medyan=float(lo.sabit_smape.median()),
    yuksek_kosullu_grup_sabit_smape_medyan=float(hi.sabit_smape.median()),
    dusuk_kosullu_grup_guncelleme_farki_medyan=float(lo.guncel_eksi_sabit_smape.median()),
    yuksek_kosullu_grup_guncelleme_farki_medyan=float(hi.guncel_eksi_sabit_smape.median()),
    sinirlar=[
      '24 kosul hucresi tum P(Y|lag1,lag24,lag168) yapisini temsil etmez.',
      'Kisa aylik hucrelerde orneklem degiskenligi ve mevsimsellik etkilidir.',
      'Hucrelerin ay-agirlikli farki kosullu ortalama kaymasi icin tanimlayici gostergedir; kesin real concept drift kaniti degildir.',
      'Aylik trafik miktari ve hedef dagilimi degisikligi ile artik iliskiler birbirine karisabilir.',
      'Retrospektif ay sonu gercekleri kullanilir, gercek-zamanli erken alarm iddiasi yoktur.',
      'Aylik guncelleme kazanci kucuk oldugundan guclu pratik fayda iddiasi yapilmaz.',
      'Kurumlar ve aylar bagimsiz varsayilmaz; p-degerleri/otomatik karar esigi yoktur.',
      'Yalniz gelistirme donemi; testin hicbir hedef degeri okunmadi.',
    ])
js=OUT/'32_Kosullu_Iliski_Deney_Protokolu.json'
js.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print('Kaydedildi:',js)
print('\n=== 30/31 ILE TAM ESLESME ===')
print('Kurum:',summary['kurum'],'| kurum-ay:',summary['kurum_ay'],
      '| olculen:',summary['kosullu_olculen_kurum_ay'],'| dusuk kapsam:',summary['yetersiz_kapsam_kurum_ay'])
print('\n=== AYLIK KOSULLU ILISKI / SABIT HATA / YENIDEN EGITIM ===')
print(mo_summary.round(4).to_string(index=False))
print('\n=== KURUM ICINDE ILISKI ===')
for col in ['kosullu_ve_sabit_hata_rho','kosullu_ve_yeniden_egitim_kazanci_rho']:
    r=inst_summary[col].dropna()
    print(col, '| n:',len(r),'medyan:',round(float(r.median()),4) if len(r) else 'N/A',
          '| pozitif:',int((r>0).sum()),'negatif:',int((r<0).sum()))
print('\n=== ALT / UST KOSULLU FARK CEYREKLERI (KARAR ESIGI DEGIL) ===')
print('Alt/ust grubun sabit SMAPE medyanlari:',round(float(lo.sabit_smape.median()),4),round(float(hi.sabit_smape.median()),4))
print('Alt/ust grubun aylik-sabit SMAPE farki medyanlari:',round(float(lo.guncel_eksi_sabit_smape.median()),4),round(float(hi.guncel_eksi_sabit_smape.median()),4))
print('\n=== BILIMSEL SINIRLAR ===')
print('Bu KOSULLU ORTALAMA gostergesidir; P(Y|X) dagiliminin tamamini olcmez.')
print('Kesin concept drift / nedensellik / onceden alarm iddiasi YOK.')
print('32 TAMAMLANDI. Test kullanilmadi; yeni model egitilmedi; ham veri degistirilmedi.')
