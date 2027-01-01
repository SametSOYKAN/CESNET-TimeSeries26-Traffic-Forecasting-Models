# -*- coding: utf-8 -*-
"""DENEY 47.3 (REVIZE) — CESNET-TimeSeries26.

1) Kurum secimini yalniz ilk EGITIM YILI verileriyle aday olarak inceler.
2) 10 dk, 1 saat, 1 gun serilerinin tam/ortak gunlerini denetler.
3) Ertesi gun ve sonraki TAM UTC hafta icin ortak degerlendirme maskelerini
   ve SMAPE, MAE, RMSE, WAPE, R2, MASE hesaplanabilirligini inceler.
4) Filtrelerin kac kurum / kurum-gun / kurum-hafta disladigini raporlar.

MODEL EGITMEZ. Tahmin ya da basari metrigi hesaplamaz. 2025-10-09 sonrasi
TARIHSEL TEST HEDEF DEGERLERINI KULLANMAZ. Ham veriyi degistirmez.

Google Colab: CPU. Gerekli paketler: numpy, pandas.
Kullanim: runpy.run_path(..., run_name='__main__')

Uc olcekteki n_flows gunluk toplamlari birbirine uyusmadigi veya gun eksik
oldugu durumda o gunu ortak tahmin gercegi olarak KULLANMAZ.
10 dakika etiketleri UTC tam 10-dakika sinirina denk gelmez; zamanlar
YUVARLANMAZ, KAYDIRILMAZ. Takvim gunu/grup anahtari hesaplanir.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = Path(os.environ.get('CESNET47_ARCHIVE', str(ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz')))
OUT_ROOT = Path(os.environ.get('CESNET47_REPORT_ROOT', str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
FIRST = pd.Timestamp('2023-10-09T00:00:00Z')
FIRST_YEAR_END = pd.Timestamp('2024-10-09T00:00:00Z')
TRAIN_END = pd.Timestamp('2025-07-01T00:00:00Z')
VALID_END = pd.Timestamp('2025-10-09T00:00:00Z')
SCALES = ('10_minutes', '1_hour', '1_day')
SLOTS = {'10_minutes':144, '1_hour':24, '1_day':1}
NS_DAY = 86_400_000_000_000
NS_SLOT = {s:NS_DAY // n for s,n in SLOTS.items()}
HISTORY_DAYS = 7  # Onaya sunulan ortak ilk karsilastirma gecmisi; kilitli degil.
INITIAL_COVERAGES = (.70, .80, .90, .95)  # Duyarlilik: tek esik dogal yasa degildir.
INITIAL_FULL_DAY_MINIMA = (0, 90, 180, 270)  # Ilk 366 gunun uc olcekte tam gun sayisi.
OLD_MIN_HOURLY_COVERAGE = .90
OLD_MIN_3LAG_ROWS = 500
FILE_RE = re.compile(r'^institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv$')
AXIS_PATHS = {s:f'institutions/times/times_{s}.csv' for s in SCALES}
N_INST = int(os.environ.get("CESNET47_EXPECTED_INSTITUTIONS", "285"))


def ensure(cond, text):
    if not cond:
        raise RuntimeError(text)


def save(df, path):
    df.to_csv(path, sep='\t', encoding='utf-8-sig', index=False, float_format='%.10g')
    print(f'Kaydedildi: {path.name} | satir: {len(df):,}')


def read_axes():
    result={}
    with tarfile.open(ARCHIVE,'r|gz') as tar:
        for info in tar:
            nm=info.name.replace('\\','/').lstrip('./')
            if info.isfile() and nm in AXIS_PATHS.values():
                key=next(s for s,n in AXIS_PATHS.items() if n==nm)
                with tar.extractfile(info) as fp:
                    frame=pd.read_csv(io.BytesIO(fp.read()),usecols=['id_time','time'])
                ids=pd.to_numeric(frame['id_time'],errors='coerce').to_numpy()
                ensure(np.isfinite(ids).all() and np.array_equal(ids.astype(np.int64),np.arange(len(ids))),
                       f'{key}: zaman id_time ekseni beklenen sirada degil')
                ts=pd.DatetimeIndex(pd.to_datetime(frame['time'],utc=True,errors='coerce'))
                ensure(ts.notna().all() and ts.is_monotonic_increasing and ts.is_unique,
                       f'{key}: tekrarli, bozulan veya sirasi karisan zaman damgasi')
                result[key]=ts
                print(f'Zaman ekseni: {key} | kayit: {len(ts):,}')
            if len(result)==len(SCALES): break
    ensure(len(result)==3, f'Zaman eksenleri eksik: {set(SCALES)-set(result)}')
    return result


def make_lookup(axis, scale, days_count):
    ticks=axis.asi8
    d=(ticks//NS_DAY)-(FIRST.value//NS_DAY)
    return {'day':d.astype(np.int32),
            'slot':(ticks//NS_SLOT[scale]).astype(np.int64),
            'in_scope':((d>=0)&(d<days_count))}


def read_institution(fp, scale, axis, lookup, n_days, n_train, n_initial):
    # Verinin tamamini dosyadan okur; testteki n_flows degerini SAYIYA
    # DONUSTURMEDEN, id_time zaman esigiyle keser.
    raw=pd.read_csv(io.BytesIO(fp.read()),usecols=['id_time','n_flows'],dtype=str)
    nums=pd.to_numeric(raw['id_time'],errors='coerce').to_numpy(dtype=np.float64)
    valid_id=np.isfinite(nums)&(nums>=0)&(nums<len(axis))&(nums==np.floor(nums))
    ids=nums[valid_id].astype(np.int64)
    rows=raw.loc[valid_id,:].copy()
    keep=lookup['in_scope'][ids]
    ids=ids[keep]
    rows=rows.iloc[np.flatnonzero(keep)].copy()
    # Bu noktadan sonra test satiri yok.
    vals=pd.to_numeric(rows['n_flows'],errors='coerce').to_numpy(dtype=np.float64)
    repeated=pd.Index(ids).duplicated(keep=False)
    finite=np.isfinite(vals)
    nonnegative_integer=finite & (vals>=0)&(vals==np.floor(vals)) & (vals<=9e15)
    good=~repeated&nonnegative_integer
    ix=ids[good]
    y=vals[good].astype(np.int64)
    day=lookup['day'][ix].astype(np.int64)
    count=np.bincount(day,minlength=n_days)
    # Nominal UTC 10-dakikalik slotlar; timestamp degistirilmez.
    unique_native=np.unique(lookup['slot'][ix])
    days_unique=(unique_native // SLOTS[scale])-(FIRST.value//NS_DAY)
    unique_per_day=np.bincount(days_unique.astype(np.int64),minlength=n_days)
    full=(count==SLOTS[scale])&(unique_per_day==SLOTS[scale])
    summed=np.zeros(n_days,dtype=np.int64)
    np.add.at(summed,day,y)
    summed[~full]=-1
    cov_initial=int(count[:n_initial].sum())/(n_initial*SLOTS[scale])
    cov_train=int(count[:n_train].sum())/(n_train*SLOTS[scale])
    cov_val=int(count[n_train:].sum())/((n_days-n_train)*SLOTS[scale])
    return {
      'full':full, 'sum':summed, 'count':count,
      'cover_first':cov_initial, 'cover_train':cov_train, 'cover_val':cov_val,
      'full_first':int(full[:n_initial].sum()),
      'full_train':int(full[:n_train].sum()),
      'full_val':int(full[n_train:].sum()),
      'bad_ids_file':int((~valid_id).sum()),
      'duplicates_pretest':int(repeated.sum()),
      'invalid_values_pretest':int((~nonnegative_integer).sum()),
      'nominal_collisions_pretest':int(np.maximum(count-unique_per_day,0).sum()),
      'hour_ids':ix if scale=='1_hour' else None,
    }


def old_3lag_count(ids, haxis, first_year_end):
    present=np.zeros(len(haxis),dtype=bool)
    present[ids]=True
    p=present.copy()
    for lag in (1,24,168):
        shifted=np.zeros(len(haxis),dtype=bool)
        shifted[lag:]=present[:-lag]
        p &= shifted
    return int(p[:int(haxis.searchsorted(first_year_end))].sum())


def contiguous_preceding(ok, span):
    pref=np.r_[0,np.cumsum(ok.astype(np.int64))]
    past=np.zeros(len(ok),dtype=bool)
    if len(ok)>span:
        ids=np.arange(span,len(ok))
        past[ids]=(pref[ids]-pref[ids-span]==span)
    return past


def adjacent_mase_stats(ok, values, lag, end):
    # Yalniz EGITIM gunlerinde gercek hedef ve gecmis gercek hedef,
    # iki tam pencere icin naive mutlak hata referans olcegi.
    if end<=lag: return 0,float('nan')
    a=np.flatnonzero(ok[lag:end]&ok[:end-lag]) + lag
    if not len(a): return 0,float('nan')
    denom=float(np.mean(np.abs(values[a].astype(np.float64)-values[a-lag])))
    return int(len(a)),denom


def flag_metrics(train_1_den, train_7_den, train_week_den,
                 daily_targets, weekly_targets):
    vals_d=np.asarray(daily_targets,dtype=np.float64)
    vals_w=np.asarray(weekly_targets,dtype=np.float64)
    def one(arr, denom):
        n=len(arr)
        return {
          'n_ornek':n, 'smape_mae_rmse_hesaplanabilir':bool(n>=1),
          'wape_payda_sifirdan_buyuk':bool(n>=1 and np.sum(np.abs(arr))>0),
          'r2_enaz_2_ve_sabit_olmayan':bool(n>=2 and np.var(arr)>0),
          'mase_train_payda_pozitif':bool(n>=1 and np.isfinite(denom) and denom>0),
          'alti_metrik_teknik_olarak_hesaplanabilir':bool(
               n>=2 and np.var(arr)>0 and np.sum(np.abs(arr))>0
               and np.isfinite(denom) and denom>0),
        }
    return one(vals_d,train_1_den),one(vals_w,train_week_den),one(vals_d,train_7_den)


def main():
    ensure(ARCHIVE.is_file(), f'Arsiv bulunamadi: {ARCHIVE}')
    n_days=int((VALID_END-FIRST)/pd.Timedelta(days=1))
    n_train=int((TRAIN_END-FIRST)/pd.Timedelta(days=1))
    n_initial=int((FIRST_YEAR_END-FIRST)/pd.Timedelta(days=1))
    ensure((n_days,n_train,n_initial)==(731,631,366), 'Tarih araliklari degisti')
    out=OUT_ROOT/f'47_03_REVIZE_ON_DENETIM_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")}'
    out.mkdir(parents=True,exist_ok=False)
    print('='*81)
    print('DENEY 47.3 REVIZE | 285 KURUM / 3 OLCEK / 1 GUN VE 1 HAFTA PROTOKOLU')
    print('SALT OKUNUR | MODEL EGITIMI YOK | 2025-10-09+ TEST HEDEFI YOK')
    print('KOHORT, GECMIS FILTRESI VE TAHMIN UFKU HENUZ ONAYLANMADI')
    print('Arsiv:',ARCHIVE)
    print('Cikti:',out)
    print('='*81)
    print('EGITIM',FIRST,'..',TRAIN_END,'(haric); gun',n_train)
    print('DOGRULAMA',TRAIN_END,'..',VALID_END,'(haric); gun',n_days-n_train)
    print('TARIHSEL TEST: yeni model seciminde KULLANILMIYOR')
    axes=read_axes()
    look={s:make_lookup(axes[s],s,n_days) for s in SCALES}
    dates=pd.date_range(FIRST,VALID_END,freq='D',inclusive='left')
    # Takvim haftasi Pazartesi 00.00 UTC'de baslar; tum 7 gun dolu olacak.
    week_starts=np.array([i for i in range(n_days-6) if dates[i].weekday()==0],dtype=int)
    train_week_starts=week_starts[week_starts+7<=n_train]
    valid_week_starts=week_starts[(week_starts>=n_train)&(week_starts+7<=n_days)]
    print('Tam hafta takvimi / egitim:',len(train_week_starts),'/ dogrulama:',len(valid_week_starts))
    per_inst={}
    seen={s:set() for s in SCALES}
    with tarfile.open(ARCHIVE,'r|gz') as tar:
        inspected=0
        for item in tar:
            if not item.isfile():continue
            nm=item.name.replace('\\','/').lstrip('./')
            match=FILE_RE.fullmatch(nm)
            if not match:continue
            scale,sid=match.groups(); inst=int(sid)
            ensure(inst not in seen[scale], f'Yinelenen dosya: {scale}/{inst}')
            seen[scale].add(inst)
            with tar.extractfile(item) as fp:
                data=read_institution(fp,scale,axes[scale],look[scale],n_days,n_train,n_initial)
            per_inst.setdefault(inst,{})[scale]=data
            inspected+=1
            if inspected%150==0: print('Denetlenen kurum-olcek:',inspected)
    all_ids=sorted(set.union(*seen.values()))
    common_ids=sorted(set.intersection(*seen.values()))
    print('Uc olcekte ortak kurum:',len(common_ids),'| tum kurum:',len(all_ids))
    ensure(len(common_ids)>0,'Hicbir uc olcekli kurum bulunamadi')
    ensure(len(seen['1_hour'])==N_INST,
           f'Beklenen saatlik kurum sayisi {N_INST}; bulundu {len(seen["1_hour"])}')
    inst_rows=[]; day_rows=[]; week_rows=[]; cover_rows=[]; metric_rows=[]
    candidate_rows=[]; omitted=[]
    for inst in all_ids:
        if inst not in common_ids:
            omitted.append({'kurum_id':inst,'eksik_olcekler':','.join(s for s in SCALES if s not in per_inst[inst])})
            continue
        raw=per_inst[inst]
        per_scale_full={s:raw[s]['full'] for s in SCALES}
        complete=np.logical_and.reduce([per_scale_full[s] for s in SCALES])
        total_10=raw['10_minutes']['sum']
        total_1h=raw['1_hour']['sum']
        total_day=raw['1_day']['sum']
        concordant=complete & (total_10==total_1h) & (total_1h==total_day)
        disagree=complete & ~concordant
        prior7=contiguous_preceding(concordant,HISTORY_DAYS)
        v_valid=(concordant & prior7)
        # 7 gun tahmini: TAM UTC haftasi + onceki tam 7 gun, her iki taraf
        # ortak gozlem ve uc olcekte uygun. Dogrulama haftasi asla kirpilmaz.
        week_ok=np.zeros(n_days,dtype=bool)
        week_hist=np.zeros(n_days,dtype=bool)
        prefix=np.r_[0,np.cumsum(concordant.astype(np.int64))]
        for start in week_starts:
            wk_complete=prefix[start+7]-prefix[start]==7
            wk_hist=start>=7 and prefix[start]-prefix[start-7]==7
            week_ok[start]=wk_complete
            week_hist[start]=wk_hist
        valid_day_ids=np.flatnonzero(v_valid[n_train:])+n_train
        valid_weeks=np.array([w for w in valid_week_starts
                              if week_ok[w] and week_hist[w]],dtype=int)
        week_y=np.array([int(total_day[w:w+7].sum()) for w in valid_weeks],dtype=np.int64)
        train_d1_n,train_d1_den=adjacent_mase_stats(concordant,total_day,1,n_train)
        train_d7_n,train_d7_den=adjacent_mase_stats(concordant,total_day,7,n_train)
        # Haftalik MASE: egitimdeki birbirini izleyen iki TAM haftanin
        # farklarina dayanir. Iki haftadan birinin eksik olmasi uygunsuzdur.
        valid_train_week_starts=np.array([w for w in train_week_starts if week_ok[w]],dtype=int)
        valid_train_week_set=set(valid_train_week_starts.tolist())
        diff_week=[]
        for w in valid_train_week_starts:
            if w-7 in valid_train_week_set:
                diff_week.append(abs(int(total_day[w:w+7].sum())-
                                     int(total_day[w-7:w].sum())))
        train_week_denom=float(np.mean(diff_week)) if diff_week else float('nan')
        mday,mweek,mseason=flag_metrics(train_d1_den,train_d7_den,train_week_denom,
                                       total_day[valid_day_ids],week_y)
        old_lag=old_3lag_count(raw['1_hour']['hour_ids'],axes['1_hour'],FIRST_YEAR_END)
        old_candidate=bool(raw['1_hour']['cover_first']>=OLD_MIN_HOURLY_COVERAGE
                           and old_lag>=OLD_MIN_3LAG_ROWS)
        first_complete=int(concordant[:n_initial].sum())
        cohort90=bool(all(raw[s]['cover_first']>=.90 for s in SCALES))
        for threshold in INITIAL_COVERAGES:
            for minday in INITIAL_FULL_DAY_MINIMA:
                if all(raw[s]['cover_first'] >= threshold for s in SCALES) and first_complete>=minday:
                    candidate_rows.append({'kurum_id':inst,'esik_ilk_yil_kapsam':threshold,
                        'esik_ilk_yil_tam_ortak_gun':minday})
        inst_rows.append({
          'kurum_id':inst,'eski_276_kuralina_uygun':old_candidate,
          'eski_3_gecikmeli_ilk_yil_ornek':old_lag,
          'uc_olcek_ilk_yil_enaz_90_yuzde_kapsam':cohort90,
          'ilk_yil_uc_olcekte_tam_ve_tutarli_gun':first_complete,
          'egitim_uc_olcekte_tam_ve_tutarli_gun':int(concordant[:n_train].sum()),
          'dogrulama_uc_olcekte_tam_ve_tutarli_gun':int(concordant[n_train:].sum()),
          'dogrulama_7gun_gecmis_ile_ortak_gun':int(len(valid_day_ids)),
          'dogrulama_7gun_gecmis_ile_ortak_hafta':int(len(valid_weeks)),
          'dogrulama_ortak_tam_ama_toplam_farki_gun':int(disagree[n_train:].sum()),
          'egitim_ortak_tam_ama_toplam_farki_gun':int(disagree[:n_train].sum()),
          'egitim_MASE_gun_1_fark_cifti':train_d1_n,
          'egitim_MASE_gun_7_fark_cifti':train_d7_n,
          'egitim_MASE_hafta_bir_onceki_fark_cifti':len(diff_week),
          'egitim_MASE_gun_1_payda':train_d1_den,
          'egitim_MASE_gun_7_payda':train_d7_den,
          'egitim_MASE_hafta_payda':train_week_denom,
          'gun_6_metrik_teknik_hesaplanabilir':mday['alti_metrik_teknik_olarak_hesaplanabilir'],
          'hafta_6_metrik_teknik_hesaplanabilir':mweek['alti_metrik_teknik_olarak_hesaplanabilir'],
          **{f'ilk_yil_{s}_kapsam':raw[s]['cover_first'] for s in SCALES},
          **{f'egitim_{s}_kapsam':raw[s]['cover_train'] for s in SCALES},
          **{f'dogrulama_{s}_kapsam':raw[s]['cover_val'] for s in SCALES},
          **{f'egitim_{s}_tam_gun':raw[s]['full_train'] for s in SCALES},
          **{f'dogrulama_{s}_tam_gun':raw[s]['full_val'] for s in SCALES},
        })
        for s in SCALES:
            cover_rows.append({'kurum_id':inst,'olcek':s,
              'ilk_yil_kapsam':raw[s]['cover_first'],
              'egitim_kapsam':raw[s]['cover_train'],
              'dogrulama_kapsam':raw[s]['cover_val'],
              'ilk_yil_tam_gun':raw[s]['full_first'],
              'egitim_tam_gun':raw[s]['full_train'],
              'dogrulama_tam_gun':raw[s]['full_val'],
              'test_verisi_degerlendirmeye_katilmadi':True,
              'gecersiz_kayit_pretest':raw[s]['invalid_values_pretest'],
              'tekrarli_id_pretest':raw[s]['duplicates_pretest'],
              'nominal_slot_cakismasi_pretest':raw[s]['nominal_collisions_pretest']})
        for d in range(n_train,n_days):
            day_rows.append({'kurum_id':inst,'hedef_gun_UTC':dates[d].date().isoformat(),
              'yalniz_egitim_ile_eski_kohort':old_candidate,
              'yalniz_egitim_ile_uc_olcek_90':cohort90,
              'on_dakika_tam':bool(raw['10_minutes']['full'][d]),
              'saatlik_tam':bool(raw['1_hour']['full'][d]),
              'gunluk_tam':bool(raw['1_day']['full'][d]),
              'uc_olcek_tam':bool(complete[d]),
              'uc_olcek_toplam_tutarli':bool(concordant[d]),
              'onceki_7gun_tam_tutarli':bool(prior7[d]),
              'gunluk_ortak_degerlendirme':bool(v_valid[d])})
        for start in valid_week_starts:
            week_rows.append({'kurum_id':inst,'hafta_baslangici_UTC':dates[start].date().isoformat(),
              'yalniz_egitim_ile_eski_kohort':old_candidate,
              'yalniz_egitim_ile_uc_olcek_90':cohort90,
              'gelecek_7_gun_tam_tutarli':bool(week_ok[start]),
              'onceki_7_gun_tam_tutarli':bool(week_hist[start]),
              'haftalik_ortak_degerlendirme':bool(week_ok[start] and week_hist[start])})
        for horizon,result,naive_n in [
            ('1_gun',mday,train_d1_n),('1_hafta',mweek,len(diff_week)),
            ('1_gun_MASE7_duyarlilik',mseason,train_d7_n)]:
            metric_rows.append({'kurum_id':inst,'ufuk':horizon,
              'eski_kohort':old_candidate,'uc_olcek_90':cohort90,
              'mase_egitim_naive_cift':naive_n,**result})
    c=pd.DataFrame(inst_rows).sort_values('kurum_id')
    d=pd.DataFrame(day_rows).sort_values(['kurum_id','hedef_gun_UTC'])
    w=pd.DataFrame(week_rows).sort_values(['kurum_id','hafta_baslangici_UTC'])
    cov=pd.DataFrame(cover_rows).sort_values(['kurum_id','olcek'])
    metric=pd.DataFrame(metric_rows).sort_values(['kurum_id','ufuk'])
    cand=pd.DataFrame(candidate_rows,columns=['kurum_id','esik_ilk_yil_kapsam','esik_ilk_yil_tam_ortak_gun'])
    absent=pd.DataFrame(omitted,columns=['kurum_id','eksik_olcekler'])
    all_base=pd.DataFrame([{'kurum_id':i} for i in all_ids])
    for label,frame in [
      ('47_03_Kurum_Uygunlugu_ve_Gelecek_Kapsami.tsv',c),
      ('47_03_Olcek_Bazinda_Egitim_Dogrulama_Kalitesi.tsv',cov),
      ('47_03_Ortak_Dogrulama_Gunleri.tsv',d),
      ('47_03_Ortak_Tam_Haftalar.tsv',w),
      ('47_03_Alti_Metrik_Hesaplanabilirlik.tsv',metric),
      ('47_03_Egitim_Tabanli_Esik_Duyarliligi_Adaylari.tsv',cand),
      ('47_03_Eksik_Kurum_Olcek.tsv',absent)]:
        save(frame,out/label)
    combos=pd.MultiIndex.from_product([INITIAL_COVERAGES, INITIAL_FULL_DAY_MINIMA],
                                       names=['esik_ilk_yil_kapsam','esik_ilk_yil_tam_ortak_gun'])
    if len(cand):
        sensitivity=(cand.groupby(['esik_ilk_yil_kapsam','esik_ilk_yil_tam_ortak_gun'])
                          .kurum_id.nunique().reindex(combos,fill_value=0)
                          .rename('kurum').reset_index())
    else:
        sensitivity=combos.to_frame(index=False)
        sensitivity['kurum']=0
    save(sensitivity,out/'47_03_Kohort_Esik_Duyarliligi_Ozeti.tsv')
    old=c['eski_276_kuralina_uygun']
    three=c['uc_olcek_ilk_yil_enaz_90_yuzde_kapsam']
    def counts(which):
        sub=c.loc[which]
        ids=set(sub.kurum_id.to_list())
        subd=d[d.kurum_id.isin(ids)]
        subw=w[w.kurum_id.isin(ids)]
        n_cd=int(subd.gunluk_ortak_degerlendirme.sum())
        n_cw=int(subw.haftalik_ortak_degerlendirme.sum())
        return {
          'egitimde_aday_kurum':len(sub),
          'dogrulamada_enaz_bir_gunu_olan_kurum':int((sub.dogrulama_7gun_gecmis_ile_ortak_gun>=1).sum()),
          'dogrulamada_enaz_iki_gunu_olan_kurum':int((sub.dogrulama_7gun_gecmis_ile_ortak_gun>=2).sum()),
          'dogrulamada_enaz_bir_haftasi_olan_kurum':int((sub.dogrulama_7gun_gecmis_ile_ortak_hafta>=1).sum()),
          'dogrulamada_enaz_iki_haftasi_olan_kurum':int((sub.dogrulama_7gun_gecmis_ile_ortak_hafta>=2).sum()),
          'dogrulama_toplam_kurum_gun':n_cd,
          'dogrulama_toplam_kurum_hafta':n_cw,
          'ortak_gun_kapsam_yuzde':round(100*n_cd/max(1,len(sub)*(n_days-n_train)),4),
          'ortak_hafta_kapsam_yuzde':round(100*n_cw/max(1,len(sub)*len(valid_week_starts)),4),
          'potansiyel_kurum_gun':len(sub)*(n_days-n_train),
          'uc_olcekte_tam_hedef_gun':int(subd.uc_olcek_tam.sum()),
          'uc_olcekte_tam_ve_toplam_tutarli_hedef_gun':int(subd.uc_olcek_toplam_tutarli.sum()),
          'hedef_tam_degil_diye_dislanan_gun':int(len(subd)-subd.uc_olcek_tam.sum()),
          'uc_olcek_tam_ama_toplam_uyusmuyor_gun':int(subd.uc_olcek_tam.sum()-subd.uc_olcek_toplam_tutarli.sum()),
          'hedef_tam_tutarli_ama_7gun_gecmis_eksik_gun':int(subd.uc_olcek_toplam_tutarli.sum()-n_cd),
          'potansiyel_kurum_hafta':len(sub)*len(valid_week_starts),
          'hedef_7_gun_tam_olmayan_kurum_hafta':int(len(subw)-subw.gelecek_7_gun_tam_tutarli.sum()),
          'hedef_hafta_tam_ama_gecmis_hafta_eksik':int(subw.gelecek_7_gun_tam_tutarli.sum()-n_cw),
          'egitim_asamasi_sonrasi_6_metrik_gun_teknik_mevcut':int(sub.gun_6_metrik_teknik_hesaplanabilir.sum()),
          'egitim_asamasi_sonrasi_6_metrik_hafta_teknik_mevcut':int(sub.hafta_6_metrik_teknik_hesaplanabilir.sum()),
        }
    summary={
      'durum':'ARASTIRMACI_ONAYI_BEKLIYOR',
      'calisma_turu':'salt okunur protokol ve orneklem denetimi, model egitimi yok',
      'kaynak':str(ARCHIVE),'zaman_utc':datetime.now(timezone.utc).isoformat(),
      'zaman_sinirlari':{'egitim':f'[{FIRST.isoformat()},{TRAIN_END.isoformat()})',
                        'dogrulama':f'[{TRAIN_END.isoformat()},{VALID_END.isoformat()})',
                        'test':'KULLANILMADI; 2025-10-09+ onceki tezde gorulmus'},
      'takvim':{'egitim_gun':n_train,'dogrulama_gun':n_days-n_train,
                'egitim_tam_hafta':len(train_week_starts),
                'dogrulama_tam_hafta':len(valid_week_starts)},
      'tum_kurum':len(all_ids),'uc_olcekte_ortak_kurum':len(common_ids),
      'eski_276_kohort':counts(old),
      'ilk_yil_uc_olcek_90_kohort_adayi':counts(three),
      'uc_olcekte_tam_ama_farkli_toplam_gun_egitim':int(c.egitim_ortak_tam_ama_toplam_farki_gun.sum()),
      'uc_olcekte_tam_ama_farkli_toplam_gun_dogrulama':int(c.dogrulama_ortak_tam_ama_toplam_farki_gun.sum()),
      'ozel_notlar':[
        'Kurum secimi yalniz ilk egitim yilina gore adaydir, gelecege gore secim yapilmaz.',
        'Dogrulama hedefleri yalniz hesaplanabilirlik ve gozlem kalitesi icin incelendi.',
        'Uc olcek ayni gercek UTC gunu veya haftasinin toplam n_flows degerini tahmin edecek.',
        'Bir gun ve bir hafta iki AYRI aday ufuktur, sonuclar farkli tablolarla raporlanmali.',
        'Gelecek 24 saat/168 saat/144 ya da 1008 alt adim gercekleri tahmin girdisi OLAMAZ.',
        'MASE paydalari yalnizca egitim doneminin tam ve tutarli cift pencerelerinden hesaplandi.',
        'Hicbir strateji, kurum grubu veya ufuk bu denetimle otomatik secilmedi.'
      ],
      'onay_gereken_kararlar':[
        'Kohort: eski 276, uc olcekte ilk-yil >=%90 veya baska egitim-temelli esik',
        'Kurum ilk-yil tam ortak gun sayisi icin asgari esik',
        'Gunluk ve haftalik tahminin birlikte mi, asamali mi egitilecegi',
        '7 gun eksiksiz gecmis filtresinin maliyeti ve alternatifi',
        'Ortak kurum-gun/hafta filtresi ve MASE referanslari',
        'Gercek test konumu ve gerekirse dis kaynakli yeni test'
      ]}
    (out/'47_03_Karar_Oncesi_Ozet.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    pre=f"""# Deney 47.3 — Kontrol raporu (gercek veri ciktisi)\n\n**Henuz deney protokolu kilitlenmedi. Model egitimi YOK.**\n\n- Tum kurum: {len(all_ids)}; uc olcekte ortak: {len(common_ids)}.\n- Kronolojik egitim: {n_train} gun; dogrulama: {n_days-n_train} gun.\n- Tam takvim haftasi: egitim {len(train_week_starts)}, dogrulama {len(valid_week_starts)}.\n- Onceki kurum kuralina uyan aday: {int(old.sum())}.\n- Uc olcekte ilk-yil en az %90 kapsam: {int(three.sum())}.\n\n## Birbiriyle karistirilmamasi gereken bulgular\nKohort adayligi yalniz egitim verisine gore hesaplandi. Dogrulamada eksik gunlerin\ngosterilmesi, kurumlari gelecekte iyi sonuca gore secme izni vermez.\nModelin basarisi hesaplanmadi; sadece hesaplanabilirligi denetlendi.\n\n## Eski kohort adaylarinda ortak degerlendirme\n{json.dumps(summary['eski_276_kohort'],ensure_ascii=False,indent=2)}\n\n## Uc olcekli yeni adaylarda ortak degerlendirme\n{json.dumps(summary['ilk_yil_uc_olcek_90_kohort_adayi'],ensure_ascii=False,indent=2)}\n\n## Metodolojik tercih\n10dk, 1 saat ve 1 gun modellerinin hedefi farkli ham sayimlar DEGIL; ayni\ngelecek UTC gununun veya tam haftanin toplam n_flows degeridir. 10 dakika\nserilerinde sureksizlikler saklanmaz veya sifira doldurulmaz.\n\n## Kaynaklar\n- Hyndman, R. J. & Athanasopoulos, G. (2021). Forecasting: Principles and Practice, 3rd ed., ch. 5 (time series cross-validation). https://otexts.com/fpp3/\n- Athanasopoulos, G., Hyndman, R. J., Kourentzes, N. & Petropoulos, F. (2017). Forecasting with temporal hierarchies. European Journal of Operational Research 262(1), 60-74. DOI: 10.1016/j.ejor.2017.02.046.\n- Koumar, J., Hynek, K., Jerabek, K. & Siska, P. (2025). CESNET-TimeSeries24: Time Series Dataset for Network Traffic Anomaly Detection and Forecasting. Scientific Data. DOI: 10.1038/s41597-025-04603-x.\n- CESNET TS-Zoo. CESNET-TimeSeries26 dataset documentation. https://cesnet.github.io/cesnet-tszoo/cesnet_timeseries26/\n"""
    (out/'47_03_Otomatik_Bilimsel_On_Rapor.md').write_text(pre,encoding='utf-8')
    print('\n=== ARASTIRMACI ONAYINA SUNULAN SONUCLAR ===')
    print('Onceki kurum kuralina gore:',summary['eski_276_kohort'])
    print('Uc olcekte %90 yil kapsamina gore:',summary['ilk_yil_uc_olcek_90_kohort_adayi'])
    print('Uc olcekte tam ama esit olmayan gun / egitim:',summary['uc_olcekte_tam_ama_farkli_toplam_gun_egitim'])
    print('Uc olcekte tam ama esit olmayan gun / dogrulama:',summary['uc_olcekte_tam_ama_farkli_toplam_gun_dogrulama'])
    print('ESIK DUYARLILIGI / 90% ve >=180 gun alternatifleri:')
    print(sensitivity[sensitivity.esik_ilk_yil_kapsam.isin([.80,.90,.95])].to_string(index=False))
    print('\n47.3 TAMAMLANDI: model egitimi yok, onay bekleniyor.')
    print('Rapor:',out)

if __name__=='__main__':
    main()
