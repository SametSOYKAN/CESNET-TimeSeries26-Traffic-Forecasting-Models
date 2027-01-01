# Verification record · Doğrulama kaydı

[English](README.md) · [Türkçe](README_TR.md) · [Noncommercial software terms](../LICENSE)

## Checks performed

The CPU reference environment used Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, h5py 3.16.0, and PyTorch 2.8.0+cpu. The original fixed benchmark was rescored from stored predictions. All 24 benchmark result tables matched after line-ending normalization. Only the two retrospective daily-input experiments described below were refitted.

| Source | Check | Reference outcome |
|---|---|---|
| Historical sources | Catalog order, syntax and SHA-256 | 116 source files unchanged |
| Eligibility | Candidate conditions, masks, cross-period overlap | 9,953 candidates, 5,248 test and 1,484 validation institution-weeks, 252 common institutions |
| S1 and S2 | Two-sided paired Wilcoxon from institution MAE, separate Holm per target and family | 112 rows, four shared pairs and 52 unique pairs per target |
| S3 and Fig. 9 | Daily HDF5 read, 15-day exclusion and boundary sensitivity, cap-only and refit cases | Four S3 files matched. Original maximum forecast 145,537,800.54 below 2,567,334,965. 161 days checked |
| S4 | Means across institutions and defined metric counts | 37 configurations × 2 targets |
| S5 | Daily validation choice, historical evaluation, separate epoch comparison | 25 validation rows including four checkpoint rows, 12 test rows and four checkpoint comparisons. Seven model settings matched |
| Primary inference | Paired bootstrap, signed ranks, Holm, Friedman and Nemenyi | 329/378 decision agreements, 78/358 cross-period reversals |
| Rendering | Supplement regeneration and figure comparison | 7 English and 5 Turkish pages rebuilt. All 224 raw and adjusted p values in the English PDF matched the table. Nine figures per language matched the archive |

The optional comparison against the separate forecast archive matched 10,388 validation and 36,736 test institution-days for the available fields, within an absolute tolerance of 0.000001 flows. Without this external archive the daily refit command reports the skipped extra comparison. The 24-table replay and the optional per-day comparison require their own archived inputs. Recomputing the original eligibility mask from all three raw time resolutions is a different task.

## IV-E · Model and cohort boundaries

The validation file is the main panel of stage 47.05E. The two profile flags are from stage 47.05F. The historical scores are grouped by institution before computing the mean. The validation scores agree with the saved period table for all 252 common institutions. The test and validation masks are used separately for this descriptive breakdown. The flags overlap and the eligible institutions can change.

| Training group | Validation n | Test n | Daily, validation → test | Weekly, validation → test |
|---|---:|---:|---|---|
| Missing days ≥ 5% | 20 | 22 | L-Hh → G-L1 | L-Hh → G-L1 |
| CV ≥ 1 | 16 | 15 | L-Hh → G-Gd | L-Hh → L-Hh |

The candidate set is held fixed at 18 configurations. L-Hh is local hourly HGB, G-L1 is daily global recursive LSTM and G-Gd is daily global MIMO7 GRU. These are descriptive macro MAE rankings. See [all profile rows](inputs/profile_comparison.csv). The CV ≥ 1 weekly result is specific to this panel. Adding exploratory models changes the comparison.

## Türkçe

116 ana betiğin içeriği korunmuştur. 37 yapılandırmanın arşivlenmiş tahminleri yeniden puanlanmış, 24 çıktı tablosunun tamamı doğrulanmıştır. Günlük girdili IV-E ve IV-F duyarlılık deneyleri ayrıca CPU üzerinde yeniden çalıştırılmıştır. Üç çözünürlüğün ham dosyalarından ortak maskenin baştan üretimi bu kontrolün dışındadır.

IV-E tablosunda her iki dönemde aynı 18 model kullanılmıştır. Eksik gün oranı en az %5 olan grupta iki hedefte de en düşük makro MAE doğrulamada L-Hh, testte G-L1 ile elde edilmiştir. CV ≥ 1 grubunda günlükte L-Hh’den G-Gd’ye geçilmiş, haftalıkta iki dönemde de L-Hh ilk sırada kalmıştır. Bu sıralamalar betimseldir. 37 yapılandırmanın tamamı için geçerli değildir. Gruplar örtüşebilir.

The [software license](../LICENSE) covers only the original code. The underlying dataset is credited on the [data record](https://doi.org/10.5281/zenodo.21945629). The supplement reports selected derived measurements, metrics and study results. No dataset license is granted by this repository.
