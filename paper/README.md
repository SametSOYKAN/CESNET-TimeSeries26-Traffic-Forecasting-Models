# CESNET-TimeSeries26 · Paper materials

[English tables S1–S5](supplement/CESNET_TNSM_S1_S5_EN.pdf) · [Türkçe kılavuz](README_TR.md) · [Ek Tablolar S1–S5](supplement/CESNET_TNSM_S1_S5_TR.pdf) · [Numerical files](supplement/) · [Software terms](../LICENSE)

Samet Soykan and Filiz Ersöz

**Input Resolution for Institutional IP Flow Forecasting With Local and Global Models**

The 116 historical scripts retain their original order in the [main catalog](../docs/SIRA.md). The 19 Python files here implement or check the supplementary analyses and render the tables and figures. This directory uses the original institution-level metrics and fixed eligibility masks. The daily refits are retrospective sensitivity checks. The historical test had already been examined.

## Reproduce one result

Run all commands from the repository root, using CPython 3.12 without `-O`. Use an empty environment for the pinned dependencies. No command uploads files or downloads traffic.

| Goal | Command or file |
|---|---|
| Check file integrity and Holm correction with the standard library | `python paper/run.py check` |
| Recompute paired tests, profiles and aggregate scores without training | Install `python -m pip install -r requirements.txt`, then `python paper/run.py verify` |
| Identify each model pair in Appendix Table X | [112 rows](supplement/S1_S2_112.tsv), A01–A42 and B01–B14 per target |
| Check the four institution 26 cap and refit scenarios | [S3 results](supplement/S3_cap.tsv) and [IV-E code](iv_e/) |
| Review the fixed 37 configurations | [S4 results](supplement/S4_macro.csv), two targets per configuration |
| Inspect the seven-model grid and decisions | [Plan](iv_f/plan.json), [selection](supplement/S5_selection.json), [validation](supplement/S5_validation.csv), [test](supplement/S5_test.csv), [checkpoints](supplement/S5_checkpoints.csv) |

For S1–S2, `GUN` is daily and `HAFTA` weekly. The comparison is code B minus code A. Four model pairs occur in both families. There are 52 distinct pairs per target. Holm adjustment is applied within each target and family. The 378 primary tests and the sensitivity check on 358 unique hypotheses are separate. The [table dictionary](supplement/README.txt) describes the columns.

The verification scripts use 18,944 model–institution–target scores and archived eligibility indicators. They verify the MAE, RMSE, SMAPE, WAPE, MASE, R², error components, ranks and sample counts in S4, raw Wilcoxon tests and Holm adjustments, 10,000 paired bootstrap draws for the primary family, and the rank comparisons. S5 validation and test means are checked from saved seed scores. For S3 and the neural refits, use the instructions below.

## Daily-model refits

Obtain the **institutions, 1 day, main collection** file from J. Koumar, K. Hynek, K. Jeřábek and P. Šiška, [CESNET-TimeSeries26, Zenodo](https://doi.org/10.5281/zenodo.21945629). Extract the HDF5 file. Adjust the quoted path below. A new output location is required for each run.

```sh
python -m pip install -r paper/requirements.txt
python paper/run.py iv-e --daily "../CESNET-TimeSeries26-institutions-1_day.h5" --out work/event01
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python paper/run.py iv-f --daily "../CESNET-TimeSeries26-institutions-1_day.h5" --out work/search01
```

Expected SHA-256 of the uncompressed file is `6afa394d749e1efdd8d4f257b2f6260698e5cce09994f73fd7293d01da114c4c`. The loader validates 996 UTC dates, preserves missing values, and uses the original 269 training IDs, masks and sampling order. It does not reconstruct subdaily eligibility from daily data. The raw dataset, full historical forecast files, trained weights and cloud credentials are excluded.

**IV-E.** The event window covers May 21 through June 4, 2024, inclusive. The original date axis is retained. The affected targets and lags are removed from training. L-Rd, L-Hd and G-Rd are refitted. N7 is unchanged. Use `Test` and `masked` for the 15-day comparison. The `padded` rows include one extra day. The date coincidence does not establish causality. For the additional comparison against stored daily predictions, holders of the matching replication archive can supply `--archive "../CESNET_Replication/date_exclusion/inputs/archive.tsv.gz"`. When omitted, only this additional comparison is skipped.

**IV-F.** Training ends after day 631. The next 100 days are used to select one setting per model by daily validation MAE, averaged over five seeds for the four networks. The choices are saved before the 265-day historical test and reused for the weekly target. The learning-rate comparison uses eight epochs. The epoch 4 versus 8 check uses 0.001 only. No adaptive early stopping is evaluated. The three selected L2 settings reach the upper grid boundary of 10. CPU refits and the original L4 runs are distinct.

## Scope and outputs

- [IV-E profile comparison](inputs/profile_comparison.csv) uses the same 18 main-panel models in both periods, with 255 eligible validation institutions and 256 eligible test institutions. The two training flags overlap. Each flag and its complement are reported separately. The common-252 analysis has a different population. The check uses validation MAEs from stage 47.05E, training flags from 47.05F, and archived test scores. See [the verification record](VERIFICATION.md).
- `python -m pip install -r paper/requirements-render.txt` followed by `python paper/run.py render --out work/plots01` rebuilds the seven-page English supplement and the five-page Turkish supplement and all nine figures per language from saved results. Point `LIBERATION_SANS_DIR` to the directory with LiberationSans-Regular.ttf and LiberationSans-Bold.ttf if needed.
- The original [workflow](../README.md) retains the optional 24-table replay. It requires the matching archived predictions. This is independent of the daily refits. The 37 original models are not retrained by these commands.
- [LICENSE](../LICENSE) covers the original research code. Noncommercial use is free under its terms. Commercial use requires a separate prior written license signed by **both Samet Soykan and Filiz Ersöz**, subject to any other necessary permissions. The software license excludes the source dataset, third-party materials, paper, figures and supplementary tables.
