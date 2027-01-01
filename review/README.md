# Reviewer guide

**Input Resolution for Institutional IP Flow Forecasting With Local and Global Models**

[Tables S1–S5 in English](../paper/supplement/CESNET_TNSM_S1_S5_EN.pdf) · [Exact numerical tables](../paper/supplement/) · [Methods and refits](../paper/README.md) · [Data source and changes](../DATA_NOTICE.md)

## Check the reported results

Run from the repository root in a clean CPython 3.12 environment with assertions enabled. The checks use local files. Installation requires the three packages and their dependencies. No account, GPU or traffic download is needed for this step.

```sh
python -m pip install -r requirements.txt
python review/check.py
```

The command first runs the original catalog and paper checks. It then checks the last three rows of Table VIII and every row of Table IX. A successful run prints **PASS**. The **SKIP** for the first row of Table VIII is expected unless daily forecasts are supplied as described below. Run `python workflow.py self-test` for the four core synthetic tests.

| Question | What can be checked locally |
|---|---|
| Which observations were scored? | The archived eligibility flags and masks give 5,248 test institution-weeks, 1,484 validation institution-weeks and 252 common institutions. The flags are supplied inputs. |
| How were the tests grouped? | [S1–S2](../paper/supplement/S1_S2_112.tsv) has 112 rows. The 42 and 14 comparisons for each target share four pairs. Both raw and adjusted p values are checked separately from the 378 primary tests and 358 distinct hypotheses. |
| How do models compare? | [S4](../paper/supplement/S4_macro.csv) gives 37 fixed configurations for two targets. Scores are recalculated from 18,944 model–institution–target records. The original models are not retrained. |
| Did the preferred model change? | Table VIII compares L-Rd and N7. Daily versus weekly rankings reverse at 74 of 256 institutions. Validation versus test rankings reverse at 86 of 252 institutions daily and 128 of 252 weekly. |
| What does the 2:1 loss change? | Table IX is recomputed using twice the underprediction component plus the overprediction component. The weekly components are based on each week's signed sum. The expected daily and weekly mean gaps (L-Rd minus N7) are −26,561.82 and +41,089.66 flows. |
| What is checked for S3 and S5? | Definitions, reference files and seed summaries are available locally. The [daily refits](../paper/README.md#daily-model-refits) test the date exclusion, forecast cap and seven validation choices. |

For Table IX, 10,000 paired bootstrap draws resample 256 institutions with seed 47. Two-sided Wilcoxon signed-rank tests use one Holm adjustment across the two targets. Both bootstrap intervals for the **mean** gap include zero. The signed-rank tests address a different question. Numbers printed in the manuscript are used only as comparison targets in the added checks.

## Check all four transition rows with the public daily input

Obtain the uncompressed daily institutional HDF5 specified in [the input instructions](../paper/README.md#daily-model-refits). Use a fresh output directory. This step does not require the separate archive of recorded predictions.

```sh
python -m pip install -r paper/requirements.txt
python paper/run.py iv-e --daily "../CESNET-TimeSeries26-institutions-1_day.h5" --out work/event01
python review/check.py --event work/event01
```

The IV-E command refits daily models under the specified scenarios. The reviewer check uses only the original, unmasked scenario on the historical test dates. It checks the loss components against the saved institutional scores and all 5,248 institution-weeks against the test mask. The first row of Table VIII has 1,996, 683, 530 and 2,039 observations in RR, RN, NR and NN order.

If the matching prediction archive is already available, [replay it](../README.md#quick-start) and use `python review/check.py --replay work/run01` instead. This separate replay covers 24 benchmark tables. The additional archived data are not part of this repository.

## Reproduction boundaries

- The historical test period had already been inspected. This is a retrospective evaluation.
- Daily HDF5 input alone cannot reconstruct the three-resolution eligibility flags from raw telemetry. IV-E and IV-F reuse the archived masks.
- The 116 catalog entries include earlier investigations, helpers and superseded scripts. The [historical notes](../docs/KILAVUZ.md) identify a missing corrected script from an earlier hourly experiment. It is independent of the paper checks. Avoid running the catalog in bulk.
- To regenerate the PDFs and figures, follow the [rendering instructions](../paper/README.md#scope-and-outputs). Liberation Sans is required for rendering only.
- Record the Git commit, Python version, command and input version with any discrepancy. Keep generated workspaces outside version control.
