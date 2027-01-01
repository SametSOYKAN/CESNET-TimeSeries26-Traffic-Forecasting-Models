# CESNET-TimeSeries26 | Institutional IP flow forecasting

[**Türkçe**](README_TR.md) · [116 scripts in review order](docs/SIRA.md) · [CSV index](docs/SIRA.csv) · [Notebook crosswalk](docs/COLAB.md) · [Verification](docs/CHECKS.md) · [PDF guide](docs/GitHub_Kod_Sirasi.pdf)

This repository organizes the research code for seven-day institutional IP flow forecasts. The main study compares 10-minute, hourly and daily inputs on common institution–week pairs. Weekly forecasts sum the seven daily forecasts. The historical test period had already been examined. Results are retrospective.

## Start here for peer review

**[Reviewer guide](review/README.md)** · [English supplementary tables](paper/supplement/CESNET_TNSM_S1_S5_EN.pdf) · [Data attribution](DATA_NOTICE.md)

From the repository root, use CPython 3.12 in a clean virtual environment.

```sh
python -m pip install -r requirements.txt
python review/check.py
```

This checks the included tables and statistics without raw data or a GPU. The institution-week row of Table VIII requires daily forecasts. The guide explains how to verify it with the public daily input. The original source catalog, numerical results and study license are unchanged. The reviewer check is a separate utility.

**Start with the question you want to answer.**

- To reproduce the archived benchmark tables on CPU, use `replay` below. It needs the matching forecast data and performs no training.
- To inspect model development, start at **049**. The main historical evaluation follows **106 → 108 → 109 → 110 → 111**. Additional models and matched controls are separate.
- To trace the earlier hourly thesis study, read **001–048**. Its missing corrected stage 39 is documented [here](docs/KILAVUZ.md). This branch is independent of the CPU replay.

## Verify the paper

[Tables S1–S5](paper/supplement/CESNET_TNSM_S1_S5_EN.pdf) · [Turkish supplement](paper/supplement/CESNET_TNSM_S1_S5_TR.pdf) · [IV-E](paper/iv_e/) · [IV-F](paper/iv_f/) · [Instructions](paper/README.md) · [Software license](LICENSE)

The original 116 scripts keep their catalog numbers. The additional paper analyses are in `paper/`. Start with `python paper/run.py check`. With `requirements.txt` installed, `python paper/run.py verify` checks results without raw traffic data.

## Quick start

Use Python 3.12. The first two commands need only the standard library.

```sh
python workflow.py check
python workflow.py list --phase 10
```

In a virtual environment, install the three pinned packages and run four synthetic checks.

```sh
python -m pip install -r requirements.txt
python workflow.py self-test
```

For authorized holders of the matching replication archive, replace the input path as needed. A new output directory is required for every run.

```sh
python workflow.py replay --input "../Soykan_Ersoz_TNSM_R1.zip" --out work/run01
```

The command takes a ZIP, its extracted replication directory or the `data` directory. It reads 24 checksummed data files, restores 45 original scripts from the repository, and runs the repository's own `reproduce.py`. It checks 24 CSV tables in `work/run01/results` against the archived reference hashes. A mismatch may reflect platform-specific formatting or numerical differences and must be inspected. The replay covers the archived benchmark, including the two exploratory test families. Subsequent manuscript additions outside that benchmark require their own inputs.

## Repository map

| Phase | Index | Topic | Scripts |
|---|---|---|---:|
| 01 | 001–024 | [Data quality and calendar](src/01_data/) | 24 |
| 02 | 025–038 | [Hourly thesis experiments](src/02_hourly/) | 14 |
| 03 | 039–048 | [Source and correction audits](src/03_audits/) | 10 |
| 04 | 049–056 | [Three resolutions, common mask and Ridge](src/04_panel/) | 8 |
| 05 | 057–065 | [Global training design and pilots](src/05_design/) | 9 |
| 06 | 066–076 | [Local models and error analysis](src/06_local/) | 11 |
| 07 | 077–088 | [Global models and shared training schedule](src/07_global/) | 12 |
| 08 | 089–094 | [Strategy, seeds and validation](src/08_strategy/) | 6 |
| 09 | 095–104 | [Pre-test audit and frozen protocol](src/09_protocol/) | 10 |
| 10 | 105–111 | [Historical test and temporal comparison](src/10_historical/) | 7 |
| 11 | 112–114 | [Exploratory models and cost](src/11_extensions/) | 3 |
| 12 | 115–116 | [Replay from recorded predictions](replication/) | 2 |

The numbers above include eight [archived files](archive/README.md). There are 106 files in `src/` and two in `replication/`. Original names are preserved to keep cross-script calls and protocol hashes valid. The extensionless 47.03G source is stored with a `.py` suffix. The additional `workflow.py` utility is outside the 116 research scripts.

## Historical execution

Original Colab scripts depend on specific paths, dataset versions, timestamped outputs, frozen manifests, and in some cases GPU checkpoints. They are indexed for review. Do not run them in bulk. `python workflow.py prepare --out work/colab01` makes a separate flat copy of the active and supporting files for manual inspection. It neither mounts Drive nor starts experiments. See [execution notes](docs/KILAVUZ.md) for exceptions, resume points and locked stages.

Full traffic files, prediction archives, fitted weights and notebook outputs are excluded. A 15-day extract and derived summaries are described in the [data notice](DATA_NOTICE.md). Original experimental scripts retain their original bytes.

## Software license

The [license](LICENSE) permits free noncommercial use, modification and sharing of the original code under its terms. Commercial use requires a separate written license signed in advance by **both Samet Soykan and Filiz Ersöz**. Other necessary permissions are unaffected. The code license excludes the CESNET dataset, third-party materials and scientific publications.
