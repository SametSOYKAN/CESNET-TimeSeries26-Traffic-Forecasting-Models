# Verification record

[Repository](../README.md) · [Review order](SIRA.md)

## What was verified

- Python syntax and SHA-256 for 116 source files. The catalog contains 106 sources and helpers, eight historical artifacts and two replication scripts.
- 159 directly stored Python files plus 73 Python members across four project ZIPs. There were 117 unique byte sequences. The two 47.07A variants differed by one trailing line feed. The repository uses the copy matching the R1 manifest. The project notebook contributes 133 code cells, counted separately.
- 45 original script digests and the three replay files match the archived manifest. The recorded data are checked on replay. The local utility reads only the 24 named data members from an external ZIP.
- The CPU replay using R1 inputs produced 24 CSVs byte-for-byte identical to the reference tables. The benchmark contains 37 configurations, 256 institutions and 5,248 institution–weeks. The command also checks file hashes after normalizing CRLF to LF for portability.
- The 17 embedded synthetic tests passed. Four core checks cover the mask utility, 06A, 06D and 06E. The extended set also covers 04M, 04N, four 05I checks, 05J, 05K, 06B, 06C, 07A and both 07B variants.
- Neither raw-data mask reconstruction across all institutions nor full CPU or GPU model training was rerun. This verification establishes consistency of recorded results with the archived scoring code. Historical training depends on separate data, checkpoints and specific environments.

## Local environment

The CPU checks used CPython 3.12.16, NumPy 2.3.5, pandas 2.2.3 and SciPy 1.17.0. The extended checks also used PyTorch 2.8.0+cpu, scikit-learn 1.8.0, statsmodels 0.14.6 and the packages pinned in `requirements-extra.txt`. These are test dependencies. Follow each frozen source manifest for historical training.

```sh
python workflow.py check
python -m pip install -r requirements.txt
python workflow.py self-test
```

For the optional extended run, use a compatible CPU environment. The following installation example uses the Linux CPU wheel index.

```sh
python -m pip install -r requirements-extra.txt
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python workflow.py self-test --extended
```

The self-tests use a temporary flat directory and invoke only scripts with a verified `--self-test` entry point. Run with normal Python assertions enabled. Keep result files outside version control.
