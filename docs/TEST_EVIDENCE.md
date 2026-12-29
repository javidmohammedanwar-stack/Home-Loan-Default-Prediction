# Verification evidence — 29 December 2026

- Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0.
- 20 local unit tests passed. See results/local_tests.txt (synthetic fixtures only).
- Two independent real-data processes produced byte-identical aggregate JSON using the same original CSV, pinned direct dependencies and single-thread BLAS/OpenMP settings. Two synthetic CLI runs also matched. This is same-environment reproducibility, not proof of cross-platform identity. GitHub Actions is configured for push and pull request; see the repository Actions tab for current CI status.
- The uploaded CSV ZIP has SHA-256 d0c745be0284d1660b7973e31a6255a170dcd6ed8a26742c5d3720aafd284684. Extracted CSV SHA-256 fc3a4038510c921bfdae53aeb3960767e331c38276c9bd226b0d8a0375e96cab. Release row count, unique sequential ID range and required fields match. Hashes are locally computed, not upstream signatures.
- 62,359 source rows; 15,945 retained after observation and feature rules, 2,740 purged before validation/test. Train: 7,446 (40 events); validation: 2,627 (9 events); held out: 3,132 (28 events). No test model/threshold selection.
- A more restrictive four-complete-snapshot definition retains 15,894 rows with 34 events (0.21%), vs 85 observed events among 15,946 labeled rows before the single feature exclusion (0.53%) in the primary analysis. The conclusions are highly dependent on observation rules; do not reinterpret missing performance as repayment.
- Test source coverage was 3,132 / 10,783 mature records (29.0%); eligible demographic group coverage ranged from 27.7% to 31.4% across race categories. This shows selection, not fairness.
- Female and male respondent recall was 64.3% each, but 95% Wilson intervals are roughly 38.8–83.7%; FPR was 47.1% and 43.3%, respectively (3.72 percentage point gap). Ethnicity and race comparisons are not assessable because only one group in each dimension cleared prespecified support thresholds. No causal or legal conclusions.
- Model performance is weak: 1,399 false positives for 18 observed true positives, on this selected cohort. Not suitable for operational lending.
- Authoring scope: original AI-assisted implementation; no DataMites material consulted. The owner confirmed authority to license the independently implemented code under MIT on 29 December 2026. Never publish raw data, model artifacts, row-level results, private review or unapproved code.

Reproduction commands (set corresponding environment variables on Windows):
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m src.nsmo --csv /local/nsmo_v70_1324_puf.csv --confirm-source-authorized --output /tmp/first.json
python -m src.nsmo --csv /local/nsmo_v70_1324_puf.csv --confirm-source-authorized --output /tmp/second.json
cmp /tmp/first.json /tmp/second.json
```
