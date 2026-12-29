# Home Loan Default Prediction
### A historical mortgage serious-delinquency research benchmark

Independent, AI-assisted educational portfolio project using the FHFA/CFPB National Survey of Mortgage Originations (NSMO). The title reflects the portfolio topic; the measured outcome is a **proxy**, not contractual default. This is not an underwriting tool, individual credit score or deployment-ready system.

![Aggregate held-out benchmark comparison](docs/benchmark.png)

## Business question

How much signal do four origination loan attributes provide for a serious adverse mortgage performance event in the following year? How do incomplete observation, rare outcomes and subgroup uncertainty constrain interpretation?

## Findings

On 3,132 held-out mortgages, 28 had an observed adverse event (0.89%). Logistic regression, selected on validation average precision, achieved **ROC-AUC 0.644 and AP 0.01645**, against 0.500 and 0.00894 for a constant-prior baseline. At the validation-selected research threshold, recall was 64.3%, precision 1.27%, and false-positive rate 45.1%. These are weak results for practical classification; no lending deployment is justified. The small number of events, censoring, survey nonresponse, temporal shift and unweighted analysis preclude population estimates and fairness certification.

## Data and rights

- [Official NSMO source, May 27, 2026](https://www.fhfa.gov/data/nsmo) — 62,359 mortgages originated 2013–2024; quarterly performance through Q3 2025.
- [Download portal](https://www.fhfa.gov/data/nsmo/puf) — review publisher terms and monitoring notice before acquisition/use.
- [Federal data catalog (CC0 1.0)](https://catalog.data.gov/dataset/national-survey-of-mortgage-originations-public-use-datafile)
- [Official codebook](https://www.fhfa.gov/document/d/nsmo/nsmo-appendix-c-v70.pdf) | [Technical report](https://www.fhfa.gov/document/d/nsmo/nsmo-technical-report-v70.pdf)

This product uses FHFA data but is neither endorsed nor certified by FHFA.

Raw data, record IDs, fitted models and individual predictions are not distributed. The code license concerns original code only, not external datasets. DataMites material was not used.

## Architecture

```mermaid
flowchart LR
 A[Official CSV acquired locally] --> B[Release and schema validation]
 B --> C[12-month proxy event and censoring]
 C --> D[Chronological split with purge gaps]
 D --> E[Prior, logistic, histogram boosting]
 E --> F[Validation-only selection]
 F --> G[Held-out aggregate evaluation]
 G --> H[Descriptive subgroup audit]
```

Python, pandas, NumPy, scikit-learn; standard-library unittest and GitHub Actions for synthetic regression checks. Model inputs: loan-to-value, debt-to-income, reported loan term and reconstructed interest rate. Respondent demographics are used only in separate aggregate evaluation, not as predictors. See [methodology](docs/METHODOLOGY.md), [results](results/nsmo_metrics.json), and [test evidence](docs/TEST_EVIDENCE.md).

## Reproduce locally

Python 3.12. No accounts, paid services, secrets or raw data in this repository.
```sh
python -m venv .venv
# Activate the virtual environment for your OS.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.benchmark --synthetic
# Only after acquiring the official CSV and accepting publisher terms:
python -m src.nsmo --csv /path/to/nsmo_v70_1324_puf.csv --confirm-source-authorized
```
Extract the official ZIP before running. The adapter validates the release row count, ID range and required fields, records a local SHA-256 fingerprint, and writes only aggregate JSON. Synthetic tests do not validate source rights or real outcomes. Exact source fingerprint and run commands appear in the results/evidence. Hardware/library differences may affect exact floating-point reproduction.

## Learning outcomes & future improvements

- Document rare outcomes with AP, ROC-AUC and error counts rather than inflated accuracy.
- Prevent future-performance leakage and separate model selection from temporal evaluation.
- Distinguish missing/censored records from observed non-events.
- Examine sampling-weight methods, observation coverage, alternative outcome definitions and uncertainty with a larger independently verified dataset before making stronger research claims.
- Use protected characteristics exclusively for aggregate retrospective evaluation; exclusion from predictors is not a fairness guarantee.

No project output may be used to make real lending decisions.
