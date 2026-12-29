"""NSMO May 2026 public-use research adapter; aggregate outputs only.

Requires the owner's lawfully obtained official CSV. No automatic gate bypass,
network access, model persistence or individual predictions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .benchmark import run

RELEASE = "FHFA/CFPB NSMO PUF, 2026-05-27"
ROWS = 62359
END = pd.Period("2025-09", freq="M")
V_START, T_START = "2019-01", "2022-01"
DATES = [d for d in pd.period_range("2013-03", str(END), freq="M") if d.month in (3,6,9,12)]
PERF = {d: f"perf_status_{d.month:02}{d.year%100:02}" for d in DATES}
EVENT = set("3456789")
OBSERVED_NO_EVENT = {"C","1","2"}
MISSING_OR_CENSORED = set("ABKMPQS") | {""}
GROUPS = {
    "respondent_sex": ("x75r", {"1":"Male","2":"Female"}),
    "respondent_ethnicity": ("x77r", {"1":"Hispanic or Latino","2":"Not Hispanic or Latino"}),
    "respondent_race": ("x78r", {"1":"White only","2":"Black or African American only","3":"Asian only","4":"All other races (including multiracial)"})
}
FEATURE_SOURCE = ["ltv","dti","term","rate_spread","pmms"]
BASE = ["nsmoid","open_year","open_month",*FEATURE_SOURCE,"borrower_r",*[v[0] for v in GROUPS.values()]]
REQUIRED = BASE + list(PERF.values())

def normalize_headers(data):
    cols = [str(c).strip().lower() for c in data.columns]
    if len(cols) != len(set(cols)):
        raise ValueError("Duplicate headers after normalization")
    out = data.copy()
    out.columns = cols
    return out

def window_values(month, statuses):
    quarters = [d for d in DATES if month < d <= month+12]
    if len(quarters) != 4:
        raise ValueError("Unexpected observation window")
    return [str(statuses[PERF[d]]).strip().upper() for d in quarters]

def label_window(month, statuses):
    """Exactly four quarter-end snapshots after origination month, <=12 months.
    Observed event is positive even if another snapshot is missing; negative
    requires all four observations non-event. No inference from closure.
    """
    if month + 12 > END:
        return None, "immature"
    values = window_values(month, statuses)
    unknown = set(values) - EVENT - OBSERVED_NO_EVENT - MISSING_OR_CENSORED
    if unknown:
        raise ValueError("Unrecognized performance status: check release schema")
    if any(v in EVENT for v in values):
        return 1, "observed_event"
    if all(v in OBSERVED_NO_EVENT for v in values):
        return 0, "observed_negative"
    return None, "censored_or_missing"

def adapt(data, *, strict_release=True):
    data = normalize_headers(data)
    if set(REQUIRED)-set(data):
        raise ValueError("Required codebook columns absent: " + str(sorted(set(REQUIRED)-set(data))))
    numid = pd.to_numeric(data.nsmoid, errors="raise")
    if numid.isna().any() or numid.duplicated().any() or (numid%1!=0).any():
        raise ValueError("Missing, invalid or duplicate official IDs")
    if strict_release and (len(data)!=ROWS or set(numid)!=set(range(700001,762360))):
        raise ValueError("Expected exact May 2026 release row count and ID range")
    y = pd.to_numeric(data.open_year, errors="raise")
    m = pd.to_numeric(data.open_month, errors="raise")
    if not (y.between(2013,2024)&m.between(1,12)&(y%1==0)&(m%1==0)).all():
        raise ValueError("Invalid origination date")
    month = pd.PeriodIndex.from_fields(year=y.astype(int),month=m.astype(int),freq="M")
    for c in FEATURE_SOURCE:
        data[c] = pd.to_numeric(data[c], errors="raise")
    domain = (data.ltv.between(2,125)&data.dti.between(1,100)&data.term.between(1,40)&
              (data.term%1==0)&data.rate_spread.between(-4.52,18.08)&data.pmms.between(2.1,8.32)&
              (data.rate_spread+data.pmms).between(0,40))
    statuses = data[list(PERF.values())].fillna("").to_dict("records")
    labels, reasons = zip(*(label_window(d,s) for d,s in zip(month,statuses)))
    target = pd.Series(labels,index=data.index,dtype="Float64")
    take = target.notna()&domain
    frame = pd.DataFrame({"loan_id":numid.astype(str), "origination_month":month.astype(str),
                          "default_12m":target,"loan_to_value":data.ltv,
                          "debt_to_income":data.dti,"loan_term_months":data.term*12,
                          "interest_rate":data.rate_spread+data.pmms})
    # Treat reported borrower-respondent characteristics as audit-only.
    respondent_is_borrower = pd.to_numeric(data.borrower_r,errors="raise").eq(1)
    for name,(col,mapping) in GROUPS.items():
        codes = data[col].astype(str).str.strip()
        frame[name] = codes.map(mapping).where(respondent_is_borrower,"unknown").fillna("unknown")
    flow = {"source_rows":len(data),"label_status":{str(k):int(v) for k,v in pd.Series(reasons).value_counts().items()},
            "invalid_or_subyear_feature_rows":int((~domain).sum()),"retained_rows":int(take.sum()),
            "excluded_labeled_feature_rows":int((target.notna()&~domain).sum())}
    # Post-benchmark descriptive sensitivity; no refitting or threshold tuning.
    mature = pd.Series([r != "immature" for r in reasons], index=data.index)
    full_observed = pd.Series([all(v in EVENT | OBSERVED_NO_EVENT
                                  for v in window_values(d, st)) if ok else False
                               for d, st, ok in zip(month,statuses,mature)], index=data.index)
    strict = take & full_observed
    flow["complete_four_snapshot_sensitivity"] = {
        "n": int(strict.sum()), "events": int(target.loc[strict].sum()),
        "prevalence": float(target.loc[strict].mean()) if strict.any() else None}
    # Coverage is measured among mature test-period source records, before exclusion.
    test_eligible = mature & (month >= pd.Period(T_START, freq="M"))
    flow["test_source_coverage"] = {
        "mature_source_records": int(test_eligible.sum()),
        "retained_records": int((test_eligible & take).sum()),
        "by_audit_dimension": {}}
    for name in GROUPS:
        summary = {}
        for g in sorted(frame.loc[test_eligible,name].unique()):
            mask = test_eligible & frame[name].eq(g)
            n, retained = int(mask.sum()), int((mask & take).sum())
            summary[g] = ({"n": n, "retained": retained, "retention_rate": retained/n}
                           if g != "unknown" and n >= 50 and min(retained,n-retained)>=10
                           else {"status":"suppressed"})
        flow["test_source_coverage"]["by_audit_dimension"][name] = summary
    frame = frame.loc[take].copy()
    frame.default_12m = frame.default_12m.astype(int)
    return frame,flow

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",required=True,type=Path)
    p.add_argument("--output",type=Path,default=Path("results/nsmo_metrics.json"))
    p.add_argument("--confirm-source-authorized",action="store_true",required=True,
                   help="Confirm official CSV lawfully obtained after reviewing publisher terms")
    a=p.parse_args()
    sha=hashlib.sha256(a.csv.read_bytes()).hexdigest()
    # Read only required fields, fail closed if schema differs.
    d=pd.read_csv(a.csv,dtype=str,usecols=lambda c:c.strip().lower() in REQUIRED)
    frame,flow=adapt(d)
    res=run(frame,V_START,T_START,"audited_research_data",audit_fields=list(GROUPS))
    res.update(release=RELEASE,sha256=sha,cohort_flow=flow,
               outcome="90+ days past due or listed adverse status at any of four quarter-end snapshots after origination month, within 12 months")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(res,indent=2,sort_keys=True)+"\n",encoding="utf8")
    print("Aggregate-only NSMO benchmark written. No operational inference.")
if __name__=="__main__": main()
