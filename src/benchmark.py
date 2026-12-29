"""Historical, aggregate-only evaluation. Synthetic mode is explicitly labeled."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             confusion_matrix, precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATURES = ["loan_to_value", "debt_to_income", "loan_term_months", "interest_rate"]
REQUIRED = ["loan_id", "origination_month", "default_12m", *FEATURES]
# Optional auditor-provided, self-reported attributes: never model inputs.
AUDIT_FIELDS = ["audit_group"]
MIN_GROUP = 50
MIN_CLASS = 10

def validate(data):
    missing = set(REQUIRED) - set(data.columns)
    if missing:
        raise ValueError(f"Missing fields: {sorted(missing)}")
    if data.loan_id.isna().any() or data.loan_id.duplicated().any():
        raise ValueError("Missing or duplicate loan IDs")
    data = data.copy()
    data["origination_month"] = pd.PeriodIndex(data.origination_month, freq="M")
    if data.origination_month.isna().any():
        raise ValueError("Missing origination dates")
    if not data.default_12m.isin([0, 1]).all():
        raise ValueError("Target must be binary after the documented event-observation rule")
    for name in FEATURES:
        data[name] = pd.to_numeric(data[name], errors="raise")
        if not np.isfinite(data[name]).all():
            raise ValueError(f"Missing/nonfinite feature {name}")
    for name, low, high in [("loan_to_value", 0, 300), ("debt_to_income", 0, 100),
                            ("loan_term_months", 1, 600), ("interest_rate", 0, 40)]:
        if not data[name].between(low, high).all():
            raise ValueError(f"Out-of-range feature {name}; audit units")
    return data.sort_values(["origination_month", "loan_id"]).reset_index(drop=True)

def split(data, validation_start, test_start):
    """Purge 12 months before each boundary so labels mature before next period."""
    v, t = pd.Period(validation_start, freq="M"), pd.Period(test_start, freq="M")
    if t <= v + 12:
        raise ValueError("Validation/test boundaries need >12 months separation")
    m = data.origination_month
    train = data[m < v - 12]
    val = data[(m >= v) & (m < t - 12)]
    test = data[m >= t]
    for frame in [train, val, test]:
        if len(frame) < 50 or frame.default_12m.nunique() != 2:
            raise ValueError("Each partition needs >=50 loans and both outcomes")
    return train, val, test

def metrics(y, p, threshold):
    pred = np.asarray(p) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {"n": int(len(y)), "prevalence": float(np.mean(y)),
            "average_precision": float(average_precision_score(y,p)),
            "roc_auc": float(roc_auc_score(y,p)), "brier": float(brier_score_loss(y,p)),
            "precision": float(precision_score(y,pred,zero_division=0)),
            "recall": float(recall_score(y,pred,zero_division=0)),
            "false_positive_rate": float(fp/(fp+tn)),
            "confusion": {"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}}

def choose_threshold(y, p):
    # Prespecified research objective: maximize balanced accuracy on validation ONLY.
    scores = []
    for t in np.unique(np.r_[0.001, np.quantile(p, np.linspace(0,1,101)), np.linspace(0.01,0.99,99)]):
        m = metrics(y,p,float(t))
        scores.append(((m["recall"]+1-m["false_positive_rate"])/2, -float(t)))
    return -max(scores)[1]

def wilson(k,n,z=1.959963984540054):
    if n==0: return None
    p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(max(0,center-half)),float(min(1,center+half))]

def subgroup_audit(frame, probabilities, threshold, field="audit_group"):
    if field not in frame:
        return {"status":"not_assessable", "reason":"No verified demographic metadata"}
    groups = frame[field].fillna("unknown").astype(str).to_numpy()
    y = frame.default_12m.to_numpy()
    p = np.asarray(probabilities)
    result = {}
    for g in sorted(set(groups)):
        mask = groups == g
        counts = np.bincount(y[mask].astype(int), minlength=2)
        if g.lower() == "unknown" or mask.sum() < MIN_GROUP or min(counts) < MIN_CLASS:
            result[g] = {"status":"suppressed"}  # no small group counts or metrics
        else:
            result[g] = metrics(y[mask],p[mask],threshold)
            conf = result[g]["confusion"]
            result[g]["recall_ci95"] = wilson(conf["tp"],conf["tp"]+conf["fn"])
            result[g]["fpr_ci95"] = wilson(conf["fp"],conf["fp"]+conf["tn"])
    eligible = [v for v in result.values() if "recall" in v]
    gap = lambda k: max(v[k] for v in eligible)-min(v[k] for v in eligible)
    return {"status":"descriptive_only", "groups":result,
            "recall_gap":gap("recall") if len(eligible)>1 else None,
            "fpr_gap":gap("false_positive_rate") if len(eligible)>1 else None}

def run(data, validation_start, test_start, source, audit_fields=None):
    if source not in {"synthetic_demo","audited_research_data"}:
        raise ValueError("Explicit provenance label required")
    a,b,c = split(validate(data), validation_start,test_start)
    # No household demographic fields, ID, date, or future performance as inputs.
    models = {
        "prior": DummyClassifier(strategy="prior"),
        "logistic": make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=SEED)),
        "hist_gradient_boost": HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,
                                                               random_state=SEED)}
    y_a,y_b,y_c = [x.default_12m for x in (a,b,c)]
    val = {}
    for name, model in models.items():
        model.fit(a[FEATURES],y_a)
        p = model.predict_proba(b[FEATURES])[:,1]
        val[name] = float(average_precision_score(y_b,p))
    winner = max(("logistic","hist_gradient_boost"),key=lambda n:val[n])
    select = models[winner]
    threshold = choose_threshold(y_b,select.predict_proba(b[FEATURES])[:,1])
    # Keep the fitted model fixed after validation threshold selection.
    test_p = select.predict_proba(c[FEATURES])[:,1]
    prior = models["prior"].predict_proba(c[FEATURES])[:,1]
    return {"source":source,"seed":SEED,"feature_allowlist":FEATURES,
            "validation_ap":val,"selected":winner,"research_threshold":threshold,
            "partitions":{n:{"n":len(f),"first":str(f.origination_month.min()),
                              "last":str(f.origination_month.max()),
                              "events":int(f.default_12m.sum()),"prevalence":float(f.default_12m.mean())}
                          for n,f in zip(("train","validation","test"),(a,b,c))},
            "purged_rows":len(data)-len(a)-len(b)-len(c),
            "held_out":metrics(y_c,test_p,threshold),
            "prior_held_out":metrics(y_c,prior,0.5),
            "subgroup_audit":({field:subgroup_audit(c,test_p,threshold,field) for field in audit_fields} if audit_fields else subgroup_audit(c,test_p,threshold))}

def synthetic():
    """Fictional test fixture, not real or representative applicants."""
    r=np.random.default_rng(SEED)
    months=pd.period_range("2000-01","2008-12",freq="M")
    n=8000
    ltv=r.uniform(30,100,n); dti=r.uniform(10,55,n)
    rate=r.uniform(3,12,n); term=r.choice([180,240,360],n)
    group=r.choice(["fictional_A","fictional_B"],n)
    logit=-4.5+0.025*(ltv-50)+0.05*dti+0.09*rate+0.25*(group=="fictional_B")
    p=1/(1+np.exp(-logit))
    return pd.DataFrame(dict(loan_id=[f"fake-{i}" for i in range(n)],
                            origination_month=r.choice(months.astype(str),n),
                            default_12m=r.binomial(1,p),loan_to_value=ltv,debt_to_income=dti,
                            interest_rate=rate,loan_term_months=term,audit_group=group))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic",action="store_true",required=True,
                        help="Synthetic demonstration ONLY; audited source adapter not yet approved")
    parser.add_argument("--output",type=Path,default=Path("results/synthetic_metrics.json"))
    args=parser.parse_args()
    result=run(synthetic(),"2004-01","2007-01","synthetic_demo")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("Wrote aggregate synthetic demonstration metrics, not real-data evidence.")
if __name__=="__main__":
    main()
