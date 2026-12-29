import unittest
import pandas as pd
import numpy as np
from src.nsmo import adapt,label_window,PERF,REQUIRED,END
from src.benchmark import FEATURES,wilson,subgroup_audit,run

def fixture():
    r={k:"C" for k in PERF.values()}
    r.update(nsmoid="700001",open_year="2019",open_month="1",ltv="85",dti="45",term="30",
             rate_spread="0.1",pmms="4",borrower_r="1",x75r="1",x77r="2",x78r="1")
    return r

class NSMOTests(unittest.TestCase):
    def test_event_and_observation_window(self):
        r=fixture(); r["perf_status_0319"]="3"; r["perf_status_0620"]="9"
        self.assertEqual(label_window(pd.Period("2019-01"),r),(1,"observed_event"))
        r["perf_status_0319"]="C"
        self.assertEqual(label_window(pd.Period("2019-01"),r),(0,"observed_negative"))
    def test_unknown_and_early_closure_not_negative(self):
        r=fixture()
        for code in ["S","M","A","B","K","P","Q",""]:
            with self.subTest(code=code):
                r["perf_status_0319"]=code
                self.assertEqual(label_window(pd.Period("2019-01"),r),(None,"censored_or_missing"))
    def test_immature(self):
        self.assertEqual(label_window(pd.Period("2024-10"),fixture()),(None,"immature"))
    def test_unknown_code_rejected(self):
        r=fixture();r["perf_status_0319"]="Z"
        with self.assertRaises(ValueError): label_window(pd.Period("2019-01"),r)
    def test_adapt_units_and_audit_only(self):
        f,flow=adapt(pd.DataFrame([fixture()]),strict_release=False)
        self.assertEqual(f.loan_term_months.iloc[0],360)
        self.assertAlmostEqual(f.interest_rate.iloc[0],4.1)
        self.assertEqual(f.respondent_sex.iloc[0],"Male")
        self.assertEqual(flow["retained_rows"],1)
        self.assertNotIn("respondent_sex",FEATURES)
        self.assertNotIn("respondent_race",FEATURES)
        self.assertNotIn("respondent_ethnicity",FEATURES)
    def test_nonborrower_group_unknown(self):
        r=fixture();r["borrower_r"]="2"
        f,_=adapt(pd.DataFrame([r]),strict_release=False)
        self.assertEqual(f.respondent_sex.iloc[0],"unknown")
    def test_full_release_gate(self):
        with self.assertRaises(ValueError): adapt(pd.DataFrame([fixture()]))
    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError): adapt(pd.DataFrame([fixture(),fixture()]),strict_release=False)
    def test_end_to_end_fictional_nsmo_shape(self):
        rng=np.random.default_rng(42)
        rows=[]
        months=pd.period_range("2013-01","2024-09",freq="M")
        for i in range(900):
            r=fixture(); d=months[i%len(months)]
            r.update(nsmoid=str(900000+i),open_year=str(d.year),open_month=str(d.month),
                     ltv=str(int(rng.integers(40,110))),dti=str(int(rng.integers(15,55))),
                     x75r=str(i%2+1),x77r=str((i//2)%2+1),x78r=str(i%4+1))
            if rng.random()<.25:
                k=next(v for q,v in PERF.items() if d<q<=d+12);r[k]="3"
            rows.append(r)
        f,flow=adapt(pd.DataFrame(rows),strict_release=False)
        res=run(f,"2019-01","2022-01","synthetic_demo",
                audit_fields=["respondent_sex","respondent_ethnicity","respondent_race"])
        self.assertEqual(flow["retained_rows"],900)
        self.assertEqual(res["source"],"synthetic_demo")
        self.assertEqual(set(res["subgroup_audit"]),{"respondent_sex","respondent_ethnicity","respondent_race"})
        self.assertNotIn("respondent_sex",res["feature_allowlist"])
    def test_wilson_interval(self):
        lo,hi=wilson(5,10)
        self.assertLess(lo,.5);self.assertGreater(hi,.5)
if __name__=="__main__":unittest.main()

class CoverageTests(unittest.TestCase):
    def test_strict_sensitivity_excludes_partial_event(self):
        a=fixture(); a["perf_status_0319"]="3"; a["perf_status_0619"]="M"
        b=fixture(); b["nsmoid"]="700002"
        _,flow=adapt(pd.DataFrame([a,b]),strict_release=False)
        self.assertEqual(flow["retained_rows"],2)
        self.assertEqual(flow["complete_four_snapshot_sensitivity"]["n"],1)
        self.assertEqual(flow["complete_four_snapshot_sensitivity"]["events"],0)
