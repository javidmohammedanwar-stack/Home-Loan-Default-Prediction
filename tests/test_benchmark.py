import unittest
import numpy as np
import pandas as pd
from src.benchmark import (FEATURES, validate, split, synthetic, run, metrics, subgroup_audit)

class BenchmarkTests(unittest.TestCase):
    def test_feature_allowlist(self):
        self.assertNotIn("audit_group",FEATURES)
        self.assertNotIn("default_12m",FEATURES)
        self.assertNotIn("origination_month",FEATURES)
        self.assertNotIn("loan_id",FEATURES)
    def test_duplicate_refused(self):
        d=synthetic()
        d.loc[1,"loan_id"]=d.loc[0,"loan_id"]
        with self.assertRaises(ValueError): validate(d)
    def test_missing_target_refused(self):
        d=synthetic();d.loc[0,"default_12m"]=np.nan
        with self.assertRaises(ValueError): validate(d)
    def test_invalid_units_refused(self):
        d=synthetic();d.loc[0,"loan_to_value"]=999
        with self.assertRaises(ValueError): validate(d)
    def test_maturity_gap(self):
        train,val,test=split(validate(synthetic()),"2004-01","2007-01")
        self.assertLess(train.origination_month.max()+12,val.origination_month.min())
        self.assertLess(val.origination_month.max()+12,test.origination_month.min())
        self.assertFalse(set(train.loan_id)&set(test.loan_id))
    def test_metrics_known(self):
        m=metrics([0,0,1,1],[.1,.8,.4,.9],.5)
        self.assertEqual(m["confusion"],dict(tn=1,fp=1,fn=1,tp=1))
        self.assertEqual(m["recall"],.5)
    def test_missing_demographics(self):
        d=pd.DataFrame({"default_12m":[0,1]})
        self.assertEqual(subgroup_audit(d,[.2,.8],.5)["status"],"not_assessable")
    def test_small_group_suppressed(self):
        d=pd.DataFrame({"default_12m":[0,1],"audit_group":["A","B"]})
        self.assertEqual(subgroup_audit(d,[.2,.8],.5)["groups"]["A"],{"status":"suppressed"})
    def test_reproducibility(self):
        a=run(synthetic(),"2004-01","2007-01","synthetic_demo")
        b=run(synthetic(),"2004-01","2007-01","synthetic_demo")
        self.assertEqual(a,b)
        self.assertEqual(a["source"],"synthetic_demo")
        self.assertTrue(0<=a["held_out"]["average_precision"]<=1)
if __name__=="__main__": unittest.main()
