"""Synthetic correctness tests. These are not medical performance tests."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from PIL import Image
from core import (parse_sex, prepare, image_to_square, training_stats, conformal_quantile,
                  calibrate, interval_columns, subgroup_reports, bootstrap_summary,
                  coverage_deviation_summary)


def synthetic_predictions(n,split="cal",start=0):
    truth=np.arange(n,dtype=float)%190+10
    return pd.DataFrame(dict(id=[f"id{i}" for i in range(start,start+n)],
        group_id=[f"g{i}" for i in range(start,start+n)],male=np.arange(n)%2,
        boneage=truth,prediction=truth+np.arange(n)%10,split=split,
        manifest_sha256="synthetic-manifest",model_sha256="synthetic-model",shift="none",
        baseline_median=100.,baseline_sex_median=110.))


class CorrectnessTests(unittest.TestCase):
    def test_sex_parser(self):
        for v in [True,"True","1",1,1.0]: self.assertEqual(parse_sex(v),1)
        for v in [False,"False","0",0,0.0]: self.assertEqual(parse_sex(v),0)
        for v in ["yes","unknown",np.nan,2]:
            with self.assertRaises(ValueError): parse_sex(v)

    def test_quantile_boundary(self):
        self.assertEqual(conformal_quantile(np.arange(9)),8)
        self.assertEqual(conformal_quantile(np.arange(10)),9)
        self.assertTrue(np.isinf(conformal_quantile(np.arange(8))))
        self.assertTrue(np.isinf(conformal_quantile([])))
        with self.assertRaises(ValueError): conformal_quantile([np.nan])
        with self.assertRaises(ValueError): conformal_quantile([1],alpha=1)

    def test_train_statistics_ignore_other_splits(self):
        df=pd.DataFrame(dict(boneage=[10,30,10000],split=["train","train","test"]))
        self.assertEqual(training_stats(df),(20.,10.))

    def test_interval_provenance_overlap_and_counts(self):
        cal=synthetic_predictions(100)
        c=calibrate(cal)
        test=synthetic_predictions(80,"test",1000)
        result=interval_columns(test,c)
        self.assertEqual(len(result),80)
        self.assertTrue((result.global_lower>=0).all())
        reports=subgroup_reports(result)
        self.assertTrue(reports.loc[reports.n<30,"suppressed"].all())
        self.assertIn("coverage_gap_difference_sex_minus_global",bootstrap_summary(result,repeats=10))
        with self.assertRaises(ValueError): interval_columns(cal,c)
        bad=test.copy();bad["model_sha256"]="wrong"
        with self.assertRaises(ValueError): interval_columns(bad,c)

    def test_missing_sex_group_infinite_and_flagged(self):
        cal=synthetic_predictions(50);cal["male"]=0
        c=calibrate(cal)
        self.assertEqual(c["sex_q"]["1"]["n"],0)
        self.assertFalse(c["sex_q"]["1"]["stable_for_reporting"])
        self.assertTrue(np.isinf(c["sex_q"]["1"]["q"]))
        r=interval_columns(synthetic_predictions(20,"test",1000),c)
        self.assertTrue(np.isinf(r.loc[r.male==1,"sex_upper"]).all())

    def test_equal_undercoverage_does_not_look_calibrated(self):
        d=synthetic_predictions(80,"test",1000)
        d["boneage"]=100.
        # Both sex categories have 20 covered out of 40: equal but far below 90%.
        for method in ["global","sex"]:
            d[f"{method}_lower"]=np.where(np.arange(80)<40,90.,110.)
            d[f"{method}_upper"]=d[f"{method}_lower"]+20.
        result=coverage_deviation_summary(d,target=.9)
        self.assertEqual(result["global_between_sex_coverage_gap"],0.)
        self.assertAlmostEqual(result["global_max_sex_coverage_deviation"],.4)
        self.assertAlmostEqual(result["sex_max_sex_coverage_deviation"],.4)
        self.assertEqual(result["max_sex_coverage_deviation_difference_sex_minus_global"],0.)
        self.assertAlmostEqual(coverage_deviation_summary(d,target=.8)["global_max_sex_coverage_deviation"],.3)
        bootstrap=bootstrap_summary(d,repeats=25,target=.9)
        self.assertEqual(bootstrap["max_sex_coverage_deviation_difference_sex_minus_global"]["ci95"],[0.,0.])
        self.assertTrue(coverage_deviation_summary(d.iloc[:20],minimum_group=30)["suppressed"])

    def test_prepare_grouping_duplicates_and_frozen_split(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);images=root/"images";images.mkdir()
            rows=[]
            rng=np.random.default_rng(3)
            for i in range(80):
                Image.fromarray(rng.integers(0,256,(12,8),dtype=np.uint8)).save(images/f"{i}.png")
                rows.append(dict(id=str(i),boneage=20+i*2,male=bool(i%2),patient_id=f"p{i}"))
            # One repeated known subject, with a distinct age, must be kept together.
            rows[2]["patient_id"]=rows[0]["patient_id"]
            # Exact copy under a new ID must not cross partitions or be double-counted.
            Image.open(images/"3.png").save(images/"80.png")
            rows.append({**rows[3],"id":"80","patient_id":"p80"})
            csv=root/"labels.csv";pd.DataFrame(rows).to_csv(csv,index=False)
            audit=prepare(csv,images,root/"prepared")
            m=pd.read_csv(root/"prepared/manifest.csv")
            self.assertEqual(len(m),79)
            self.assertEqual(audit["grouped_records_excluded"],2)
            self.assertEqual(m.pixel_hash.nunique(),len(m))
            self.assertEqual(m.group_id.nunique(),len(m))
            self.assertEqual(m.groupby("patient_id").split.nunique().max(),1)
            self.assertEqual(set(m.split),{"train","val","cal","test"})
            square=np.asarray(image_to_square(images/"0.png",24))
            self.assertEqual(square.shape,(24,24,3))
            self.assertTrue((square[:,0]==0).all())
            with self.assertRaises(ValueError): prepare(csv,images,root/"prepared")
            # Conflicting exact-pixel labels fail rather than silently disappear.
            rows[-1]["boneage"]=1
            pd.DataFrame(rows).to_csv(csv,index=False)
            with self.assertRaises(ValueError): prepare(csv,images,root/"invalid")

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),"PyTorch/torchvision unavailable; neural execution unverified")
    def test_neural_one_batch(self):
        import torch
        import torchvision
        from research import model_factory
        torch.set_num_threads(1)
        model=model_factory(torch,torchvision,True,False)
        x,sex=torch.randn(2,3,64,64),torch.tensor([0.,1.])
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        output=model(x,sex)
        self.assertEqual(tuple(output.shape),(2,))
        loss=(output-torch.tensor([.1,.2])).square().mean()
        optimizer.zero_grad();loss.backward();optimizer.step()
        model.eval()
        with torch.no_grad(): self.assertTrue(torch.isfinite(model(x,sex)).all())


if __name__=="__main__": unittest.main(verbosity=2)
