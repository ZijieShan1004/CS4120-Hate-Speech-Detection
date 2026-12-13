"""Run with python -m unittest -v after training."""
import unittest
import joblib
import pandas as pd
from shared import clean, ROOT, DATA, LABELS
from evaluate import align


class ProjectTests(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(clean("RT @name: A &amp; B https://x.com/a"), "RT USERTOKEN : A & B URLTOKEN")

    def test_split(self):
        rows = pd.concat([pd.read_csv(DATA / "local" / f"{s}.csv") for s in ["train", "dev", "test"]])
        self.assertEqual(len(rows), 24783)
        self.assertTrue(rows.id.is_unique)
        self.assertTrue(rows[LABELS].sum(axis=1).eq(rows["count"]).all())
        self.assertEqual(rows.groupby(rows.text.str.lower()).split.nunique().max(), 1)

    def test_replay(self):
        test = pd.read_csv(DATA / "local/test.csv")
        preds = pd.read_csv(ROOT / "results/lr/predictions.csv")
        aligned = align(test, preds.iloc[::-1])
        model = joblib.load(DATA / "local/lr.joblib")
        for field, target in [("text", "pred"), ("masked_text", "pred_masked")]:
            self.assertTrue((model.predict(test[field]) == aligned[target]).all())
        self.assertFalse(((aligned.pred != aligned.pred_masked) & ~aligned.matched).any())
        with self.assertRaises(ValueError):
            align(test, preds.iloc[:-1])
