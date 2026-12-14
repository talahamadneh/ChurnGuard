import unittest

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

from src.data_loader import load_train, folds
from src.config import FEATURES, ROOT
from src.knn_scratch import ScratchKNN
from src.model_factory import models
from src.preprocessing import preprocessing
import pandas as pd


class TestScratch(unittest.TestCase):
    def test_votes(self):
        clf = ScratchKNN(3).fit([[1,0],[0,2],[2,2],[3,0],[0,4]], [0,1,1,0,0])
        np.testing.assert_allclose(clf.predict_proba([[0,0]]), [[1/3,2/3]])
        self.assertEqual(clf.predict([[0,0]])[0], 1)

    def test_ties(self):
        for k, label in [(1,1), (2,0)]:
            clf = ScratchKNN(k).fit([[-1],[1]], [1,0])
            self.assertEqual(clf.predict([[0]])[0], label)

    def test_invalid(self):
        for k in [0,-1,1.5,True]:
            self.assertRaises(ValueError, ScratchKNN, k)
        self.assertRaises(RuntimeError, ScratchKNN().predict, [[1]])
        self.assertRaises(ValueError, ScratchKNN(2).fit, [[1]], [1])
        for y in [[2], [np.nan], [[0]], [], [0,1], ["1"]]:
            self.assertRaises(ValueError, ScratchKNN(1).fit, [[1]], y)
        clf = ScratchKNN(1).fit([[1]], [0])
        for x in [[], [[]], [1], [[np.nan]], [[np.inf]], [["a"]]]:
            self.assertRaises(ValueError, clf.predict, x)
            self.assertRaises(ValueError, clf.fit, x, [0])
        self.assertRaises(ValueError, clf.predict, [[0,1]])

    def test_library(self):
        X = [[0],[2],[5],[9]]
        y = [0,1,1,0]
        for clf in [ScratchKNN(3), KNeighborsClassifier(3)]:
            clf.fit(X, y)
            np.testing.assert_allclose(clf.predict_proba([[1],[8]]), [[1/3,2/3]]*2)


class TestTraining(unittest.TestCase):
    def test_groups(self):
        X,y,g = load_train()
        original = pd.read_csv(ROOT/'data/processed/train.csv').group_id
        self.assertEqual(list(X), FEATURES)
        for name in ['churn','group_id']:
            self.assertNotIn(name, X)
            self.assertRaises(ValueError, load_train, [name])
        seen = []
        for (a,b),(_,repeat) in zip(folds(y,g), folds(y,g)):
            np.testing.assert_array_equal(b,repeat)
            seen.extend(b)
            for key in [original, g]:
                self.assertTrue(set(key.iloc[a]).isdisjoint(key.iloc[b]))
            self.assertTrue(set(map(tuple,X.iloc[a].values)).isdisjoint(map(tuple,X.iloc[b].values)))
        self.assertEqual(sorted(seen), list(range(len(y))))

    def test_transform(self):
        X,y,g = load_train()
        for a,b in folds(y,g):
            for scaled,k in [(False,None),(True,None),(True,8)]:
                prep = preprocessing(scaled,k)
                train = prep.fit_transform(X.iloc[a],y.iloc[a])
                valid = prep.transform(X.iloc[b])
                self.assertEqual(train.shape[1],k or 10)
                self.assertEqual(valid.shape[1],train.shape[1])
                self.assertTrue(np.isfinite(valid).all() and np.isfinite(train).all())
                if scaled:
                    sc = prep['columns'].named_transformers_['num']['scale']
                    np.testing.assert_allclose(sc.mean_,X.iloc[a,:6].mean())
        sample = X.iloc[:2].astype(float)
        sample.iloc[0] = np.nan
        sample.loc[1,'tariff_plan'] = 99
        with self.assertWarns(UserWarning):
            self.assertTrue(np.isfinite(prep.transform(sample)).all())

    def test_models(self):
        X,y,g = load_train()
        a,b = next(folds(y,g))
        for model in models().values():
            pipe = make_pipeline(preprocessing(),model)
            pred = pipe.fit(X.iloc[a],y.iloc[a]).predict(X.iloc[b])
            self.assertEqual(pred.shape, (len(b),))
            self.assertTrue(np.isin(pred,[0,1]).all())
