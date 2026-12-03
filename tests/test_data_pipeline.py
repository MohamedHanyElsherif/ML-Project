"""Checks for split isolation and preprocessing on unseen records."""

import unittest

import numpy as np

from part_a_numerical.data_pipeline import (
    NUMERIC_FEATURES, build_preprocessor, load_data, split_data,
)


class DataPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()
        cls.splits = split_data(cls.data)

    def test_split_covers_records_once_without_shared_groups(self):
        indices = np.concatenate(self.splits)
        np.testing.assert_array_equal(np.sort(indices), np.arange(len(self.data)))
        groups = [set(self.data.iloc[idx]["student_key"]) for idx in self.splits]
        for left, right in ((0, 1), (0, 2), (1, 2)):
            self.assertTrue(groups[left].isdisjoint(groups[right]))
        for actual, repeated in zip(self.splits, split_data(self.data)):
            np.testing.assert_array_equal(actual, repeated)

    def test_transform_handles_missing_and_unseen_values_without_refitting(self):
        train = self.data.iloc[self.splits[0]]
        prep = build_preprocessor().fit(train)
        imputer = prep.named_transformers_["num"].named_steps["impute"]
        np.testing.assert_allclose(imputer.statistics_, train[NUMERIC_FEATURES].median())
        before = imputer.statistics_.copy()
        record = self.data.iloc[self.splits[2][:1]].copy()
        record["age"] = np.nan
        record["school"] = "unseen school"
        transformed = prep.transform(record)
        self.assertTrue(np.isfinite(transformed).all())
        self.assertEqual(transformed.shape[1], len(prep.get_feature_names_out()))
        self.assertNotIn("G3", prep.get_feature_names_out())
        self.assertNotIn("student_key", prep.get_feature_names_out())
        np.testing.assert_array_equal(before, imputer.statistics_)


if __name__ == "__main__":
    unittest.main()
