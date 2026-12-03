# Student data foundation

This component reads the two original course CSVs in `data/raw/`, adds a `course`
label, and forms a matching key from 13 student attributes. The key is a proxy for
student identity and can group different people with identical attributes.

`split_data` returns positional train, validation and test indices. Matching keys
stay in one subset. The seed is 42 and proportions apply to groups, giving
732/151/161 records for the supplied data.

`build_preprocessor` returns an unfitted ColumnTransformer: median imputation and
standard scaling for numeric features, mode imputation and one-hot encoding for
categorical features. Fit it only on the intended training subset. Neither the
target nor the helper key is an input feature.

From the repository root:

```powershell
python -m part_a_numerical.data_pipeline
python -m unittest discover -s tests -v
```

Training code can import `load_data`, `split_data`, `build_preprocessor`,
`NUMERIC_FEATURES` and `CATEGORICAL_FEATURES` from
`part_a_numerical.data_pipeline`.
