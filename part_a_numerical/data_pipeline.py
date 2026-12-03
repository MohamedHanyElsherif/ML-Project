"""Load course records, group matching students and build preprocessing."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
RANDOM_STATE = 42
TARGET = "G3"
TEST_SIZE = 0.15
VAL_SIZE = 0.15
STUDENT_KEY_COLS = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu",
    "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet",
]
NUMERIC_FEATURES = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "absences", "G1", "G2",
]
CATEGORICAL_FEATURES = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason",
    "guardian", "schoolsup", "famsup", "paid", "activities", "nursery", "higher",
    "internet", "romantic", "course",
]
DROP_COLS = ["student_key", TARGET]


def load_data(raw_dir=RAW_DIR):
    """Read the two semicolon-separated CSVs and retain their course labels."""
    raw_dir = Path(raw_dir)
    frames = []
    for filename, course in (
        ("student-mat.csv", "math"), ("student-por.csv", "portuguese")
    ):
        frame = pd.read_csv(raw_dir / filename, sep=";")
        frame["course"] = course
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    expected = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET])
    if set(data.columns) != expected:
        raise ValueError("Dataset columns do not match the expected student schema")
    # These attributes are a grouping proxy, not a unique student ID.
    data["student_key"] = data[STUDENT_KEY_COLS].astype(str).agg("|".join, axis=1)
    return data


def split_data(data, random_state=RANDOM_STATE):
    """Return positional train/validation/test indices with disjoint groups.

    Fractions apply to groups; row counts can differ from 70/15/15.
    Matching keys stay together, including collisions between different students.
    """
    groups = data["student_key"]
    first = GroupShuffleSplit(
        n_splits=1, test_size=TEST_SIZE + VAL_SIZE, random_state=random_state
    )
    train_idx, rest_idx = next(first.split(data, groups=groups))
    second = GroupShuffleSplit(
        n_splits=1, test_size=TEST_SIZE / (TEST_SIZE + VAL_SIZE),
        random_state=random_state,
    )
    val_rel, test_rel = next(second.split(data.iloc[rest_idx], groups=groups.iloc[rest_idx]))
    return train_idx, rest_idx[val_rel], rest_idx[test_rel]


def build_preprocessor(numeric_features=NUMERIC_FEATURES,
                       categorical_features=CATEGORICAL_FEATURES):
    """Create an unfitted transformer; fit it on training records only."""
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric_pipe, numeric_features),
         ("cat", categorical_pipe, categorical_features)],
        remainder="drop", verbose_feature_names_out=False,
    )


def main():
    data = load_data()
    train_idx, val_idx, test_idx = split_data(data)
    train = data.iloc[train_idx]
    prep = build_preprocessor()
    transformed = prep.fit_transform(train)
    print(f"Records: {len(data)}; matching groups: {data['student_key'].nunique()}")
    print(f"Train/validation/test rows: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")
    print(f"Training matrix: {transformed.shape}")


if __name__ == "__main__":
    main()
