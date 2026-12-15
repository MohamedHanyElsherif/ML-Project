# imports
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# paths and columns
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" 
RANDOM_STATE = 42
TARGET = "G3"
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

# load both course files
def load_data(raw_dir=RAW_DIR):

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

    # student groups
    data["student_key"] = data[STUDENT_KEY_COLS].astype(str).agg("|".join, axis=1)
    return data

# split student groups
def split_data(data, random_state=RANDOM_STATE):

    groups = data["student_key"]
    first = GroupShuffleSplit(
        n_splits=1, test_size=0.30, random_state=random_state
    )
    train_idx, rest_idx = next(first.split(data, groups=groups))
    second = GroupShuffleSplit(
        n_splits=1, test_size=0.50,
        random_state=random_state,
    )
    val_rel, test_rel = next(second.split(data.iloc[rest_idx], groups=groups.iloc[rest_idx]))
    return train_idx, rest_idx[val_rel], rest_idx[test_rel]

# missing values, scaling and encoding
def build_preprocessor(numeric_features=NUMERIC_FEATURES,
                       categorical_features=CATEGORICAL_FEATURES):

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
