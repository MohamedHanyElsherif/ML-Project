# setup
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import VotingRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from part_a_numerical.data_pipeline import (
    load_data,
    split_data,
    build_preprocessor,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    RANDOM_STATE,
    TARGET,
)
from part_a_numerical.linear_from_scratch import LinearRegressionGD

# output folders
FIG_DIR = ROOT / "part_a_numerical/figures"
RESULTS_DIR = ROOT / "part_a_numerical/results"
MODELS_DIR = ROOT / "models/numerical"

for folder in [FIG_DIR, RESULTS_DIR, MODELS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# save a plot
def save_fig(fig, filename):
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename)
    plt.close(fig)


# calculate scores
def regression_metrics(model, X_eval, y_eval):
    predicted = model.predict(X_eval)
    return {
        "MAE": mean_absolute_error(y_eval, predicted),
        "RMSE": root_mean_squared_error(y_eval, predicted),
        "R2": r2_score(y_eval, predicted),
    }


# load data
df = load_data()
print(df.head())
print(df.describe())
print("missing values:", df.isna().sum().sum())
print("duplicates:", df.duplicated().sum())


# eda
df[["G1", "G2", "G3", "age", "absences", "studytime"]].hist(figsize=(10, 6))
save_fig(plt.gcf(), "01_target_distribution.png")

# correlations
corr = df.select_dtypes(include="number").corr()
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
ax.set_yticks(range(len(corr)), corr.columns)
fig.colorbar(im)
save_fig(fig, "03_correlation_heatmap.png")


# split data
train, val, test = split_data(df)
X = df.drop(columns=["G3", "student_key"])
y = df["G3"]

X_train, y_train = X.iloc[train], y.iloc[train]
X_val, y_val = X.iloc[val], y.iloc[val]
X_test, y_test = X.iloc[test], y.iloc[test]

print("train / validation / test:", len(train), len(val), len(test))


# prepare features
prep = build_preprocessor()
train_features = prep.fit_transform(X_train)
val_features = prep.transform(X_val)

# train linear regression
linear = LinearRegression()
linear.fit(train_features, y_train)
linear_val = regression_metrics(linear, val_features, y_val)

# try different k values
best_weights, best_p = "distance", 2
rows = []

for k in range(1, 41):
    knn = KNeighborsRegressor(n_neighbors=k, weights=best_weights, p=best_p)
    knn.fit(train_features, y_train)
    row = {"k": k}
    row.update(regression_metrics(knn, val_features, y_val))
    rows.append(row)

tuning = pd.DataFrame(rows)
best_row = tuning.loc[tuning["RMSE"].idxmin()]
best_k = int(best_row["k"])
tuning.to_csv(RESULTS_DIR / "tuning_knn.csv", index=False)

fig, ax = plt.subplots()
ax.plot(tuning["k"], tuning["RMSE"], marker="o")
ax.set(xlabel="k", ylabel="validation RMSE")
save_fig(fig, "08_tuning_knn.png")


# validation
knn_name = f"KNN (k={best_k}, {best_weights}, p={best_p})"
validation = pd.DataFrame(
    [linear_val, best_row[["MAE", "RMSE", "R2"]].to_dict()],
    index=["Linear Regression", knn_name],
)
validation.index.name = "model"

best_model_name = validation["RMSE"].idxmin()
validation.to_csv(RESULTS_DIR / "validation_metrics.csv")
print("chosen model:", best_model_name)


# final test
X_trainval = pd.concat([X_train, X_val])
y_trainval = pd.concat([y_train, y_val])

prep = build_preprocessor()
trainval_features = prep.fit_transform(X_trainval)
test_features = prep.transform(X_test)
models = {
    "Linear Regression": LinearRegression(),
    knn_name: KNeighborsRegressor(
        n_neighbors=best_k, weights=best_weights, p=best_p
    ),
}

final_models = {}
rows = []
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (name, model) in zip(axes, models.items()):
    model.fit(trainval_features, y_trainval)
    result = {"model": name}
    result.update(regression_metrics(model, test_features, y_test))
    rows.append(result)
    final_models[name] = Pipeline([("prep", prep), ("model", model)])

    ax.scatter(y_test, model.predict(test_features))
    ax.plot([0, 20], [0, 20], "r--")
    ax.set(title=name, xlabel="actual G3", ylabel="predicted G3")

save_fig(fig, "09_predicted_vs_actual.png")

# mean baseline
mean_pred = np.full(len(y_test), y_trainval.mean())
rows.append({
    "model": "Baseline (mean of train)",
    "MAE": mean_absolute_error(y_test, mean_pred),
    "RMSE": root_mean_squared_error(y_test, mean_pred),
    "R2": r2_score(y_test, mean_pred),
})

test_metrics = pd.DataFrame(rows).set_index("model").round(4)
test_metrics.to_csv(RESULTS_DIR / "test_metrics_setup_A.csv")
print(test_metrics)


# bonus 1: ensemble approach
ensemble = Pipeline([
    ("prep", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
    ("vote", VotingRegressor([
        ("linear", LinearRegression()),
        ("knn", KNeighborsRegressor(
            n_neighbors=best_k, weights=best_weights, p=best_p
        )),
    ])),
])
ensemble.fit(X_trainval, y_trainval)

ensemble_comparison = test_metrics.drop(index="Baseline (mean of train)").copy()
ensemble_comparison.loc["Voting (Linear + KNN)"] = regression_metrics(
    ensemble, X_test, y_test
)
ensemble_comparison = ensemble_comparison.round(4)
ensemble_comparison.to_csv(RESULTS_DIR / "bonus_ensemble.csv")
print(ensemble_comparison)


# bonus 2: implementation from scratch


# prepare data for the numpy model
prep_scratch = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
X_trainval_mat = prep_scratch.fit_transform(X_trainval)
X_test_mat = prep_scratch.transform(X_test)

gd = LinearRegressionGD(learning_rate=0.05, n_iterations=4000).fit(
    X_trainval_mat, y_trainval
)
sk = LinearRegression().fit(X_trainval_mat, y_trainval)

# compare numpy with sklearn
scratch_rows = []

for name, model in [
    ("from scratch (gradient descent)", gd),
    ("scikit-learn (closed form)", sk),
]:
    row = {"implementation": name}
    row.update(regression_metrics(model, X_test_mat, y_test))
    scratch_rows.append(row)

scratch_comparison = pd.DataFrame(scratch_rows).set_index("implementation").round(4)
scratch_comparison.to_csv(RESULTS_DIR / "bonus_scratch_vs_sklearn.csv")

print(
    "largest difference between the two sets of PREDICTIONS: %.5f"
    % np.abs(gd.predict(X_test_mat) - sk.predict(X_test_mat)).max()
)
print(
    "largest difference between the two weight vectors    : %.5f"
    % np.abs(gd.weights - sk.coef_).max()
)
print(scratch_comparison)

# gradient descent loss
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(gd.loss_history, color="#7030a0")
ax.set(xlabel="iteration", ylabel="training MSE", title="Gradient descent convergence")
save_fig(fig, "12_gradient_descent_loss.png")


# save models
joblib.dump(
    final_models["Linear Regression"],
    MODELS_DIR / "part_a_linear_regression.joblib",
)
joblib.dump(final_models[knn_name], MODELS_DIR / "part_a_knn_regressor.joblib")
joblib.dump(final_models[best_model_name], MODELS_DIR / "part_a_best_model.joblib")

# input defaults for the gui
features = {}
for column in NUMERIC_FEATURES:
    features[column] = {
        "type": "numeric",
        "min": float(X_trainval[column].min()),
        "max": float(X_trainval[column].max()),
        "default": float(X_trainval[column].median()),
    }

for column in ["G1", "G2"]:
    features[column]["min"], features[column]["max"] = 0, 20

for column in CATEGORICAL_FEATURES:
    features[column] = {
        "type": "categorical",
        "options": sorted(X_trainval[column].unique().tolist()),
        "default": X_trainval[column].mode()[0],
    }

meta = {
    "target": {
        "name": TARGET,
        "min": 0,
        "max": 20,
        "description": "final course grade",
    },
    "dataset": "UCI Student Performance, 1044 course records",
    "random_state": RANDOM_STATE,
    "best_model": best_model_name,
    "best_model_file": "models/part_a_best_model.joblib",
    "models": {
        "Linear Regression": "models/part_a_linear_regression.joblib",
        knn_name: "models/part_a_knn_regressor.joblib",
    },
    "input_order": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
    "features": features,
    "test_metrics": test_metrics.to_dict(orient="index"),
}

(MODELS_DIR / "part_a_model_meta.json").write_text(
    json.dumps(meta, indent=2), encoding="utf-8"
)

# collect all results
summary = pd.concat([
    test_metrics,
    ensemble_comparison.loc[["Voting (Linear + KNN)"]],
    scratch_comparison.rename_axis("model"),
])
summary.to_csv(RESULTS_DIR / "all_results.csv")
print("models saved")
