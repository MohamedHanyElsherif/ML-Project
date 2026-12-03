# %% [markdown]
# # Part A: Student grade prediction
#
# Predict `G3` (0-20) using the two UCI Student Performance course files.
# Compare Linear Regression, Ridge and KNN with grouped train/validation/test splits.
# Dataset description: `data/raw/student.txt`.

# %% [markdown]
# ### 0. Setup
# Use seed 42 for reproducible group splits. Output paths are relative to the project.

# %%
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

import joblib
import sklearn

if "__file__" in globals():
    project_root = Path(__file__).resolve().parent.parent
else:
    project_root = Path.cwd()
    if not (project_root / "part_a_numerical").is_dir():
        project_root = project_root.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from part_a_numerical.data_pipeline import (
    CATEGORICAL_FEATURES, DROP_COLS, NUMERIC_FEATURES, PROJECT_DIR,
    RANDOM_STATE, TARGET, build_preprocessor, load_data, split_data,
)

FIG_DIR = PROJECT_DIR / "part_a_numerical" / "figures"
RESULTS_DIR = PROJECT_DIR / "part_a_numerical" / "results"
MODELS_DIR = PROJECT_DIR / "models"
for d in (FIG_DIR, RESULTS_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

np.random.seed(RANDOM_STATE)
pd.set_option("display.width", 150)
pd.set_option("display.max_columns", 50)
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

print("scikit-learn", sklearn.__version__, "| pandas", pd.__version__, "| numpy", np.__version__)

# %%
def save_fig(fig, filename):
    """Save a figure into part_a_numerical/figures/ so it can be pasted into the report."""
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, bbox_inches="tight")
    plt.close(fig)

# %% [markdown]
# ### 1. Loading the raw data
# Read the semicolon-separated files and add a course label before concatenating.
# The student key is a grouping proxy built from the attributes listed in the dataset description.

# %%
df = load_data()
print("merged records:", df.shape)
df.head()

# %% [markdown]
# ### 2. Exploratory data analysis
# Check column types, missing values, duplicate rows and grade distributions.
# These plots describe the full dataset; model fitting uses the training subsets below.

# %%
df.info()

# %%
df.describe().T

# %%
missing = df.isna().sum()
print("columns with missing values :", int((missing > 0).sum()))
print("total missing cells         :", int(missing.sum()))

print("exact duplicate rows        :", int(df.duplicated().sum()))

# %% [markdown]
# No missing cells or exact duplicate rows were found.
# Imputation remains in the pipeline to support missing values during prediction.

# %%
key_counts = df["student_key"].value_counts()

print("rows                      :", len(df))
print("distinct matching groups  :", df["student_key"].nunique())
print("keys with more than 1 row :", int((key_counts > 1).sum()))
print("rows belonging to them    :", int(key_counts[key_counts > 1].sum()))

# %% [markdown]
# The 1044 records produce 662 matching attribute groups; 751 records belong to repeated groups.
# These groups are not verified student identities: different students can share a key.
# Keep matching keys in the same subset to reduce overlap between course records.

# %%
print(df[TARGET].describe().to_string())
print("\nzero final grades:", int((df[TARGET] == 0).sum()))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(df[TARGET], bins=21, range=(0, 21), color="#4472c4", edgecolor="white")
axes[0].set(title="Distribution of the final grade G3", xlabel="G3 (0-20)", ylabel="students")
axes[1].boxplot(df[TARGET], orientation="horizontal", widths=0.6)
axes[1].set(title="G3 boxplot", xlabel="G3 (0-20)", yticks=[])
save_fig(fig, "01_target_distribution.png")

# %% [markdown]
# There are 53 records with a zero final grade. The supplied data does not explain each zero.
# Keep these records and inspect their prediction errors separately.

# %%
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
corr_with_target = df[numeric_cols].corr(numeric_only=True)[TARGET].drop(TARGET).sort_values()

fig, ax = plt.subplots(figsize=(7, 5))
bar_colors = ["#c00000" if v < 0 else "#2e75b6" for v in corr_with_target]
ax.barh(corr_with_target.index, corr_with_target.values, color=bar_colors)
ax.set(title="Pearson correlation of each numeric feature with G3", xlabel="correlation")
ax.axvline(0, color="black", linewidth=0.8)
save_fig(fig, "02_correlation_with_target.png")

corr_with_target.sort_values(ascending=False).to_frame("corr_with_G3")

# %% [markdown]
# Previous grades `G1` and `G2` have the strongest correlations with `G3`.
# This model therefore predicts after the second grading period, rather than before the course.
# Setup C removes both previous grades to measure performance using background features.

# %%
corr = df[numeric_cols].corr(numeric_only=True)

fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
ax.set_title("Correlation heatmap (numeric features)")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8)
save_fig(fig, "03_correlation_heatmap.png")

# %%
cat_to_plot = ["higher", "schoolsup", "sex", "course"]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
for ax, col in zip(axes, cat_to_plot):
    levels = sorted(df[col].unique())
    ax.boxplot([df.loc[df[col] == lv, TARGET].values for lv in levels], tick_labels=levels)
    ax.set_title(col)
axes[0].set_ylabel("G3")
fig.suptitle("Final grade by category", y=1.03)
save_fig(fig, "04_target_by_category.png")

# %%
hist_cols = ["age", "absences", "studytime", "failures", "goout", "G1", "G2", "Medu"]
fig, axes = plt.subplots(2, 4, figsize=(13, 6))
for ax, col in zip(axes.ravel(), hist_cols):
    ax.hist(df[col], bins=20, color="#70ad47", edgecolor="white")
    ax.set_title(col, fontsize=10)
fig.suptitle("Feature distributions", y=1.01)
save_fig(fig, "05_feature_histograms.png")

print("absences: max =", int(df["absences"].max()),
      "| rows above 20 absences =", int((df["absences"] > 20).sum()))

# %% [markdown]
# Absences have a long right tail. Keep these observations and scale numeric features
# inside the pipeline so their units do not dominate KNN distances.

# %% [markdown]
# ### 3. Preprocessing and feature extraction
# The shared data module defines 15 numeric and 18 categorical inputs.
# Numeric values use median imputation and standard scaling; categories use mode imputation
# and one-hot encoding. Ordinal codes are treated as numeric, which assumes equal spacing.

# %%
assert set(NUMERIC_FEATURES + CATEGORICAL_FEATURES) == set(df.columns) - set(DROP_COLS)
print("numeric features:", len(NUMERIC_FEATURES))
print("categorical features:", len(CATEGORICAL_FEATURES))

# %% [markdown]
# ### 4. Grouped train / validation / test split
# Split matching groups in proportions 70/15/15. Row proportions can differ.
# Assert that the three subsets have no matching keys in common.

# %%
X = df.drop(columns=DROP_COLS)
y = df[TARGET]
groups = df["student_key"]

train_idx, val_idx, test_idx = split_data(df)

X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

split_table = pd.DataFrame({
    "rows": [len(X_train), len(X_val), len(X_test)],
    "share": [len(X_train) / len(X), len(X_val) / len(X), len(X_test) / len(X)],
    "matching_groups": [groups.iloc[i].nunique() for i in (train_idx, val_idx, test_idx)],
    "mean_G3": [y_train.mean(), y_val.mean(), y_test.mean()],
}, index=["train", "validation", "test"]).round(3)
print(split_table.to_string())

train_students = set(groups.iloc[train_idx])
val_students = set(groups.iloc[val_idx])
test_students = set(groups.iloc[test_idx])
assert not (train_students & test_students), "a student is in both train and test"
assert not (train_students & val_students), "a student is in both train and validation"
assert not (val_students & test_students), "a student is in both validation and test"
print("\nno matching key appears in more than one subset - check passed")

# %%
training_prep = build_preprocessor().fit(X_train)
FEATURE_NAMES = list(training_prep.get_feature_names_out())
print("encoded training features:", len(FEATURE_NAMES))

# %% [markdown]
# Choose hyperparameters using validation RMSE. Reserve the test subset for evaluation.
# Fit preprocessing on the same training subset as the estimator.

# %%
def regression_metrics(model, X_eval, y_eval):
    """The three metrics the project asks for: MAE, RMSE and R-squared."""
    y_pred = model.predict(X_eval)
    return {
        "MAE": mean_absolute_error(y_eval, y_pred),
        "RMSE": root_mean_squared_error(y_eval, y_pred),
        "R2": r2_score(y_eval, y_pred),
    }


def make_pipeline(model, numeric_features=NUMERIC_FEATURES, categorical_features=CATEGORICAL_FEATURES):
    """Preprocessing + estimator as one object, so nothing can be fitted on the test data."""
    return Pipeline([
        ("prep", build_preprocessor(numeric_features, categorical_features)),
        ("model", model),
    ])


baseline_pred = np.full(len(y_val), y_train.mean())
print("baseline (predict the mean) on validation:",
      {"MAE": round(mean_absolute_error(y_val, baseline_pred), 3),
       "RMSE": round(root_mean_squared_error(y_val, baseline_pred), 3),
       "R2": round(r2_score(y_val, baseline_pred), 3)})

# %% [markdown]
# ### 5. Linear Regression and Ridge
# OLS minimises squared error. Ridge adds an L2 penalty controlled by `alpha`.
# Compare 25 alpha values from 0.001 to 1000 using validation RMSE.

# %%
linreg = make_pipeline(LinearRegression())
linreg.fit(X_train, y_train)

lin_train_metrics = regression_metrics(linreg, X_train, y_train)
lin_val_metrics = regression_metrics(linreg, X_val, y_val)
print("Linear Regression - train     :", {k: round(v, 3) for k, v in lin_train_metrics.items()})
print("Linear Regression - validation:", {k: round(v, 3) for k, v in lin_val_metrics.items()})

# %%
alphas = np.logspace(-3, 3, 25)
ridge_rows = []
for alpha in alphas:
    ridge = make_pipeline(Ridge(alpha=alpha, random_state=RANDOM_STATE))
    ridge.fit(X_train, y_train)
    row = {"alpha": alpha}
    row.update({f"val_{k}": v for k, v in regression_metrics(ridge, X_val, y_val).items()})
    ridge_rows.append(row)

ridge_results = pd.DataFrame(ridge_rows)
best_alpha = float(ridge_results.loc[ridge_results["val_RMSE"].idxmin(), "alpha"])
ridge_results.to_csv(RESULTS_DIR / "tuning_ridge_alpha.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ridge_results["alpha"], ridge_results["val_RMSE"], marker="o", ms=3)
ax.axhline(lin_val_metrics["RMSE"], color="#c00000", ls="--",
           label=f"plain OLS = {lin_val_metrics['RMSE']:.3f}")
ax.axvline(best_alpha, color="#70ad47", ls=":", label=f"best alpha = {best_alpha:.3g}")
ax.set(xscale="log", xlabel="Ridge alpha (log scale)", ylabel="validation RMSE",
       title="Tuning the L2 penalty on the validation set")
ax.legend()
save_fig(fig, "06_tuning_ridge_alpha.png")

print(f"best alpha = {best_alpha:.4g}")
print("validation RMSE: OLS = %.4f | Ridge = %.4f"
      % (lin_val_metrics["RMSE"], ridge_results["val_RMSE"].min()))

# %%
fitted_linear = linreg.named_steps["model"]
coef_table = (pd.DataFrame({"feature": linreg.named_steps["prep"].get_feature_names_out(),
                            "coefficient": fitted_linear.coef_})
              .assign(abs_coef=lambda d: d["coefficient"].abs())
              .sort_values("abs_coef", ascending=False))

top = coef_table.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(top["feature"], top["coefficient"],
        color=["#c00000" if v < 0 else "#2e75b6" for v in top["coefficient"]])
ax.axvline(0, color="black", linewidth=0.8)
ax.set(title="Linear Regression - 15 largest coefficients", xlabel="weight (standardised features)")
save_fig(fig, "07_linear_coefficients.png")

coef_table.head(10).round(3)

# %% [markdown]
# ### 6. KNN Regressor
# Tune `n_neighbors` from 1 to 40, `weights` as uniform or distance, and `p` as 1 or 2.
# The grid contains 160 combinations. KNN predicts from nearby transformed training records.

# %%
knn_rows = []
for weights in ("uniform", "distance"):
    for p in (1, 2):
        for k in range(1, 41):
            knn = make_pipeline(KNeighborsRegressor(n_neighbors=k, weights=weights, p=p))
            knn.fit(X_train, y_train)
            row = {"k": k, "weights": weights, "p": p}
            row.update({f"val_{m}": v for m, v in regression_metrics(knn, X_val, y_val).items()})
            knn_rows.append(row)

knn_results = pd.DataFrame(knn_rows)
knn_results.to_csv(RESULTS_DIR / "tuning_knn.csv", index=False)

best_knn_row = knn_results.loc[knn_results["val_RMSE"].idxmin()]
best_k = int(best_knn_row["k"])
best_weights = str(best_knn_row["weights"])
best_p = int(best_knn_row["p"])
print("best KNN on validation:", f"k={best_k}, weights={best_weights}, p={best_p}",
      "| val RMSE = %.4f" % best_knn_row["val_RMSE"])
knn_results.sort_values("val_RMSE").head(8).round(4)

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
for (weights, p), part in knn_results.groupby(["weights", "p"]):
    ax.plot(part["k"], part["val_RMSE"], marker="o", ms=3,
            label=f"weights={weights}, p={p}")
ax.scatter([best_k], [best_knn_row["val_RMSE"]], s=120, facecolors="none",
           edgecolors="#c00000", linewidths=2, zorder=5, label=f"chosen k = {best_k}")
ax.set(xlabel="k (number of neighbours)", ylabel="validation RMSE",
       title="KNN hyperparameter tuning on the validation set")
ax.legend(fontsize=8)
save_fig(fig, "08_tuning_knn.png")

# %% [markdown]
# The curves show how validation error changes with neighbourhood size and distance weighting.
# Select the lowest validation RMSE across the grid.

# %% [markdown]
# ### 7. Model selection and held-out evaluation
# Select the candidate using unrounded validation RMSE. Refit candidates on train + validation
# with their selected hyperparameters, then report test metrics without further tuning.

# %%
def candidate_models():
    """Fresh, unfitted copies of the three candidates, with the hyperparameters tuned above."""
    return {
        "Linear Regression": make_pipeline(LinearRegression()),
        f"Ridge (alpha={best_alpha:.3g})": make_pipeline(Ridge(alpha=best_alpha, random_state=RANDOM_STATE)),
        f"KNN (k={best_k}, {best_weights}, p={best_p})":
            make_pipeline(KNeighborsRegressor(n_neighbors=best_k, weights=best_weights, p=best_p)),
    }


val_rows = []
for name, model in candidate_models().items():
    model.fit(X_train, y_train)          # train only, so the comparison is fair
    row = {"model": name}
    row.update(regression_metrics(model, X_val, y_val))
    val_rows.append(row)

val_metrics = pd.DataFrame(val_rows).set_index("model")
val_metrics.round(4).to_csv(RESULTS_DIR / "validation_metrics.csv")
best_model_name = val_metrics["RMSE"].idxmin()
print("model selected on the validation set:", best_model_name)
val_metrics

# %%
X_trainval = pd.concat([X_train, X_val])
y_trainval = pd.concat([y_train, y_val])
print("refitting on train + validation:", X_trainval.shape)

final_models = candidate_models()

test_rows = []
for name, model in final_models.items():
    model.fit(X_trainval, y_trainval)
    row = {"model": name}
    row.update(regression_metrics(model, X_test, y_test))
    test_rows.append(row)

mean_pred = np.full(len(y_test), y_trainval.mean())
test_rows.append({"model": "Baseline (mean of train)",
                  "MAE": mean_absolute_error(y_test, mean_pred),
                  "RMSE": root_mean_squared_error(y_test, mean_pred),
                  "R2": r2_score(y_test, mean_pred)})

test_metrics = pd.DataFrame(test_rows).set_index("model").round(4)
test_metrics.to_csv(RESULTS_DIR / "test_metrics_setup_A.csv")
test_metrics

# %%
fig, axes = plt.subplots(1, len(final_models), figsize=(5 * len(final_models), 4.6), sharey=True)
for ax, (name, model) in zip(np.atleast_1d(axes), final_models.items()):
    y_pred = model.predict(X_test)
    ax.scatter(y_test, y_pred, alpha=0.55, s=28, edgecolors="white", linewidths=0.4)
    ax.plot([0, 20], [0, 20], "r--", linewidth=1.2, label="perfect prediction")
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    ax.set(title=f"{name}\nR2 = {r2:.3f} | MAE = {mae:.2f}",
           xlabel="actual G3", xlim=(-1, 21), ylim=(-1, 21))
    ax.legend(loc="upper left", fontsize=8)
np.atleast_1d(axes)[0].set_ylabel("predicted G3")
fig.suptitle("Predicted vs Actual on the test set (Setup A: all features)", y=1.04)
save_fig(fig, "09_predicted_vs_actual.png")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for name, model in list(final_models.items())[::2]:
    y_pred = model.predict(X_test)
    residuals = y_test - y_pred
    axes[0].scatter(y_pred, residuals, alpha=0.6, s=26, label=name)
    axes[1].hist(residuals, bins=25, alpha=0.6, label=name)
axes[0].axhline(0, color="red", ls="--")
axes[0].set(xlabel="predicted G3", ylabel="residual (actual - predicted)", title="Residual plot")
axes[0].legend(fontsize=8)
axes[1].set(xlabel="residual", ylabel="count", title="Residual distribution")
axes[1].legend(fontsize=8)
save_fig(fig, "10_residuals.png")

print("test rows with actual G3 == 0 :", int((y_test == 0).sum()))
print("mean residual on those rows   : %.2f"
      % (y_test[y_test == 0] - final_models["Linear Regression"].predict(X_test[y_test == 0])).mean())

# %% [markdown]
# ### 8. Setup C: exclude previous grades
# Use the same split, remove `G1` and `G2`, and retune KNN on validation data.
# Compare with Linear Regression to assess the remaining features.

# %%
NUMERIC_FEATURES_C = [c for c in NUMERIC_FEATURES if c not in ("G1", "G2")]
print("features used:", len(NUMERIC_FEATURES_C), "numeric +", len(CATEGORICAL_FEATURES), "categorical")


def tune_knn_on_validation(numeric_features, k_values=range(1, 41)):
    """Return the (k, weights, p) with the lowest validation RMSE for a given feature set."""
    rows = []
    for weights in ("uniform", "distance"):
        for p in (1, 2):
            for k in k_values:
                model = make_pipeline(KNeighborsRegressor(n_neighbors=k, weights=weights, p=p),
                                      numeric_features, CATEGORICAL_FEATURES)
                model.fit(X_train, y_train)
                rows.append({"k": k, "weights": weights, "p": p,
                             "val_RMSE": regression_metrics(model, X_val, y_val)["RMSE"]})
    out = pd.DataFrame(rows)
    best = out.loc[out["val_RMSE"].idxmin()]
    return out, int(best["k"]), str(best["weights"]), int(best["p"])


knn_results_C, best_k_C, best_weights_C, best_p_C = tune_knn_on_validation(NUMERIC_FEATURES_C)
knn_results_C.to_csv(RESULTS_DIR / "tuning_knn_setup_C.csv", index=False)
print("best KNN without G1/G2:", f"k={best_k_C}, weights={best_weights_C}, p={best_p_C}")

models_C = {
    "Linear Regression (no G1/G2)": make_pipeline(LinearRegression(), NUMERIC_FEATURES_C, CATEGORICAL_FEATURES),
    f"KNN (no G1/G2, k={best_k_C})": make_pipeline(
        KNeighborsRegressor(n_neighbors=best_k_C, weights=best_weights_C, p=best_p_C),
        NUMERIC_FEATURES_C, CATEGORICAL_FEATURES),
}

rows_C = []
for name, model in models_C.items():
    model.fit(X_trainval, y_trainval)
    row = {"model": name}
    row.update(regression_metrics(model, X_test, y_test))
    rows_C.append(row)

test_metrics_C = pd.DataFrame(rows_C).set_index("model").round(4)
test_metrics_C.to_csv(RESULTS_DIR / "test_metrics_setup_C.csv")
test_metrics_C

# %%
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
for ax, (name, model) in zip(axes, models_C.items()):
    y_pred = model.predict(X_test)
    ax.scatter(y_test, y_pred, alpha=0.55, s=28, color="#ed7d31", edgecolors="white", linewidths=0.4)
    ax.plot([0, 20], [0, 20], "r--", linewidth=1.2)
    ax.set(title=f"{name}\nR2 = {r2_score(y_test, y_pred):.3f} | "
                 f"MAE = {mean_absolute_error(y_test, y_pred):.2f}",
           xlabel="actual G3", xlim=(-1, 21), ylim=(-1, 21))
axes[0].set_ylabel("predicted G3")
fig.suptitle("Predicted vs Actual - Setup C (no previous grades)", y=1.04)
save_fig(fig, "11_predicted_vs_actual_setup_C.png")

# %% [markdown]
# Without previous grades, test R² falls to about 0.08-0.09.
# Background features explain little of the held-out variation under these models.

# %% [markdown]
# ### 9. Linear Regression with NumPy
# Implement mean squared error gradient descent with an intercept.
# Compare predictions with scikit-learn using identical transformed inputs.

# %%
class LinearRegressionGD:
    """Linear regression trained with batch gradient descent, NumPy only."""

    def __init__(self, learning_rate=0.05, n_iterations=4000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None          # one weight per feature
        self.bias = 0.0              # the intercept
        self.loss_history = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iterations):
            y_pred = X @ self.weights + self.bias
            error = y_pred - y
            grad_w = (2 / n_samples) * (X.T @ error)
            grad_b = (2 / n_samples) * error.sum()
            self.weights -= self.learning_rate * grad_w
            self.bias -= self.learning_rate * grad_b
            self.loss_history.append(float(np.mean(error ** 2)))
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.weights + self.bias


prep_scratch = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
X_trainval_mat = prep_scratch.fit_transform(X_trainval)
X_test_mat = prep_scratch.transform(X_test)

gd = LinearRegressionGD(learning_rate=0.05, n_iterations=4000).fit(X_trainval_mat, y_trainval)
sk = LinearRegression().fit(X_trainval_mat, y_trainval)

scratch_comparison = pd.DataFrame([
    {"implementation": "from scratch (gradient descent)",
     "MAE": mean_absolute_error(y_test, gd.predict(X_test_mat)),
     "RMSE": root_mean_squared_error(y_test, gd.predict(X_test_mat)),
     "R2": r2_score(y_test, gd.predict(X_test_mat))},
    {"implementation": "scikit-learn (closed form)",
     "MAE": mean_absolute_error(y_test, sk.predict(X_test_mat)),
     "RMSE": root_mean_squared_error(y_test, sk.predict(X_test_mat)),
     "R2": r2_score(y_test, sk.predict(X_test_mat))},
]).set_index("implementation").round(4)
scratch_comparison.to_csv(RESULTS_DIR / "bonus_scratch_vs_sklearn.csv")

print("largest difference between the two sets of PREDICTIONS: %.5f"
      % np.abs(gd.predict(X_test_mat) - sk.predict(X_test_mat)).max())
print("largest difference between the two weight vectors    : %.5f"
      % np.abs(gd.weights - sk.coef_).max())
scratch_comparison

# %%
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(gd.loss_history, color="#7030a0")
ax.set(xlabel="iteration", ylabel="training MSE", title="Gradient descent convergence")
save_fig(fig, "12_gradient_descent_loss.png")

# %% [markdown]
# The two implementations give nearly identical predictions.
# Redundant one-hot columns mean the coefficient vector is not uniquely identified,
# so compare predictions and metrics rather than requiring identical coefficients.

# %% [markdown]
# ### 10. Voting ensemble
# Average the selected Linear Regression and KNN predictions with equal weights.
# This additional experiment does not change the model selected on validation data.

# %%
ensemble = Pipeline([
    ("prep", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
    ("vote", VotingRegressor([
        ("linear", LinearRegression()),
        ("knn", KNeighborsRegressor(n_neighbors=best_k, weights=best_weights, p=best_p)),
    ])),
])
ensemble.fit(X_trainval, y_trainval)

ensemble_comparison = test_metrics.drop(index="Baseline (mean of train)").copy()
ensemble_comparison.loc["Voting (Linear + KNN)"] = regression_metrics(ensemble, X_test, y_test)
ensemble_comparison = ensemble_comparison.round(4)
ensemble_comparison.to_csv(RESULTS_DIR / "bonus_ensemble.csv")
ensemble_comparison

# %% [markdown]
# ### 11. Save models and input metadata
# Save complete fitted pipelines. Prediction code passes original columns without repeating scaling.
# Compute defaults and category choices from train + validation. Grade inputs permit 0-20.

# %%
print("shipping to the GUI:", best_model_name)

joblib.dump(final_models["Linear Regression"], MODELS_DIR / "part_a_linear_regression.joblib")
joblib.dump(final_models[f"KNN (k={best_k}, {best_weights}, p={best_p})"],
            MODELS_DIR / "part_a_knn_regressor.joblib")
joblib.dump(final_models[best_model_name], MODELS_DIR / "part_a_best_model.joblib")

feature_meta = {}
for col in NUMERIC_FEATURES:
    feature_meta[col] = {"type": "numeric",
                         "min": 0.0 if col in ("G1", "G2") else float(X_trainval[col].min()),
                         "max": 20.0 if col in ("G1", "G2") else float(X_trainval[col].max()),
                         "default": float(X_trainval[col].median())}
for col in CATEGORICAL_FEATURES:
    feature_meta[col] = {"type": "categorical",
                         "options": sorted(X_trainval[col].unique().tolist()),
                         "default": X_trainval[col].mode()[0]}

meta = {
    "part": "A - numerical regression",
    "target": {"name": TARGET, "description": "final grade of the course", "min": 0, "max": 20},
    "dataset": "UCI Student Performance (student-mat.csv + student-por.csv), 1044 rows",
    "random_state": RANDOM_STATE,
    "sklearn_version": sklearn.__version__,
    "best_model": best_model_name,
    "best_model_file": "models/part_a_best_model.joblib",
    "models": {
        "Linear Regression": "models/part_a_linear_regression.joblib",
        f"KNN (k={best_k}, weights={best_weights}, p={best_p})": "models/part_a_knn_regressor.joblib",
    },
    "input_order": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
    "features": feature_meta,
    "test_metrics": json.loads(test_metrics.to_json(orient="index")),
}
with open(MODELS_DIR / "part_a_model_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("saved:", [p.name for p in sorted(MODELS_DIR.glob("part_a_*"))])

# %%
loaded = joblib.load(MODELS_DIR / "part_a_best_model.joblib")
one_student = X_test.iloc[[0]]
print("input row:")
print(one_student[["G1", "G2", "studytime", "failures", "absences", "higher", "course"]].to_string(index=False))
print("\npredicted G3 :", round(float(loaded.predict(one_student)[0]), 2))
print("actual G3    :", int(y_test.iloc[0]))

manual_student = pd.DataFrame([{col: info["default"] for col, info in feature_meta.items()}])
print("\nprediction for an average student:", round(float(loaded.predict(manual_student)[0]), 2))

# %%
summary = pd.concat([
    test_metrics.assign(setup="A: all features"),
    test_metrics_C.assign(setup="C: without G1/G2"),
    ensemble_comparison.loc[["Voting (Linear + KNN)"]].assign(setup="A: bonus ensemble"),
    scratch_comparison.rename_axis("model").assign(setup="A: bonus from scratch"),
])[["setup", "MAE", "RMSE", "R2"]].round(4)
summary.to_csv(RESULTS_DIR / "all_results.csv")
summary

# %% [markdown]
# ### 12. Discussion
# Ridge has test RMSE about 1.51, compared with 1.52 for OLS and 2.11 for KNN.
# Its improvement over OLS is small. These results support grade prediction after `G2` is known.
# The background-only experiment performs substantially worse.
#
# KNN may be affected by irrelevant dimensions and its distance metric; these results alone
# do not isolate the cause of the performance gap. Equal-weight voting does not improve on Ridge.
# The NumPy implementation closely matches OLS predictions.
#
# Limitations include approximate student grouping, a small dataset from two schools,
# ordinal values treated as equally spaced, and unexplained zero grades.
# Future experiments could compare ordinal encodings, interactions and tree-based models,
# using validation data for selection and a new holdout for any revised final claims.
