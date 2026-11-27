
import json
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from common import IMG_SIZE, RANDOM_STATE, out_path, extract_features

USE_PCA = True
PCA_VARIANCE = 0.95

data = np.load(out_path("images.npz"))

X = data["X"]
y = data["y"]
class_names = [str(c) for c in data["class_names"]]

print("Loaded:", X.shape, y.shape, class_names)

X_feat = np.array([extract_features(img) for img in X])

print("Features shape:", X_feat.shape)

X_train, X_temp, y_train, y_temp = train_test_split(
    X_feat,
    y,
    test_size=0.30,
    stratify=y,
    random_state=RANDOM_STATE
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=RANDOM_STATE
)

print(
    f"Train: {len(y_train)} | "
    f"Val: {len(y_val)} | "
    f"Test: {len(y_test)}"
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

pca = None

if USE_PCA:
    pca = PCA(
        n_components=PCA_VARIANCE,
        random_state=RANDOM_STATE
    )

    X_train = pca.fit_transform(X_train)
    X_val = pca.transform(X_val)
    X_test = pca.transform(X_test)

    print(
        f"PCA: {X_feat.shape[1]} -> "
        f"{pca.n_components_} features"
    )

np.savez_compressed(
    out_path("splits.npz"),
    X_train=X_train,
    X_val=X_val,
    X_test=X_test,
    y_train=y_train,
    y_val=y_val,
    y_test=y_test
)

joblib.dump(scaler, out_path("scaler.joblib"))

if pca is not None:
    joblib.dump(pca, out_path("pca.joblib"))

config = {
    "class_names": class_names,
    "img_size": list(IMG_SIZE),
    "use_pca": USE_PCA,
    "n_features_final": int(X_train.shape[1]),
    "random_state": RANDOM_STATE,
}

with open(out_path("config.json"), "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2, ensure_ascii=False)

print("\nSaved: splits.npz, scaler.joblib, pca.joblib, config.json")

print(
    "Final shapes ->",
    X_train.shape,
    X_val.shape,
    X_test.shape
)
