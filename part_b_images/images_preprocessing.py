
import os
import hashlib
import random
from collections import Counter, defaultdict

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from common import DATASET_PATH, VALID_EXT, RANDOM_STATE, out_path, resize_image

REMOVE_DUPLICATES = True
N_SAMPLES = 4

assert os.path.isdir(DATASET_PATH), f"Path does not exist: {DATASET_PATH}"

class_names = sorted(
    d for d in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, d))
)

class2idx = {name: i for i, name in enumerate(class_names)}

X = []
y = []
paths = []
sizes = []
non_image_files = []
corrupted_files = []
hash_to_files = defaultdict(list)

for cls in class_names:
    cls_path = os.path.join(DATASET_PATH, cls)

    for fname in sorted(os.listdir(cls_path)):
        fpath = os.path.join(cls_path, fname)

        if not os.path.isfile(fpath):
            continue

        if not fname.lower().endswith(VALID_EXT):
            non_image_files.append(fpath)
            continue

        try:
            with Image.open(fpath) as img:
                img.verify()

            with Image.open(fpath) as img:
                orig_size = img.size
                arr = resize_image(img)

        except Exception as e:
            corrupted_files.append((fpath, str(e)))
            continue

        with open(fpath, "rb") as f:
            file_hash = hashlib.md5(f.read()).hexdigest()

        hash_to_files[file_hash].append(fpath)

        X.append(arr)
        y.append(class2idx[cls])
        paths.append(fpath)
        sizes.append(orig_size)

X = np.array(X)
y = np.array(y)

print("\nImages loaded:", len(X))
print("Non-image files:", len(non_image_files))
print("Corrupted images:", len(corrupted_files))

for p, err in corrupted_files[:10]:
    print("   -", p, "->", err)

duplicates = [files for files in hash_to_files.values() if len(files) > 1]
n_extra = sum(len(files) - 1 for files in duplicates)

print("Duplicate groups:", len(duplicates), "| extra copies:", n_extra)

if REMOVE_DUPLICATES and n_extra > 0:
    to_remove = set()

    for files in duplicates:
        to_remove.update(files[1:])

    keep = np.array([p not in to_remove for p in paths])

    X = X[keep]
    y = y[keep]
    paths = [p for p, k in zip(paths, keep) if k]
    sizes = [s for s, k in zip(sizes, keep) if k]

    print("After removing duplicates:", X.shape)

assert len(X) == len(y) == len(paths) == len(sizes)

class_counts = {
    cls: int(np.sum(y == i))
    for i, cls in enumerate(class_names)
}

print("\nImages per class:", class_counts)

ratio = max(class_counts.values()) / min(class_counts.values())

print(
    f"Max/Min ratio: {ratio:.2f} ->",
    "Balanced" if ratio <= 1.3 else "Imbalanced"
)

size_counts = Counter(sizes)

print("Unique original sizes:", len(size_counts))
print("Most common sizes:", size_counts.most_common(5))

plt.figure(figsize=(8, 5))

bars = plt.bar(
    class_counts.keys(),
    class_counts.values(),
    color="steelblue"
)

plt.bar_label(bars)
plt.axhline(
    len(X) / len(class_names),
    color="red",
    linestyle="--",
    label="Mean"
)

plt.title("Number of Images per Class")
plt.xlabel("Class")
plt.ylabel("Number of Images")
plt.legend()
plt.tight_layout()
plt.savefig(out_path("class_distribution.png"), dpi=150)
plt.show()

random.seed(RANDOM_STATE)

fig, axes = plt.subplots(
    len(class_names),
    N_SAMPLES,
    figsize=(3 * N_SAMPLES, 3 * len(class_names))
)

for row, cls in enumerate(class_names):
    idxs = np.where(y == row)[0]

    chosen = random.sample(
        list(idxs),
        min(N_SAMPLES, len(idxs))
    )

    for col in range(N_SAMPLES):
        ax = axes[row, col]
        ax.axis("off")

        if col < len(chosen):
            ax.imshow(X[chosen[col]])

            if col == 0:
                ax.set_title(
                    cls,
                    fontsize=12,
                    loc="left",
                    fontweight="bold"
                )

plt.suptitle("Sample Images per Class (after Resize)", fontsize=14)
plt.tight_layout()
plt.savefig(out_path("sample_images.png"), dpi=150)
plt.show()

np.savez_compressed(
    out_path("images.npz"),
    X=X,
    y=y,
    class_names=np.array(class_names)
)

print("\nSaved: images.npz")
