
import os
import numpy as np
from PIL import Image

DATASET_PATH = r"F:\college\semester5\ML\datasets\data-sets\flowers"
IMG_SIZE = (64, 64)
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp")
RANDOM_STATE = 42

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def out_path(filename):
    return os.path.join(BASE_DIR, filename)


def resize_image(img):
    img = img.convert("RGB")
    img = img.resize(IMG_SIZE)
    return np.array(img, dtype=np.uint8)


def extract_features(img_uint8):
    img = img_uint8.astype(np.float32)
    img = img / 255.0
    return img.ravel()


def prepare_new_image(pil_img, scaler, pca=None):
    feats = extract_features(resize_image(pil_img))
    feats = feats.reshape(1, -1)
    feats = scaler.transform(feats)

    if pca is not None:
        feats = pca.transform(feats)

    return feats
