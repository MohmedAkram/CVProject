import os, json
import numpy as np
import cv2
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from dataset_split import load_split

OUT = r"C:\Users\moham\Downloads\CVProject\results\mohamed\features"
HIST_BINS = (8, 8, 8)
GRAY_SIZE = (64, 64)
PCA_COMPONENTS = 50
SEED = 42

def hsv_hist(path):
    img = cv2.imread(path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, HIST_BINS,
                     [0, 180, 0, 256, 0, 256]).flatten()
    h /= h.sum()
    return np.sqrt(h)  # Hellinger-style normalization

def gray_pixels(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, GRAY_SIZE, interpolation=cv2.INTER_AREA)
    return img.astype(np.float32).flatten() / 255.0

def build(name, train, test):
    fn = hsv_hist if name == "hist" else gray_pixels
    Xtr = np.array([fn(p) for p, _ in train])
    Xte = np.array([fn(p) for p, _ in test])
    ytr = np.array([l for _, l in train])
    yte = np.array([l for _, l in test])

    if name == "gray_pca":
        tf = make_pipeline(StandardScaler(),
                           PCA(n_components=PCA_COMPONENTS, random_state=SEED))
        tf.fit(Xtr)                      # train only
        Xtr, Xte = tf.transform(Xtr), tf.transform(Xte)
        joblib.dump(tf, os.path.join(OUT, "gray_pca_transform.joblib"))

    np.savez(os.path.join(OUT, f"{name}_features.npz"),
             X_train=Xtr, y_train=ytr, X_test=Xte, y_test=yte,
             train_paths=[p for p, _ in train], test_paths=[p for p, _ in test])
    print(f"{name}: train {Xtr.shape}, test {Xte.shape}")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    train, test = load_split()
    for name in ("hist", "gray_pca"):
        build(name, train, test)
    with open(os.path.join(OUT, "feature_config.json"), "w") as f:
        json.dump({"hist_bins": HIST_BINS, "gray_size": GRAY_SIZE,
                   "pca_components": PCA_COMPONENTS, "seed": SEED}, f, indent=2)