import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

FEAT = r"C:\Users\moham\Downloads\CVProject\results\mohamed\features"
RES = r"C:\Users\moham\Downloads\CVProject\results\mohamed"
SEED = 42

def load(name):
    d = np.load(os.path.join(FEAT, f"{name}_features.npz"))
    return d["X_train"], d["y_train"], d["X_test"], d["y_test"]

def run(model_name, estimator, param_grid):
    """Tunes with 5-fold CV on train only, then evaluates once on test."""
    out_dir = os.path.join(RES, model_name)
    os.makedirs(out_dir, exist_ok=True)
    results, lines = {}, []

    for feat in ("hist", "gray_pca"):
        Xtr, ytr, Xte, yte = load(feat)
        pipe = Pipeline([("scale", StandardScaler()), ("clf", estimator)])
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        gs = GridSearchCV(pipe, param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
        gs.fit(Xtr, ytr)
        model_dir = os.path.join(RES, "saved_models", model_name)
        os.makedirs(model_dir, exist_ok=True)

        joblib.dump(
            gs.best_estimator_,
            os.path.join(model_dir, f"{feat}_model.pkl")
        )

        pred = gs.predict(Xte)
        acc = accuracy_score(yte, pred)
        f1 = f1_score(yte, pred, average="macro")
        cm = confusion_matrix(yte, pred)
        results[feat] = dict(cv=gs.best_score_, acc=acc, f1=f1, cm=cm)

        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(cm, display_labels=range(1, 7)).plot(ax=ax, colorbar=False)
        ax.set_title(f"{model_name} | {feat} | test acc {acc:.3f}")
        ax.set_xlabel("Predicted landmark"); ax.set_ylabel("True landmark")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"confusion_matrix_{feat}.png"), dpi=150)
        plt.close(fig)

        lines += [f"=== {feat} ===",
                  f"best params: {gs.best_params_}",
                  f"5-fold CV accuracy (train only): {gs.best_score_:.4f}",
                  f"test accuracy: {acc:.4f}  ({int(round(acc*len(yte)))}/{len(yte)})",
                  f"test macro-F1: {f1:.4f}",
                  "confusion matrix (rows=true, cols=predicted):", str(cm),
                  classification_report(yte, pred, digits=3), ""]

    # primary representation = best CV score (chosen without looking at test)
    best = max(results, key=lambda k: results[k]["cv"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(results[best]["cm"], display_labels=range(1, 7)).plot(ax=ax, colorbar=False)
    ax.set_title(f"{model_name} | {best} | test acc {results[best]['acc']:.3f}")
    ax.set_xlabel("Predicted landmark"); ax.set_ylabel("True landmark")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    header = [f"{model_name} results",
              f"Primary representation (highest CV accuracy): {best}",
              "Accuracy = correct / total test images. Macro-F1 = unweighted mean of per-class F1.",
              ""]
    with open(os.path.join(out_dir, "metrics.txt"), "w") as f:
        f.write("\n".join(header + lines))
    print("\n".join(header + lines))