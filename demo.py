
import csv
import json
import joblib
import numpy as np
from pathlib import Path
from collections import defaultdict
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path(__file__).resolve().parent

RESULTS = ROOT / "results"

KNN_DIR = RESULTS / "karim_elhenawy"
FEATURE_DIR = RESULTS / "mohamed" / "features"
MODEL_DIR = RESULTS / "mohamed" / "saved_models"


# --------------------------------------------------
# 1. Load dataset splits
# --------------------------------------------------

splits = pd.read_csv(KNN_DIR / "splits.csv")

train_df = splits[splits["split"] == "train"]
test_df = splits[splits["split"] == "test"]

test_df = test_df.sort_values(["landmark", "photo"])

train_gallery = set(train_df["filename"])

actual = dict(zip(test_df["filename"], test_df["landmark"]))

print("Test images:", len(test_df))
print("Training images:", len(train_df))


# --------------------------------------------------
# 2. KNN prediction
# --------------------------------------------------

with open(KNN_DIR / "chosen_params.json") as f:
    params = json.load(f)

k = params["k"]
rule = params["rule"]

scores = defaultdict(list)

with open(KNN_DIR / "scores.csv", newline="") as f:
    for row in csv.DictReader(f):
        if row["query_split"] == "test":
            scores[row["query"]].append((
                row["reference"],
                int(row["reference_landmark"]),
                int(row["num_good"]),
                int(row["num_ratio"])
            ))


def knn_predict(candidates, k, rule):
    top = sorted(
        candidates,
        key=lambda c: (-c[2], -c[3], c[0])
    )[:k]

    if not top:
        raise ValueError("No training reference matches found.")

    votes = defaultdict(float)
    total = defaultdict(int)

    for _, landmark, good, _ in top:
        votes[landmark] += 1 if rule == "majority" else good
        total[landmark] += good

    best = [
        lm for lm in votes
        if votes[lm] == max(votes.values())
    ]

    if len(best) > 1:
        best = [
            lm for lm in best
            if total[lm] == max(total[x] for x in best)
        ]

    if len(best) > 1:
        best = [
            next(lm for _, lm, _, _ in top if lm in best)
        ]

    return best[0]


knn_predictions = {}

for filename in actual:
    candidates = [
        c for c in scores[filename]
        if c[0] in train_gallery
    ]

    knn_predictions[filename] = knn_predict(
        candidates, k, rule
    )


# --------------------------------------------------
# 3. SVM and NN predictions
# --------------------------------------------------

def load_predictions(model_type, representation):

    feature_file = FEATURE_DIR / f"{representation}_features.npz"

    model_file = (
        MODEL_DIR / model_type /
        f"{representation}_model.pkl"
    )

    data = np.load(feature_file)

    X_test = data["X_test"]
    y_test = data["y_test"]
    test_paths = data["test_paths"]

    model = joblib.load(model_file)

    predictions = model.predict(X_test)

    result = {}

    for path, true_label, prediction in zip(
        test_paths, y_test, predictions
    ):
        filename = str(path).replace("\\", "/").split("/")[-1]

        if filename not in actual:
            raise ValueError(f"Unknown test image: {filename}")

        if int(true_label) != int(actual[filename]):
            raise ValueError(f"Label mismatch for {filename}")

        result[filename] = int(prediction)

    if set(result) != set(actual):
        raise ValueError(f"Missing test predictions: {model_type}, {representation}")

    return result


svm_hist = load_predictions("svm", "hist")
svm_gray = load_predictions("svm", "gray_pca")

nn_hist = load_predictions("neural_network", "hist")
nn_gray = load_predictions("neural_network", "gray_pca")


# --------------------------------------------------
# 4. Calculate accuracy
# --------------------------------------------------

all_predictions = {
    "SIFT-KNN": knn_predictions,
    "SVM-Hist": svm_hist,
    "SVM-Gray": svm_gray,
    "NN-Hist": nn_hist,
    "NN-Gray": nn_gray
}


def accuracy(predictions):
    correct = sum(
        predictions[name] == label
        for name, label in actual.items()
    )

    return correct, len(actual), correct / len(actual)


# --------------------------------------------------
# 5. Display predictions
# --------------------------------------------------

print("\n" + "=" * 85)
print("LANDMARK RECOGNITION DEMO")
print("=" * 85)

print(
    f"{'Image':<14}"
    f"{'Actual':<9}"
    f"{'KNN':<9}"
    f"{'SVM-Hist':<11}"
    f"{'SVM-Gray':<11}"
    f"{'NN-Hist':<11}"
    f"{'NN-Gray':<11}"
)

print("-" * 85)

for filename, label in actual.items():

    values = [predictions[filename] for predictions in all_predictions.values()]

    displays = [
        f"{p}{'*' if p != label else ''}"
        for p in values
    ]

    print(
        f"{filename:<14}"
        f"{label:<9}"
        f"{displays[0]:<9}"
        f"{displays[1]:<11}"
        f"{displays[2]:<11}"
        f"{displays[3]:<11}"
        f"{displays[4]:<11}"
    )


# --------------------------------------------------
# 6. Display accuracy comparison
# --------------------------------------------------

print("\n" + "=" * 55)
print("FINAL ACCURACY COMPARISON")
print("=" * 55)

for name, predictions in all_predictions.items():

    correct, total, acc = accuracy(predictions)

    print(
        f"{name:<15} "
        f"{correct}/{total:<8} "
        f"{acc * 100:.2f}%"
    )

print("\n* = Incorrect prediction")

print("\nDemo completed successfully.")


# --------------------------------------------------
# 7. Visual test image gallery
# --------------------------------------------------

data = np.load(FEATURE_DIR / "hist_features.npz")
test_paths = data["test_paths"]

image_paths = {
    Path(str(path)).name: Path(str(path))
    for path in test_paths
}

# Gallery: photographs only
fig, axes = plt.subplots(6, 5, figsize=(16, 20))

fig.suptitle(
    "LANDMARK RECOGNITION — TEST IMAGES",
    fontsize=20,
    fontweight="bold"
)

for ax, (filename, label) in zip(axes.flat, actual.items()):

    image_path = image_paths[filename]

    if not image_path.exists():
        image_path = ROOT / image_path

    img = Image.open(image_path).convert("RGB")

    ax.imshow(img)
    ax.set_title(
        f"{filename}\nActual Landmark: {label}",
        fontsize=10
    )
    ax.axis("off")

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()


# --------------------------------------------------
# 8. Separate prediction comparison table
# --------------------------------------------------

methods = list(all_predictions.keys())

fig, ax = plt.subplots(figsize=(14, 10))
ax.axis("off")

table_data = []

for filename, label in actual.items():

    row = [filename, label]

    for method in methods:
        prediction = all_predictions[method][filename]

        symbol = "✓" if prediction == label else "✗"
        row.append(f"{prediction} {symbol}")

    table_data.append(row)

columns = [
    "Image",
    "Actual",
    "SIFT-KNN",
    "SVM-Hist",
    "SVM-Gray",
    "NN-Hist",
    "NN-Gray"
]

table = ax.table(
    cellText=table_data,
    colLabels=columns,
    cellLoc="center",
    loc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.5)

# Color correct and incorrect predictions
for row_index, (filename, label) in enumerate(actual.items(), start=1):

    for col_index, method in enumerate(methods, start=2):

        prediction = all_predictions[method][filename]

        cell = table[(row_index, col_index)]

        if prediction == label:
            cell.set_facecolor("#D9EAD3")
        else:
            cell.set_facecolor("#F4CCCC")

ax.set_title(
    "MODEL PREDICTIONS — TEST SET",
    fontsize=18,
    fontweight="bold",
    pad=25
)

plt.tight_layout()
plt.show()




# --------------------------------------------------
# 9. Unknown-place detection demonstration
# --------------------------------------------------

UNKNOWN_CSV = RESULTS / "karim_elhenawy" / "unknown_detection.csv"

unknown_df = pd.read_csv(UNKNOWN_CSV)

print("\n" + "=" * 75)
print("UNKNOWN-PLACE DETECTION")
print("=" * 75)

print("\nEach image is tested twice:")
print("1. With its own landmark available in the gallery.")
print("2. With its own landmark removed from the gallery.")

print("\n" + "-" * 75)

for _, row in unknown_df.iterrows():

    print(f"\nImage: {row['test_image']}")
    print(f"Actual landmark: {row['true_landmark']}")

    print(
        f"Full gallery: "
        f"{row['best_score_full_gallery']} matches -> "
        f"{row['decision_full_gallery (should be known)']}"
    )

    print(
        f"Own landmark hidden: "
        f"{row['best_score_own_landmark_hidden']} matches -> "
        f"{row['decision_own_landmark_hidden (should be unknown place)']}"
    )


# --------------------------------------------------
# 10. Unknown-detection summary
# --------------------------------------------------

metrics_file = RESULTS / "karim_elhenawy" / "unknown_metrics.txt"

print("\n" + "=" * 75)
print("UNKNOWN-DETECTION PERFORMANCE")
print("=" * 75)

print(metrics_file.read_text())
