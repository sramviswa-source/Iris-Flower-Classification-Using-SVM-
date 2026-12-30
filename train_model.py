"""
Train SVM models on the Iris dataset (mirroring Iris_Flower_Classification_Using_SVM.ipynb)
and export artifacts for the Flask web application.
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

KERNELS = ["rbf", "linear", "poly", "sigmoid"]
FEATURE_LABELS = [
    "Sepal Length (cm)",
    "Sepal Width (cm)",
    "Petal Length (cm)",
    "Petal Width (cm)",
]
FEATURE_KEYS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]


def train_and_export():
    iris = load_iris()
    X = iris.data
    y = iris.target
    target_names = [str(name) for name in iris.target_names]

    df = pd.DataFrame(X, columns=FEATURE_KEYS)
    df["target"] = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train all 4 kernels and collect evaluation metrics
    kernel_results = {}
    default_model = None

    for kernel in KERNELS:
        clf = SVC(
            kernel=kernel,
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=42,
        )
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)

        acc = float(accuracy_score(y_test, y_pred))
        cm = confusion_matrix(y_test, y_pred).tolist()
        report = classification_report(
            y_test,
            y_pred,
            target_names=target_names,
            output_dict=True,
        )

        kernel_results[kernel] = {
            "accuracy": round(acc * 100, 2),
            "accuracy_raw": acc,
            "confusion_matrix": cm,
            "classification_report": report,
            "support_vectors_count": int(clf.n_support_.sum()),
            "support_vectors_per_class": [int(v) for v in clf.n_support_],
        }

        joblib.dump(clf, MODEL_DIR / f"svm_{kernel}.pkl")
        if kernel == "rbf":
            default_model = clf

    # Save primary model and scaler matching the notebook's filenames
    joblib.dump(default_model, MODEL_DIR / "svm_model.pkl")
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")

    # Feature statistics for UI sliders & overview
    feature_stats = []
    for idx, (key, label) in enumerate(zip(FEATURE_KEYS, FEATURE_LABELS)):
        col = X[:, idx]
        feature_stats.append(
            {
                "index": idx,
                "key": key,
                "label": label,
                "min": round(float(col.min()), 2),
                "max": round(float(col.max()), 2),
                "mean": round(float(col.mean()), 2),
                "std": round(float(col.std()), 2),
                "slider_min": round(max(0.1, float(col.min()) - 0.5), 1),
                "slider_max": round(float(col.max()) + 0.5, 1),
            }
        )

    # Full dataset payload for interactive visualization (train/test tagged)
    # Reconstruct train/test indices with same split config
    all_indices = np.arange(len(X))
    train_idx, test_idx = train_test_split(
        all_indices,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    test_idx_set = set(int(i) for i in test_idx)

    samples = []
    for i in range(len(X)):
        samples.append(
            {
                "id": i,
                "values": [round(float(v), 2) for v in X[i]],
                "target": int(y[i]),
                "species": target_names[int(y[i])],
                "split": "test" if i in test_idx_set else "train",
            }
        )

    # Typical preset flowers (rounded class means + one realistic borderline sample)
    presets = [
        {
            "id": "setosa",
            "label": "Typical Setosa",
            "values": [5.1, 3.5, 1.4, 0.2],
            "note": "Notebook example (Cell 11)",
        },
        {
            "id": "versicolor",
            "label": "Typical Versicolor",
            "values": [5.9, 2.8, 4.3, 1.3],
            "note": "Balanced mid-size petals",
        },
        {
            "id": "virginica",
            "label": "Typical Virginica",
            "values": [6.8, 3.3, 6.0, 2.5],
            "note": "Notebook example (Cell 12)",
        },
        {
            "id": "borderline",
            "label": "Borderline Case",
            "values": [6.0, 2.7, 5.1, 1.6],
            "note": "Near Versicolor / Virginica boundary",
        },
    ]

    metadata = {
        "dataset": {
            "name": "UCI Iris Dataset (sklearn.datasets.load_iris)",
            "total_samples": int(len(X)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "missing_values": int(df.isnull().sum().sum()),
            "num_features": int(X.shape[1]),
            "test_size": 0.20,
            "random_state": 42,
            "class_counts": {
                target_names[i]: int((y == i).sum()) for i in range(len(target_names))
            },
        },
        "target_names": target_names,
        "feature_keys": FEATURE_KEYS,
        "feature_labels": FEATURE_LABELS,
        "feature_stats": feature_stats,
        "default_kernel": "rbf",
        "kernels": kernel_results,
        "presets": presets,
        "samples": samples,
    }

    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Saved model artifacts to:", MODEL_DIR)
    for k, info in kernel_results.items():
        print(f"  - {k:7s} kernel accuracy: {info['accuracy']:.2f}% (support vectors: {info['support_vectors_count']})")


if __name__ == "__main__":
    train_and_export()
