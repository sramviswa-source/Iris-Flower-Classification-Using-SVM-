"""
Flask backend for Iris Flower Classification Using SVM.
Serves the interactive web frontend and exposes REST API endpoints for
prediction, kernel comparison, decision boundary visualization, model metrics,
and batch CSV classification.
"""

from pathlib import Path
import json
import os
import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

from train_model import train_and_export, MODEL_DIR, KERNELS, FEATURE_KEYS
from image_classifier import classify_image, load_image_bundle

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # 12 MB max image upload

# Ensure model artifacts exist before starting
if not (MODEL_DIR / "metadata.json").exists() or not (MODEL_DIR / "svm_rbf.pkl").exists():
    train_and_export()

IMAGE_BUNDLE = load_image_bundle()

with open(MODEL_DIR / "metadata.json", "r", encoding="utf-8") as f:
    METADATA = json.load(f)

SCALER = joblib.load(MODEL_DIR / "scaler.pkl")
MODELS = {}
for k in KERNELS:
    path = MODEL_DIR / f"svm_{k}.pkl"
    if path.exists():
        MODELS[k] = joblib.load(path)

TARGET_NAMES = METADATA["target_names"]
SAMPLES = METADATA["samples"]
X_ALL = np.array([s["values"] for s in SAMPLES], dtype=float)
Y_ALL = np.array([s["target"] for s in SAMPLES], dtype=int)
TRAIN_MASK = np.array([s["split"] == "train" for s in SAMPLES], dtype=bool)
FEATURE_MEANS = X_ALL.mean(axis=0)

SPECIES_INFO = {
    "setosa": {
        "common_name": "Bristle-Pointed Iris",
        "scientific_name": "Iris setosa",
        "description": (
            "Characterized by distinctly small, narrow petals and wide sepals. "
            "It is linearly separable from both versicolor and virginica in petal feature space."
        ),
        "color": "#4f6d9a",
        "image": "/static/images/setosa.jpg",
        "typical_range": "Petal length 1.0–1.9 cm · Petal width 0.1–0.6 cm",
    },
    "versicolor": {
        "common_name": "Harlequin Blue Flag",
        "scientific_name": "Iris versicolor",
        "description": (
            "Displays intermediate sepal and petal dimensions with intricate violet veining. "
            "It shares a narrow, slightly overlapping boundary with Iris virginica."
        ),
        "color": "#7b4ea3",
        "image": "/static/images/versicolor.jpg",
        "typical_range": "Petal length 3.0–5.1 cm · Petal width 1.0–1.8 cm",
    },
    "virginica": {
        "common_name": "Virginia Iris",
        "scientific_name": "Iris virginica",
        "description": (
            "Features the largest overall petal length and width among the three species, "
            "with elongated falls and a pronounced golden signal crest."
        ),
        "color": "#a83e72",
        "image": "/static/images/virginica.jpg",
        "typical_range": "Petal length 4.5–6.9 cm · Petal width 1.4–2.5 cm",
    },
}

# Cache 2D decision boundary grids keyed by (kernel, x_idx, y_idx)
BOUNDARY_CACHE = {}


def parse_measurements(payload):
    """Validate and extract the 4 Iris measurements in cm."""
    values = []
    for key in FEATURE_KEYS:
        if key not in payload:
            raise ValueError(f"Missing measurement: {key}")
        try:
            val = float(payload[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric value for {key}") from exc
        if not np.isfinite(val) or val <= 0 or val > 20:
            raise ValueError(f"{key} must be a positive number between 0.1 and 20 cm")
        values.append(val)
    return values


def predict_with_model(model, values):
    """Run a single prediction with calibrated probabilities and decision scores."""
    arr = np.array([values], dtype=float)
    scaled = SCALER.transform(arr)
    pred_idx = int(model.predict(scaled)[0])
    probs = model.predict_proba(scaled)[0]
    species = TARGET_NAMES[pred_idx]

    probabilities = {
        TARGET_NAMES[i]: round(float(probs[i]) * 100, 2)
        for i in range(len(TARGET_NAMES))
    }

    return {
        "class_index": pred_idx,
        "species": species,
        "confidence": round(float(probs[pred_idx]) * 100, 2),
        "probabilities": probabilities,
        "species_info": SPECIES_INFO[species],
    }


def compute_boundary(kernel: str, x_idx: int, y_idx: int, resolution: int = 80):
    """Compute a 2D SVM decision surface on the selected pair of features."""
    cache_key = (kernel, x_idx, y_idx, resolution)
    if cache_key in BOUNDARY_CACHE:
        return BOUNDARY_CACHE[cache_key]

    X_2d = X_ALL[:, [x_idx, y_idx]]
    X_2d_train = X_2d[TRAIN_MASK]
    y_train = Y_ALL[TRAIN_MASK]

    scaler_2d = StandardScaler()
    X_2d_train_scaled = scaler_2d.fit_transform(X_2d_train)

    clf_2d = SVC(kernel=kernel, C=1.0, gamma="scale", random_state=42)
    clf_2d.fit(X_2d_train_scaled, y_train)

    x_min = float(X_2d[:, 0].min()) - 0.5
    x_max = float(X_2d[:, 0].max()) + 0.5
    y_min = float(X_2d[:, 1].min()) - 0.5
    y_max = float(X_2d[:, 1].max()) + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = clf_2d.predict(scaler_2d.transform(grid)).reshape(resolution, resolution)

    # Identify support vectors in original 2D space
    sv_2d = scaler_2d.inverse_transform(clf_2d.support_vectors_)
    sv_points = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in sv_2d]

    train_acc = float((clf_2d.predict(X_2d_train_scaled) == y_train).mean())
    test_acc = float(
        (clf_2d.predict(scaler_2d.transform(X_2d[~TRAIN_MASK])) == Y_ALL[~TRAIN_MASK]).mean()
    )

    payload = {
        "kernel": kernel,
        "x_idx": x_idx,
        "y_idx": y_idx,
        "x_min": round(x_min, 3),
        "x_max": round(x_max, 3),
        "y_min": round(y_min, 3),
        "y_max": round(y_max, 3),
        "resolution": resolution,
        "grid": Z.astype(int).tolist(),
        "support_vectors": sv_points,
        "accuracy_2d_train": round(train_acc * 100, 2),
        "accuracy_2d_test": round(test_acc * 100, 2),
    }
    BOUNDARY_CACHE[cache_key] = payload
    return payload


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/metadata", methods=["GET"])
def api_metadata():
    return jsonify(
        {
            "dataset": METADATA["dataset"],
            "target_names": TARGET_NAMES,
            "feature_keys": FEATURE_KEYS,
            "feature_labels": METADATA["feature_labels"],
            "feature_stats": METADATA["feature_stats"],
            "default_kernel": METADATA["default_kernel"],
            "kernels": METADATA["kernels"],
            "presets": METADATA["presets"],
            "species_info": SPECIES_INFO,
            "samples": SAMPLES,
        }
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    body = request.get_json(silent=True) or {}
    kernel = str(body.get("kernel", "rbf")).lower()
    if kernel not in MODELS:
        return jsonify({"error": f"Unsupported kernel '{kernel}'. Choose from {KERNELS}."}), 400

    try:
        values = parse_measurements(body)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    primary = predict_with_model(MODELS[kernel], values)

    # Compare all 4 kernels on this exact flower measurement
    comparison = {}
    for k, mdl in MODELS.items():
        res = predict_with_model(mdl, values)
        comparison[k] = {
            "species": res["species"],
            "confidence": res["confidence"],
            "probabilities": res["probabilities"],
            "test_accuracy": METADATA["kernels"][k]["accuracy"],
        }

    return jsonify(
        {
            "input": dict(zip(FEATURE_KEYS, values)),
            "kernel": kernel,
            "kernel_accuracy": METADATA["kernels"][kernel]["accuracy"],
            "prediction": primary,
            "kernel_comparison": comparison,
        }
    )


@app.route("/api/boundary", methods=["GET"])
def api_boundary():
    kernel = str(request.args.get("kernel", "rbf")).lower()
    if kernel not in MODELS:
        return jsonify({"error": f"Unsupported kernel '{kernel}'."}), 400

    try:
        x_idx = int(request.args.get("x_idx", 2))
        y_idx = int(request.args.get("y_idx", 3))
    except ValueError:
        return jsonify({"error": "x_idx and y_idx must be integers in [0, 3]."}), 400

    if not (0 <= x_idx <= 3 and 0 <= y_idx <= 3) or x_idx == y_idx:
        return jsonify({"error": "Choose two distinct feature indices between 0 and 3."}), 400

    return jsonify(compute_boundary(kernel, x_idx, y_idx))


@app.route("/api/batch_predict", methods=["POST"])
def api_batch_predict():
    body = request.get_json(silent=True) or {}
    kernel = str(body.get("kernel", "rbf")).lower()
    rows = body.get("rows", [])

    if kernel not in MODELS:
        return jsonify({"error": f"Unsupported kernel '{kernel}'."}), 400
    if not isinstance(rows, list) or len(rows) == 0:
        return jsonify({"error": "Provide at least one measurement row."}), 400
    if len(rows) > 500:
        return jsonify({"error": "Maximum batch size is 500 rows."}), 400

    model = MODELS[kernel]
    results = []
    errors = []

    for i, row in enumerate(rows):
        try:
            values = parse_measurements(row)
            pred = predict_with_model(model, values)
            results.append(
                {
                    "row": i + 1,
                    "input": dict(zip(FEATURE_KEYS, values)),
                    "species": pred["species"],
                    "confidence": pred["confidence"],
                    "probabilities": pred["probabilities"],
                }
            )
        except ValueError as exc:
            errors.append({"row": i + 1, "error": str(exc)})

    summary = {name: 0 for name in TARGET_NAMES}
    for r in results:
        summary[r["species"]] += 1

    return jsonify(
        {
            "kernel": kernel,
            "total": len(rows),
            "succeeded": len(results),
            "failed": len(errors),
            "summary": summary,
            "results": results,
            "errors": errors,
        }
    )


@app.route("/api/image_predict", methods=["POST"])
def api_image_predict():
    kernel = "rbf"
    sample_name = None

    if request.files and "image" in request.files:
        file_obj = request.files["image"]
        kernel = str(request.form.get("kernel", "rbf")).lower()
        if not file_obj or not file_obj.filename:
            return jsonify({"error": "Please select an image file to upload."}), 400
        if kernel not in MODELS:
            return jsonify({"error": f"Unsupported kernel '{kernel}'."}), 400
        source = file_obj.stream
    else:
        body = request.get_json(silent=True) or {}
        kernel = str(body.get("kernel", "rbf")).lower()
        sample_name = str(body.get("sample", "")).lower()
        if kernel not in MODELS:
            return jsonify({"error": f"Unsupported kernel '{kernel}'."}), 400
        if sample_name not in SPECIES_INFO:
            return jsonify({"error": "Upload an image file or choose a valid sample name."}), 400
        source = BASE_DIR / "static" / "images" / f"{sample_name}.jpg"
        if not source.exists():
            return jsonify({"error": f"Sample image '{sample_name}' was not found."}), 404

    try:
        result = classify_image(source, kernel=kernel, bundle=IMAGE_BUNDLE)
    except Exception as exc:
        return jsonify({"error": f"Could not process image: {exc}"}), 400

    species = result["prediction"]["species"]
    result["prediction"]["species_info"] = SPECIES_INFO[species]
    result["source"] = sample_name or "upload"
    return jsonify(result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\nIris Flower Classifier (SVM) running at http://127.0.0.1:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
