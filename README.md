# Iris Herbarium — Iris Flower Classification Using SVM

An interactive web frontend and Flask REST API built from [`Iris_Flower_Classification_Using_SVM.ipynb`](Iris_Flower_Classification_Using_SVM.ipynb).

## Features

- **Live Flower Classifier**: Synchronized sliders and numeric inputs for sepal length, sepal width, petal length, and petal width (`cm`) with instant predictions, calibrated class probabilities, botanical specimen photography, and quick sample presets.
- **SVM Kernel Switcher**: Compare `rbf` (96.67%), `linear` (100.00%), `poly` (90.00%), and `sigmoid` (90.00%) kernels side-by-side on any flower measurement.
- **2D Decision Boundary Explorer**: Interactive HTML5 Canvas scatter plot of all 150 Iris samples with live crosshair pin, toggleable SVM decision regions, support vector highlights, train/test split markers, axis selector, and hover tooltips.
- **Model Insights**: KPI summary, clickable kernel accuracy comparison, confusion matrix heatmap, full classification report, and dataset statistics.
- **Batch CSV Prediction**: Upload or paste CSV rows to classify multiple flowers at once and export predictions to CSV.

## Quick Start

```powershell
# 1. Install dependencies (already present if using the same Python env)
pip install -r requirements.txt

# 2. (Optional) Re-train models and regenerate metadata.json
python train_model.py

# 3. Start the web app
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

> If `python` is not on your Windows PATH, run it with the full path to your installed interpreter (for example `& "C:\Users\Ram Viswa\AppData\Local\Python\bin\python.exe" app.py`).

## Project Structure

```text
├── Iris_Flower_Classification_Using_SVM.ipynb
├── train_model.py          # Trains RBF, Linear, Poly & Sigmoid SVMs and saves artifacts
├── app.py                  # Flask server & REST API
├── requirements.txt
├── model/
│   ├── svm_model.pkl       # Primary RBF SVM model (notebook default)
│   ├── svm_*.pkl           # Models for rbf, linear, poly, sigmoid kernels
│   ├── scaler.pkl          # Fitted StandardScaler
│   └── metadata.json       # Evaluation metrics, dataset profile & samples
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    ├── js/app.js
    └── images/
        ├── setosa.jpg
        ├── versicolor.jpg
        └── virginica.jpg
```

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/metadata` | Dataset summary, feature stats, kernel metrics, presets, and samples |
| `POST` | `/api/predict` | Classify a single flower and compare all 4 SVM kernels |
| `GET` | `/api/boundary` | Compute 2D SVM decision surface and support vectors for a feature pair |
| `POST` | `/api/batch_predict` | Classify up to 500 rows in one request |
