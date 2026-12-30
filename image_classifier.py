"""
Image-based Iris Flower Classifier using SVM (Pillow + NumPy + scikit-learn).

Important Note:
The notebook's original SVM predicts from 4 tabular measurements (in cm).
This companion SVM classifier extracts botanical visual features (petal HSV hue
distribution, color moments, yellow crest ratio, veining gradient energy, and
foreground geometry) so users can upload a flower photograph directly and get
a predicted Iris species using the same 4 SVM kernels (rbf, linear, poly, sigmoid).
"""

from pathlib import Path
import io
import json
import joblib
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
IMAGES_DIR = BASE_DIR / "static" / "images"
MODEL_DIR.mkdir(exist_ok=True)

KERNELS = ["rbf", "linear", "poly", "sigmoid"]
TARGET_NAMES = ["setosa", "versicolor", "virginica"]
REFERENCE_IMAGES = {
    "setosa": IMAGES_DIR / "setosa.jpg",
    "versicolor": IMAGES_DIR / "versicolor.jpg",
    "virginica": IMAGES_DIR / "virginica.jpg",
}


def rgb_to_hsv_np(rgb_01: np.ndarray):
    """Vectorized RGB [0..1] -> HSV (H in [0..360), S in [0..1], V in [0..1])."""
    r, g, b = rgb_01[..., 0], rgb_01[..., 1], rgb_01[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    v = maxc
    delta = maxc - minc

    s = np.where(maxc > 1e-6, delta / np.maximum(maxc, 1e-6), 0.0)

    h = np.zeros_like(maxc)
    nonzero = delta > 1e-6
    inv_delta = np.where(nonzero, 1.0 / np.maximum(delta, 1e-6), 0.0)

    r_mask = nonzero & (maxc == r)
    g_mask = nonzero & (maxc == g) & ~r_mask
    b_mask = nonzero & ~r_mask & ~g_mask

    h[r_mask] = ((g[r_mask] - b[r_mask]) * inv_delta[r_mask]) % 6.0
    h[g_mask] = ((b[g_mask] - r[g_mask]) * inv_delta[g_mask]) + 2.0
    h[b_mask] = ((r[b_mask] - g[b_mask]) * inv_delta[b_mask]) + 4.0
    h = (h * 60.0) % 360.0
    return h, s, v


def load_pil_image(source) -> Image.Image:
    """Open an image from a path, bytes, or file-like stream with EXIF rotation applied."""
    if isinstance(source, (str, Path)):
        img = Image.open(source)
    elif isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source))
    else:
        img = Image.open(source)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((256, 256), Image.Resampling.LANCZOS)
    return img


def extract_visual_features(img: Image.Image):
    """
    Extract a 32-dim botanical feature vector and human-readable visual summary
    from a flower photograph.
    """
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h_img, w_img, _ = arr.shape

    # Estimate border background color
    border = np.concatenate(
        [
            arr[: max(2, h_img // 14), :, :].reshape(-1, 3),
            arr[-max(2, h_img // 14) :, :, :].reshape(-1, 3),
            arr[:, : max(2, w_img // 14), :].reshape(-1, 3),
            arr[:, -max(2, w_img // 14) :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_color = np.median(border, axis=0)
    dist_bg = np.linalg.norm(arr - bg_color[None, None, :], axis=2)

    h, s, v = rgb_to_hsv_np(arr)

    # Combine distance-from-background and saturation to isolate the flower
    fg_mask = (dist_bg > 0.14) | ((s > 0.28) & (dist_bg > 0.08))
    if fg_mask.sum() < (h_img * w_img * 0.02):
        # Fallback for busy / low-contrast backgrounds: use center region
        cy0, cy1 = h_img // 5, (4 * h_img) // 5
        cx0, cx1 = w_img // 5, (4 * w_img) // 5
        fg_mask = np.zeros((h_img, w_img), dtype=bool)
        fg_mask[cy0:cy1, cx0:cx1] = True

    # Separate green stem/foliage and yellow crest vs primary petal pixels
    green_mask = fg_mask & (h >= 68) & (h <= 160) & (s > 0.16)
    yellow_mask = fg_mask & (h >= 34) & (h < 68) & (s > 0.28) & (v > 0.35)
    petal_mask = fg_mask & ~green_mask & (s > 0.10)
    if petal_mask.sum() < 40:
        petal_mask = fg_mask & ~green_mask
    if petal_mask.sum() < 20:
        petal_mask = fg_mask

    petal_rgb = arr[petal_mask]
    petal_h = h[petal_mask]
    petal_s = s[petal_mask]
    petal_v = v[petal_mask]

    # 1. Weighted 12-bin hue histogram across petal pixels
    weights = np.clip(petal_s, 0.05, 1.0)
    hue_hist, _ = np.histogram(petal_h, bins=12, range=(0.0, 360.0), weights=weights)
    hue_hist = hue_hist / (hue_hist.sum() + 1e-6)

    # 2. RGB color moments on petals (mean + std)
    rgb_mean = petal_rgb.mean(axis=0)
    rgb_std = petal_rgb.std(axis=0)

    # 3. Saturation & value stats on petals
    sv_stats = np.array(
        [petal_s.mean(), petal_s.std(), petal_v.mean(), petal_v.std()], dtype=np.float32
    )

    # 4. Botanical color ratios across foreground
    fg_count = float(max(fg_mask.sum(), 1))
    blue_violet_mask = fg_mask & (h >= 210) & (h < 278) & (s > 0.12)
    magenta_plum_mask = fg_mask & (((h >= 278) & (h <= 352)) | (h < 18)) & (s > 0.12)

    blue_violet_ratio = float(blue_violet_mask.sum() / fg_count)
    magenta_plum_ratio = float(magenta_plum_mask.sum() / fg_count)
    yellow_crest_ratio = float(yellow_mask.sum() / fg_count)
    green_stem_ratio = float(green_mask.sum() / fg_count)

    # 5. Shape & spatial layout
    ys, xs = np.where(fg_mask)
    fg_area_ratio = float(fg_mask.sum() / (h_img * w_img))
    bbox_h = float(ys.max() - ys.min() + 1) if len(ys) else float(h_img)
    bbox_w = float(xs.max() - xs.min() + 1) if len(xs) else float(w_img)
    bbox_aspect = float(bbox_w / max(bbox_h, 1.0))
    centroid_y = float(ys.mean() / h_img) if len(ys) else 0.5

    # 6. Petal veining / texture gradient energy
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    gy, gx = np.gradient(gray)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    fg_grad = grad_mag[petal_mask]
    grad_mean = float(fg_grad.mean())
    grad_std = float(fg_grad.std())
    lum_contrast = float(np.percentile(gray[petal_mask], 90) - np.percentile(gray[petal_mask], 10))

    vector = np.concatenate(
        [
            hue_hist.astype(np.float32),
            rgb_mean.astype(np.float32),
            rgb_std.astype(np.float32),
            sv_stats,
            np.array(
                [
                    blue_violet_ratio,
                    magenta_plum_ratio,
                    yellow_crest_ratio,
                    green_stem_ratio,
                    fg_area_ratio,
                    bbox_aspect,
                    centroid_y,
                    grad_mean,
                    grad_std,
                    lum_contrast,
                ],
                dtype=np.float32,
            ),
        ]
    )

    # Dominant petal swatch (median of saturated petal pixels)
    sat_mask = petal_s >= np.percentile(petal_s, 45)
    dom_rgb_01 = np.median(petal_rgb[sat_mask], axis=0) if sat_mask.any() else rgb_mean
    dom_rgb_255 = [int(round(float(np.clip(c, 0, 1) * 255))) for c in dom_rgb_01]
    dom_hex = "#{:02x}{:02x}{:02x}".format(*dom_rgb_255)

    # Simple Iris-likeness check for honest UX warning
    iris_hue_ratio = float(blue_violet_ratio + magenta_plum_ratio + (yellow_crest_ratio * 0.5))
    summary = {
        "dominant_hex": dom_hex,
        "dominant_rgb": dom_rgb_255,
        "blue_violet_pct": round(blue_violet_ratio * 100, 1),
        "magenta_plum_pct": round(magenta_plum_ratio * 100, 1),
        "yellow_crest_pct": round(yellow_crest_ratio * 100, 1),
        "green_stem_pct": round(green_stem_ratio * 100, 1),
        "mean_saturation_pct": round(float(petal_s.mean()) * 100, 1),
        "veining_energy": round(grad_mean * 100, 1),
        "foreground_pct": round(fg_area_ratio * 100, 1),
        "iris_hue_pct": round(min(100.0, iris_hue_ratio * 100), 1),
        "width": int(w_img),
        "height": int(h_img),
    }

    return vector, summary


def augment_image(img: Image.Image, rng: np.random.Generator, count: int = 44):
    """Generate realistic lighting, crop, rotation, and background-shifted variants."""
    yield img
    yield ImageOps.mirror(img)

    w, h = img.size
    for _ in range(count - 2):
        aug = img.copy()

        # Random horizontal flip
        if rng.random() < 0.5:
            aug = ImageOps.mirror(aug)

        # Mild rotation with clean border fill
        if rng.random() < 0.7:
            angle = float(rng.uniform(-16, 16))
            bg_fill = tuple(int(np.clip(c, 220, 250)) for c in rng.normal(244, 6, 3))
            aug = aug.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=bg_fill)

        # Random slight crop / zoom
        if rng.random() < 0.75:
            margin_x = int(w * rng.uniform(0.0, 0.14))
            margin_y = int(h * rng.uniform(0.0, 0.14))
            shift_x = int(rng.uniform(-margin_x // 2, margin_x // 2)) if margin_x > 1 else 0
            shift_y = int(rng.uniform(-margin_y // 2, margin_y // 2)) if margin_y > 1 else 0
            left = max(0, margin_x + shift_x)
            top = max(0, margin_y + shift_y)
            right = min(w, w - margin_x + shift_x)
            bottom = min(h, h - margin_y + shift_y)
            if right - left > w // 2 and bottom - top > h // 2:
                aug = aug.crop((left, top, right, bottom)).resize((w, h), Image.Resampling.BILINEAR)

        # Brightness, contrast, and saturation variations (indoor/outdoor lighting)
        aug = ImageEnhance.Brightness(aug).enhance(float(rng.uniform(0.80, 1.22)))
        aug = ImageEnhance.Contrast(aug).enhance(float(rng.uniform(0.82, 1.22)))
        aug = ImageEnhance.Color(aug).enhance(float(rng.uniform(0.76, 1.26)))

        # Subtle white-balance shift
        if rng.random() < 0.65:
            arr = np.asarray(aug, dtype=np.float32)
            gains = rng.uniform(0.92, 1.08, size=(1, 1, 3)).astype(np.float32)
            arr = np.clip(arr * gains, 0, 255).astype(np.uint8)
            aug = Image.fromarray(arr)

        # Occasional mild blur or sensor noise
        if rng.random() < 0.25:
            aug = aug.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 1.1))))
        if rng.random() < 0.35:
            arr = np.asarray(aug, dtype=np.float32)
            arr = np.clip(arr + rng.normal(0, float(rng.uniform(1.5, 5.5)), arr.shape), 0, 255).astype(
                np.uint8
            )
            aug = Image.fromarray(arr)

        yield aug


def train_image_models():
    """Train companion image SVM models for all 4 kernels and save them to model/."""
    rng = np.random.default_rng(42)
    X_list = []
    y_list = []

    for class_idx, species in enumerate(TARGET_NAMES):
        ref_path = REFERENCE_IMAGES[species]
        if not ref_path.exists():
            raise FileNotFoundError(f"Missing reference image: {ref_path}")
        ref_img = load_pil_image(ref_path)
        for aug in augment_image(ref_img, rng, count=48):
            vec, _ = extract_visual_features(aug)
            X_list.append(vec)
            y_list.append(class_idx)

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Save class centroids in scaled space for out-of-distribution confidence warnings
    centroids = []
    spreads = []
    for class_idx in range(len(TARGET_NAMES)):
        cls_pts = X_scaled[y == class_idx]
        c = cls_pts.mean(axis=0)
        dists = np.linalg.norm(cls_pts - c[None, :], axis=1)
        centroids.append(c.tolist())
        spreads.append(float(np.percentile(dists, 95)))

    joblib.dump(scaler, MODEL_DIR / "image_scaler.pkl")

    for kernel in KERNELS:
        clf = SVC(
            kernel=kernel,
            C=1.5,
            gamma="scale",
            probability=True,
            random_state=42,
        )
        clf.fit(X_scaled, y)
        joblib.dump(clf, MODEL_DIR / f"image_svm_{kernel}.pkl")

    meta = {
        "feature_dim": int(X.shape[1]),
        "num_augmented_samples": int(len(X)),
        "samples_per_class": int(len(X) // len(TARGET_NAMES)),
        "target_names": TARGET_NAMES,
        "centroids": centroids,
        "spreads": spreads,
        "note": (
            "Visual SVM trained on color, HSV hue distribution, yellow signal crest, "
            "veining texture, and foreground geometry extracted from the 3 Iris reference specimens."
        ),
    }
    with open(MODEL_DIR / "image_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Saved image SVM models to:", MODEL_DIR)
    print(f"  - Feature dim: {X.shape[1]} | Augmented samples: {len(X)}")
    return meta


def load_image_bundle():
    """Load (or train on first run) the image SVM bundle."""
    if not (MODEL_DIR / "image_meta.json").exists() or not (MODEL_DIR / "image_svm_rbf.pkl").exists():
        train_image_models()

    with open(MODEL_DIR / "image_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    scaler = joblib.load(MODEL_DIR / "image_scaler.pkl")
    models = {k: joblib.load(MODEL_DIR / f"image_svm_{k}.pkl") for k in KERNELS}
    return models, scaler, meta


def classify_image(source, kernel: str, bundle=None):
    """Classify a flower image across the requested kernel plus 4-kernel comparison."""
    models, scaler, meta = bundle if bundle is not None else load_image_bundle()
    kernel = kernel if kernel in models else "rbf"

    img = load_pil_image(source)
    vec, visual_summary = extract_visual_features(img)
    scaled = scaler.transform(vec.reshape(1, -1))

    # Distance to nearest Iris reference cluster centroid
    centroids = np.array(meta["centroids"], dtype=np.float32)
    spreads = np.array(meta["spreads"], dtype=np.float32)
    dists = np.linalg.norm(centroids - scaled[0][None, :], axis=1)
    min_dist = float(dists.min())
    nearest_spread = float(max(spreads[int(np.argmin(dists))], 1.0))
    similarity_ratio = min_dist / nearest_spread

    # Flag images that visually look far outside typical Iris flower colors/structure
    low_match_warning = None
    if visual_summary["iris_hue_pct"] < 12.0 and visual_summary["mean_saturation_pct"] < 20.0:
        low_match_warning = (
            "Very little blue, violet, or magenta petal pigment was detected. "
            "Make sure the photo clearly shows an Iris flower."
        )
    elif similarity_ratio > 2.35:
        low_match_warning = (
            "This photo looks fairly different from the reference Iris specimens "
            "(lighting, background, or flower species may differ). Treat this prediction as an estimate."
        )

    def run_single(k):
        mdl = models[k]
        pred_idx = int(mdl.predict(scaled)[0])
        probs = mdl.predict_proba(scaled)[0]
        species = TARGET_NAMES[pred_idx]
        return {
            "class_index": pred_idx,
            "species": species,
            "confidence": round(float(probs[pred_idx]) * 100, 2),
            "probabilities": {
                TARGET_NAMES[i]: round(float(probs[i]) * 100, 2)
                for i in range(len(TARGET_NAMES))
            },
        }

    primary = run_single(kernel)
    comparison = {k: run_single(k) for k in KERNELS}

    return {
        "kernel": kernel,
        "prediction": primary,
        "kernel_comparison": comparison,
        "visual_summary": visual_summary,
        "similarity_score": round(max(5.0, min(100.0, (1.0 / (1.0 + max(0.0, similarity_ratio - 0.55) * 0.55)) * 100)), 1),
        "warning": low_match_warning,
        "model_note": meta["note"],
    }


if __name__ == "__main__":
    train_image_models()
