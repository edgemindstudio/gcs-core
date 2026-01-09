# gcs-score/gcs_core/val_common.py
"""
Unified evaluation utilities for comparing generative models on cybersecurity image data.
"""

from __future__ import annotations
from typing import Callable, Dict, Optional, Tuple, List

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score,
    average_precision_score, roc_curve, precision_recall_fscore_support
)
from sklearn.utils.class_weight import compute_class_weight
from scipy.linalg import sqrtm
from scipy.stats import entropy
from tensorflow.keras import layers, models, optimizers
from pathlib import Path
from datetime import datetime, timezone

# Optional: flattened writer (kept import; function is *not* required for normal flow)
from scripts.eval_write_summary import write_phase2_summary  # noqa: F401


# ======================================================================================
# 0) Repro / basic utilities
# ======================================================================================

def set_global_seed(seed: int = 42) -> None:
    """
    Set RNG seeds for reproducibility across NumPy and TensorFlow.

    Why this matters:
    - Your evaluation pipeline trains a small CNN (downstream utility metrics),
      samples per-class subsets for FID/cFID, and may use TF ops.
    - Without consistent seeding, metrics can vary between runs.

    Notes:
    - This does *not* guarantee perfect determinism on all systems (TF can still be
      nondeterministic depending on kernels / threading), but it greatly reduces variance.
    """
    np.random.seed(seed)
    try:
        tf.random.set_seed(seed)
    except Exception:
        # If TF is unavailable or fails for any reason, continue without crashing.
        pass


def to_01_hwc(x: np.ndarray, img_shape: Tuple[int, int, int]) -> np.ndarray:
    """
    Normalize an image batch to float32 in [0, 1] and ensure shape is (N, H, W, C).

    Accepted input formats:
    - (N, H, W)          -> will be expanded to (N, H, W, 1)
    - (N, H, W, C)       -> returned as (N, H, W, C) after normalization
    - (H, W, C) or (H,W) -> treated as a single image and reshaped to (1, H, W, C)

    Normalization rules (auto-detect):
    - If max(x) > 1.5, assume uint8-like [0..255] and divide by 255.
    - Else if min(x) < 0.0, assume [-1..1] and map to [0..1] via (x+1)/2.
    - Else assume already in [0..1].

    Why this matters:
    - FID/KID with Inception expects images scaled to [0,1] before preprocessing.
    - Your utility CNN expects consistent (H,W,C) and numeric ranges.
    - Many of your generators output in [-1,1] (GAN-style) or [0,255] (saved PNGs).

    Safety:
    - We reshape to (-1, H, W, C) using the provided img_shape, which is how the rest
      of the pipeline standardizes shapes.
    """
    x = np.asarray(x)

    # If single image (H,W) or (H,W,C), add batch dimension
    if x.ndim == 2:
        x = x[None, ..., None]  # (1,H,W,1)
    elif x.ndim == 3:
        # Ambiguous: could be (N,H,W) or (H,W,C). We treat it as (N,H,W) by default
        # because your dataset and generators frequently use (N,H,W) for grayscale.
        x = x[..., None]  # -> (N,H,W,1)

    x = x.astype(np.float32, copy=False)

    x_min = float(np.min(x))
    x_max = float(np.max(x))

    # Auto-normalize based on detected range
    if x_max > 1.5:
        x = x / 255.0
    elif x_min < 0.0:
        x = (x + 1.0) / 2.0

    H, W, C = img_shape
    x = x.reshape((-1, H, W, C))
    return np.clip(x, 0.0, 1.0)


def onehot_to_int(y: np.ndarray) -> np.ndarray:
    """
    Convert labels to integer class ids.

    Accepted formats:
    - (N,) integer labels -> returned unchanged (cast to int)
    - (N, K) one-hot/probabilities -> argmax over axis=1
      (used by load_dataset_npy() which returns one-hot labels)

    Why this matters:
    - sklearn metrics (macro-F1, balanced accuracy, macro precision/recall)
      require integer class ids.
    - Class weight computation expects integer labels.

    Important:
    - If you pass probabilities instead of strict one-hot, argmax still works,
      but make sure the encoding corresponds to class order.
    """
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] > 1:
        return y.argmax(axis=1).astype(int, copy=False)
    return y.astype(int, copy=False)



# ======================================================================================
# 1) Generative metrics: FID / cFID / JS / KL / Diversity (+ optional domain-FID)
# ======================================================================================
#
# Purpose:
# - These metrics compare REAL vs SYNTHETIC image distributions (not labels).
# - They feed your summary JSON → normalize → JSONL → CSV pipeline.
#
# Key design choice:
# - We use InceptionV3 activations (pooling="avg") as a feature space for FID/cFID.
# - If Inception cannot load (e.g., missing TF/Keras config), we return None rather than crash,
#   allowing the rest of the pipeline to run (and show which metrics are missing).
#

_inception_model: Optional[tf.keras.Model] = None
_inception_ok = True  # once marked False, we stop trying to load (avoids repeated slow failures)


def _get_inception() -> Optional[tf.keras.Model]:
    """
    Lazy-load and cache an InceptionV3 backbone for feature extraction.

    Why caching matters:
    - FID/cFID/KID are often called many times across models/runs.
    - Loading Inception repeatedly is slow and wastes memory.

    Failure behavior:
    - If model creation fails once, _inception_ok is set False and we return None thereafter.
      This prevents repeated noisy exceptions in Slurm logs.
    """
    global _inception_model, _inception_ok

    if not _inception_ok:
        return None

    if _inception_model is None:
        try:
            _inception_model = tf.keras.applications.InceptionV3(
                include_top=False,    # no classification head
                pooling="avg",        # output is a 2048-d vector per image
                input_shape=(299, 299, 3),
            )
        except Exception:
            _inception_ok = False
            _inception_model = None

    return _inception_model


def _fid_from_activations(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute Fréchet distance between two sets of feature vectors.

    Inputs:
    - a: shape (N, D) activations for REAL images
    - b: shape (M, D) activations for SYNTH images

    Output:
    - FID score (lower is better, closer distributions)

    Notes:
    - Uses sqrtm of covariance product; may yield small imaginary parts due to numeric error.
      We drop imaginary components safely.
    """
    mu1, sig1 = a.mean(axis=0), np.cov(a, rowvar=False)
    mu2, sig2 = b.mean(axis=0), np.cov(b, rowvar=False)

    diff = mu1 - mu2

    covmean = sqrtm(sig1 @ sig2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    return float(diff @ diff + np.trace(sig1 + sig2 - 2.0 * covmean))


def fid_keras(real_01: np.ndarray, fake_01: np.ndarray) -> Optional[float]:
    """
    Compute FID using InceptionV3 pooled activations.

    Requirements:
    - Inputs must be scaled to [0,1] and shaped (N,H,W,C).
      Your to_01_hwc() ensures this upstream.

    Steps:
    1) Resize to (299,299)
    2) Convert grayscale → RGB
    3) Apply Inception preprocessing
    4) Extract pooled features
    5) Compute Fréchet distance in feature space
    """
    inc = _get_inception()
    if inc is None:
        return None

    # Resize to Inception input size
    real = tf.image.resize(real_01, (299, 299))
    fake = tf.image.resize(fake_01, (299, 299))

    # Inception expects 3 channels; convert grayscale to RGB
    real = tf.image.grayscale_to_rgb(real)
    fake = tf.image.grayscale_to_rgb(fake)

    # Preprocess for InceptionV3 (expects [0..255] scale input)
    real = tf.keras.applications.inception_v3.preprocess_input(real * 255.0)
    fake = tf.keras.applications.inception_v3.preprocess_input(fake * 255.0)

    # Extract features
    a = inc.predict(real, verbose=0)
    b = inc.predict(fake, verbose=0)

    return _fid_from_activations(a, b)


def fid_in_domain_embedding(
    real_01: np.ndarray,
    fake_01: np.ndarray,
    embed_fn: Callable[[np.ndarray], np.ndarray],
) -> Optional[float]:
    """
    Optional: FID computed in a domain-specific embedding space.

    Use case:
    - If you have a malware-domain feature extractor (e.g., a CNN trained on REAL),
      you can compute FID in that embedding instead of Inception features.

    Behavior:
    - embed_fn should map images -> feature vectors (N, D).
    - Returns None if embed_fn fails for any reason.
    """
    try:
        fr = embed_fn(real_01)
        ff = embed_fn(fake_01)
        return _fid_from_activations(fr, ff)
    except Exception:
        return None


def js_kl_on_pixels(
    real01: np.ndarray,
    fake01: np.ndarray,
    bins: int = 256,
    eps: float = 1e-8,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Compute distribution divergence directly in pixel space (histogram-based).

    - JS divergence: symmetric, bounded, stable for comparing distributions
    - KL divergence: asymmetric, can blow up if support mismatch (we use eps smoothing)

    Note:
    - These operate on flattened pixel intensities, ignoring spatial structure.
    - They are cheap and give quick sanity signals, but they are not as semantically meaningful
      as feature-space metrics like FID/KID.
    """
    try:
        pr, _ = np.histogram(real01.ravel(), bins=bins, range=(0, 1), density=True)
        pf, _ = np.histogram(fake01.ravel(), bins=bins, range=(0, 1), density=True)

        pr = pr + eps
        pf = pf + eps

        m = 0.5 * (pr + pf)

        js = 0.5 * (entropy(pr, m) + entropy(pf, m))
        kl = entropy(pr, pf)

        return float(js), float(kl)
    except Exception:
        return None, None


def diversity_score(x01: np.ndarray) -> Optional[float]:
    """
    Simple diversity proxy: mean variance across pixels.

    Interpretation:
    - Higher means more variation across generated samples in pixel space.
    - Very low can indicate mode collapse / near-identical images.

    Caveat:
    - This is not a semantic diversity metric; it's a quick proxy.
    """
    try:
        flat = x01.reshape((x01.shape[0], -1))
        return float(np.mean(np.var(flat, axis=0)))
    except Exception:
        return None
        
        
def _poly_mmd2_unbiased(A: np.ndarray, B: np.ndarray, degree: int = 3,
                       gamma: Optional[float] = None, coef0: float = 1.0) -> float:
    """
    Unbiased polynomial-kernel MMD^2.
    This is the standard estimator used for KID when features come from Inception.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    m, d = A.shape
    n, _ = B.shape
    if m < 2 or n < 2:
        return float("nan")
    if gamma is None:
        gamma = 1.0 / d

    Kaa = (gamma * (A @ A.T) + coef0) ** degree
    Kbb = (gamma * (B @ B.T) + coef0) ** degree
    Kab = (gamma * (A @ B.T) + coef0) ** degree

    np.fill_diagonal(Kaa, 0.0)
    np.fill_diagonal(Kbb, 0.0)

    return float(
        Kaa.sum() / (m * (m - 1)) +
        Kbb.sum() / (n * (n - 1)) -
        2.0 * Kab.mean()
    )


def kid_keras(real_01: np.ndarray, fake_01: np.ndarray,
             subset: int = 200, n_subsets: int = 10, seed: int = 42,
             degree: int = 3) -> Optional[float]:
    """
    KID computed as polynomial MMD^2 on InceptionV3 pooled activations.

    Returns:
      - mean KID over n_subsets random draws
      - None if Inception cannot be loaded
    """
    inc = _get_inception()
    if inc is None:
        return None

    rng = np.random.default_rng(seed)
    m = min(len(real_01), len(fake_01), int(subset))
    if m < 2:
        return None

    vals: List[float] = []
    for t in range(int(n_subsets)):
        r_idx = rng.choice(len(real_01), size=m, replace=False)
        f_idx = rng.choice(len(fake_01), size=m, replace=False)

        r = tf.image.resize(real_01[r_idx], (299, 299))
        f = tf.image.resize(fake_01[f_idx], (299, 299))
        r = tf.image.grayscale_to_rgb(r)
        f = tf.image.grayscale_to_rgb(f)

        r = tf.keras.applications.inception_v3.preprocess_input(r * 255.0)
        f = tf.keras.applications.inception_v3.preprocess_input(f * 255.0)

        a = inc.predict(r, verbose=0)
        b = inc.predict(f, verbose=0)

        vals.append(_poly_mmd2_unbiased(a, b, degree=degree))

    return float(np.mean(vals)) if len(vals) else None



# ======================================================================================
# 2) Evaluator CNN + downstream utility metrics
# ======================================================================================
#
# Purpose:
# - Train a small classifier (EvalCNN) to measure how synthetic data helps classification.
# - Compute downstream metrics on the REAL TEST set:
#     - accuracy, macro-F1, balanced accuracy
#     - macro precision/recall (NEW: used for gen_precision/gen_recall columns)
#     - macro-AUPRC, recall@1%FPR (detection-style metric)
#     - calibration metrics: ECE, Brier
#
# Where these are used:
# - compute_all_metrics() trains:
#     (1) Real-only classifier
#     (2) Real+Synthetic classifier
# - evaluate_model_suite() maps and writes them into summary JSON for aggregation.
#

def _build_eval_cnn(img_shape: tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    """
    Lightweight CNN used as an evaluator (downstream task model).

    Design goals:
    - Fast training on CPU / HPC, reproducible.
    - Good enough to compare "Real vs Real+Synth" utility deltas.

    Note:
    - This is not meant to be the SOTA classifier. It’s an evaluation probe.
    """
    inp = layers.Input(shape=img_shape, name="x")

    def maybe_pool(x):
        # Defensive pooling: avoid pooling if spatial dims are already too small.
        h, w = x.shape[1], x.shape[2]
        if (h is not None and h < 2) or (w is not None and w < 2):
            return x
        return layers.MaxPooling2D(pool_size=2, strides=2, padding="valid")(x)

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inp)
    x = maybe_pool(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = maybe_pool(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = maybe_pool(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.1)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inp, out, name="EvalCNN")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _macro_auprc(y_true_int: np.ndarray, proba: np.ndarray, K: int) -> float:
    """
    Macro-AUPRC: average (over classes) of Average Precision (one-vs-rest).
    Useful when classes are imbalanced.
    """
    y_oh = np.eye(K)[y_true_int]
    aps = [average_precision_score(y_oh[:, k], proba[:, k]) for k in range(K)]
    return float(np.mean(aps))


def _recall_at_fpr(y_true_int: np.ndarray, proba: np.ndarray, K: int, target_fpr: float = 0.01) -> float:
    """
    Recall@FPR: for each class treated as positive (one-vs-rest),
    compute the maximum TPR achievable while FPR <= target_fpr,
    then macro-average across classes.
    """
    y_oh = np.eye(K)[y_true_int]
    recalls: List[float] = []
    for k in range(K):
        try:
            fpr, tpr, _ = roc_curve(y_oh[:, k], proba[:, k])
            idx = np.where(fpr <= target_fpr)[0]
            recalls.append(0.0 if len(idx) == 0 else float(np.max(tpr[idx])))
        except Exception:
            recalls.append(0.0)
    return float(np.mean(recalls))


def _ece(proba: np.ndarray, y_true_int: np.ndarray, n_bins: int = 15) -> float:
    """
    Expected Calibration Error (ECE):
    compares confidence vs accuracy across probability bins.
    Lower is better (better calibrated).
    """
    conf = proba.max(axis=1)
    preds = proba.argmax(axis=1)
    correct = (preds == y_true_int).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = len(conf)

    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += abs(correct[m].mean() - conf[m].mean()) * (m.sum() / N)

    return float(ece)


def _brier_multiclass(y_true_oh: np.ndarray, proba: np.ndarray) -> float:
    """
    Multiclass Brier score:
    mean squared error between predicted probabilities and one-hot truth.
    Lower is better.
    """
    y_true_oh = y_true_oh.astype(np.float32)
    proba = proba.astype(np.float32)
    return float(np.mean(np.sum((proba - y_true_oh) ** 2, axis=1)))


def _fit_eval_cnn(
    x_train: np.ndarray, y_train_oh: np.ndarray,
    x_val: np.ndarray,   y_val_oh: np.ndarray,
    input_shape: Tuple[int, int, int],
    num_classes: int,
    class_weight: Optional[Dict[int, float]] = None,
    seed: int = 42,
    epochs: int = 20,
) -> tf.keras.Model:
    """
    Train evaluator CNN with early stopping.

    class_weight:
    - Used for Real-only classifier to handle class imbalance.
    - For Real+Synth, you can choose to disable it (your code currently does).
    """
    set_global_seed(seed)
    m = _build_eval_cnn(input_shape, num_classes)
    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]

    m.fit(
        x_train, y_train_oh,
        validation_data=(x_val, y_val_oh),
        epochs=epochs,
        batch_size=128,
        verbose=0,
        callbacks=cb,
        class_weight=class_weight,
    )
    return m

    
def _eval_on_test(model: tf.keras.Model, x_test: np.ndarray, y_test_oh: np.ndarray) -> Dict:
    """
    Evaluate a trained evaluator CNN on the test set and return:
      - global utility metrics (accuracy, macro-F1, balanced accuracy, macro-AUPRC, etc.)
      - macro precision/recall (for your gen_precision/gen_recall columns)
      - per-class precision/recall/F1/support

    Note:
      - "macro_precision" and "macro_recall" are stored at the TOP LEVEL so that
        _map_util_names() can copy them into summary JSON and ultimately into CSV.
    """
    y_true = onehot_to_int(y_test_oh)
    proba = model.predict(x_test, verbose=0)
    y_pred = proba.argmax(axis=1)
    K = y_test_oh.shape[1]

    # Macro precision/recall/f1 computed directly from predicted labels
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    out = {
        "accuracy":            float(accuracy_score(y_true, y_pred)),
        "macro_f1":            float(f1_score(y_true, y_pred, average="macro")),
        "bal_acc":             float(balanced_accuracy_score(y_true, y_pred)),
        "macro_auprc":         _macro_auprc(y_true, proba, K),
        "recall_at_1pct_fpr":  _recall_at_fpr(y_true, proba, K, target_fpr=0.01),
        "ece":                 _ece(proba, y_true, n_bins=15),
        "brier":               _brier_multiclass(np.eye(K)[y_true], proba),

        # <<< IMPORTANT: top-level macro precision/recall >>>
        "macro_precision":     float(mp),
        "macro_recall":        float(mr),
    }

    # Per-class metrics
    prec, rec, f1c, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(K)), average=None, zero_division=0
    )
    out["per_class"] = {
        "precision": prec.astype(float).tolist(),
        "recall":    rec.astype(float).tolist(),
        "f1":        f1c.astype(float).tolist(),
        "support":   sup.astype(int).tolist(),
    }
    
    return out



# ======================================================================================
# 3) High-level evaluator: compute ALL metrics (core)
# ======================================================================================

def compute_all_metrics(
    *,
    img_shape: Tuple[int, int, int],
    x_train_real: np.ndarray, y_train_real: np.ndarray,
    x_val_real:   np.ndarray, y_val_real:   np.ndarray,
    x_test_real:  np.ndarray, y_test_real:  np.ndarray,
    x_synth: Optional[np.ndarray] = None,
    y_synth: Optional[np.ndarray] = None,
    fid_cap_per_class: int = 200,
    seed: int = 42,
    domain_embed_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    epochs: int = 20,
) -> Dict:
    """
    Compute the full Phase-1 metric suite.

    Returns a dict with two major blocks:
      - Generative distribution metrics (FID/cFID/KID/JS/KL/diversity/domain-FID)
      - Downstream utility metrics via EvalCNN:
          real_only (trained on real train)
          real_plus_synth (trained on real train + synth)
        Both evaluated on the REAL test set.

    Contract:
    - Inputs may be in [0,255], [-1,1], or [0,1]; we normalize via to_01_hwc().
    - Labels may be int (N,) or one-hot (N,K); we standardize to one-hot internally.
    """
    set_global_seed(seed)
    H, W, C = img_shape

    # ---------- Normalize real image splits to float32 [0,1] and (N,H,W,C)
    xr = to_01_hwc(x_train_real, img_shape)
    xv = to_01_hwc(x_val_real,   img_shape)
    xt = to_01_hwc(x_test_real,  img_shape)

    # ---------- Standardize labels to one-hot (N,K)
    if y_train_real.ndim == 1:
        K = int(np.max(y_train_real) + 1)
        yr = np.eye(K)[y_train_real.astype(int)]
        yv = np.eye(K)[y_val_real.astype(int)]
        yt = np.eye(K)[y_test_real.astype(int)]
    else:
        K = y_train_real.shape[1]
        yr, yv, yt = y_train_real, y_val_real, y_test_real

    # ---------- Normalize synth if provided
    has_synth = (x_synth is not None) and (y_synth is not None)
    if has_synth:
        xs = to_01_hwc(x_synth, img_shape)
        ys = y_synth if y_synth.ndim == 2 else np.eye(K)[y_synth.astype(int)]
    else:
        xs, ys = None, None

    # ---------- Generative metrics (default None if no synth / failure)
    fid_macro: Optional[float] = None
    cfid_per_class: Optional[List[Optional[float]]] = None
    cfid_macro: Optional[float] = None
    kid: Optional[float] = None
    js: Optional[float] = None
    kl: Optional[float] = None
    diversity: Optional[float] = None
    fid_domain: Optional[float] = None

    # ---------- If synth exists: compute cFID per class + macro FID on balanced subsets
    if has_synth:
        yv_int = onehot_to_int(yv)
        ys_int = onehot_to_int(ys)

        per_class: List[Optional[float]] = []
        idx_val_cat: List[np.ndarray] = []
        idx_syn_cat: List[np.ndarray] = []

        # Class-conditional FID: match per-class samples between real-val and synth
        for k in range(K):
            v_idx = np.where(yv_int == k)[0]
            s_idx = np.where(ys_int == k)[0]

            if len(v_idx) == 0 or len(s_idx) == 0:
                per_class.append(None)
                continue

            n = min(len(v_idx), len(s_idx), int(fid_cap_per_class))
            if n <= 1:  # <=1 is too small for stable covariance/FID
                per_class.append(None)
                continue

            rng = np.random.default_rng(seed + k)
            v_sel = rng.choice(v_idx, size=n, replace=False)
            s_sel = rng.choice(s_idx, size=n, replace=False)

            idx_val_cat.append(v_sel)
            idx_syn_cat.append(s_sel)

            # cFID_k = FID(real_val_class_k, synth_class_k)
            per_class.append(fid_keras(xv[v_sel], xs[s_sel]))

        # Macro cFID over classes where it was computable
        valid = [v for v in per_class if v is not None]
        cfid_per_class = per_class
        cfid_macro = float(np.mean(valid)) if len(valid) > 0 else None

        # Macro FID / JS / KL / diversity / KID on the union of balanced class subsets
        if len(idx_val_cat) > 0:
            idx_val_all = np.concatenate(idx_val_cat) if len(idx_val_cat) > 1 else idx_val_cat[0]
            idx_syn_all = np.concatenate(idx_syn_cat) if len(idx_syn_cat) > 1 else idx_syn_cat[0]

            rv = xv[idx_val_all]
            sv = xs[idx_syn_all]

            fid_macro = fid_keras(rv, sv)
            js, kl = js_kl_on_pixels(rv, sv)
            diversity = diversity_score(sv)
            kid = kid_keras(rv, sv, subset=min(200, len(rv), len(sv)), n_subsets=10, seed=seed)

            # KID (Kernel Inception Distance) — only if kid_keras exists in this module
            # If kid_keras isn't defined yet, set kid=None and keep the pipeline running.
            try:
                kid = kid_keras(rv, sv, subset=min(200, len(rv), len(sv)), n_subsets=10, seed=seed)
            except Exception:
                kid = None

            # Domain-FID if the caller provides an embedding function
            if domain_embed_fn is not None:
                fid_domain = fid_in_domain_embedding(rv, sv, domain_embed_fn)

    # ---------- Compute class weights from real train labels (helps imbalance)
    ytr_int = onehot_to_int(yr)
    cls_w_arr = compute_class_weight(class_weight="balanced", classes=np.arange(K), y=ytr_int)
    class_weight = {i: float(w) for i, w in enumerate(cls_w_arr)}

    # ---------- Utility: Real-only classifier
    clf_R = _fit_eval_cnn(
        xr, yr, xv, yv,
        input_shape=(H, W, C),
        num_classes=K,
        class_weight=class_weight,
        seed=seed,
        epochs=epochs,
    )
    util_R = _eval_on_test(clf_R, xt, yt)

    # ---------- Utility: Real+Synth classifier (if synth exists)
    if has_synth:
        x_rs = np.concatenate([xr, xs], axis=0)
        y_rs = np.concatenate([yr, ys], axis=0)

        clf_RS = _fit_eval_cnn(
            x_rs, y_rs, xv, yv,
            input_shape=(H, W, C),
            num_classes=K,
            class_weight=None,   # optional choice: disable weights for mixed set
            seed=seed,
            epochs=epochs,
        )
        util_RS = _eval_on_test(clf_RS, xt, yt)
    else:
        util_RS = {
            "accuracy": None,
            "macro_f1": None,
            "macro_precision": None,
            "macro_recall": None,
            "bal_acc": None,
            "macro_auprc": None,
            "recall_at_1pct_fpr": None,
            "ece": None,
            "brier": None,
            "per_class": None,
        }

    return {
        # Generative metrics
        "fid_macro": fid_macro,
        "cfid_macro": cfid_macro,
        "cfid_per_class": cfid_per_class,
        "js": js,
        "kl": kl,
        "diversity": diversity,
        "fid_domain": fid_domain,
        "kid": kid,

        # Utility metrics
        "real_only": util_R,
        "real_plus_synth": util_RS,
    }


# ======================================================================================
# 4) Wrapper used by repo CLIs: emits standardized summary for the aggregator
# ======================================================================================

def _map_util_names(util_block: Dict) -> Dict:
    """
    Convert the raw utility block emitted by _eval_on_test() into the stable
    schema used by summary JSON files.

    Important:
    - Other parts of the repo (normalize_summaries, collect_scores) expect these keys.
    - We normalize naming (bal_acc -> balanced_accuracy).
    """
    if not isinstance(util_block, dict):
        return {}

    return {
        "accuracy":           util_block.get("accuracy"),
        "macro_f1":           util_block.get("macro_f1"),
        "macro_precision":    util_block.get("macro_precision"),
        "macro_recall":       util_block.get("macro_recall"),
        "balanced_accuracy":  util_block.get("bal_acc"),
        "macro_auprc":        util_block.get("macro_auprc"),
        "recall_at_1pct_fpr": util_block.get("recall_at_1pct_fpr"),
        "ece":                util_block.get("ece"),
        "brier":              util_block.get("brier"),
        "per_class":          util_block.get("per_class"),
    }


def evaluate_model_suite(
    *,
    model_name: str,
    img_shape: Tuple[int, int, int],
    x_train_real: np.ndarray, y_train_real: np.ndarray,
    x_val_real:   np.ndarray, y_val_real:   np.ndarray,
    x_test_real:  np.ndarray, y_test_real:  np.ndarray,
    x_synth: Optional[np.ndarray] = None,
    y_synth: Optional[np.ndarray] = None,
    per_class_cap_for_fid: int = 200,
    seed: int = 42,
    epochs: int = 20,
) -> Dict:
    """
    One-stop evaluation wrapper:
    - computes full metrics using compute_all_metrics()
    - maps them into a stable summary schema
    - includes both structured blocks and flattened legacy keys for aggregation scripts
    """
    metrics = compute_all_metrics(
        img_shape=img_shape,
        x_train_real=x_train_real, y_train_real=y_train_real,
        x_val_real=x_val_real,     y_val_real=y_val_real,
        x_test_real=x_test_real,   y_test_real=y_test_real,
        x_synth=x_synth,           y_synth=y_synth,
        fid_cap_per_class=per_class_cap_for_fid,
        seed=seed,
        epochs=epochs,
    )

    # ----------------------------
    # Counts (used by CSV outputs)
    # ----------------------------
    counts = {
        "train_real": int(len(x_train_real)),
        "val_real":   int(len(x_val_real)),
        "test_real":  int(len(x_test_real)),
        "synthetic":  (int(len(x_synth)) if x_synth is not None else None),
    }

    # ----------------------------
    # Generative metrics block
    # ----------------------------
    kid = metrics.get("kid")  # MUST propagate this
    generative = {
        "fid":            metrics.get("fid_macro"),
        "fid_macro":      metrics.get("fid_macro"),
        "cfid_macro":     metrics.get("cfid_macro"),
        "js":             metrics.get("js"),
        "kl":             metrics.get("kl"),
        "diversity":      metrics.get("diversity"),
        "cfid_per_class": metrics.get("cfid_per_class"),
        "fid_domain":     metrics.get("fid_domain"),
        "kid":            metrics.get("kid"),
    }

    # ----------------------------
    # Utility metrics blocks
    # ----------------------------
    util_R_raw  = metrics.get("real_only")
    util_RS_raw = metrics.get("real_plus_synth")
    util_R  = _map_util_names(util_R_raw)
    util_RS = _map_util_names(util_RS_raw)

    # ----------------------------
    # Deltas (R+S minus R)
    # ----------------------------
    def _delta(k: str) -> Optional[float]:
        a = util_RS.get(k)
        b = util_R.get(k)
        return None if (a is None or b is None) else float(a - b)

    deltas = {
        "accuracy":           _delta("accuracy"),
        "macro_f1":           _delta("macro_f1"),
        "macro_precision":    _delta("macro_precision"),
        "macro_recall":       _delta("macro_recall"),
        "balanced_accuracy":  _delta("balanced_accuracy"),
        "macro_auprc":        _delta("macro_auprc"),
        "recall_at_1pct_fpr": _delta("recall_at_1pct_fpr"),
        "ece":                _delta("ece"),
        "brier":              _delta("brier"),
    }

    # ----------------------------
    # Flattened "legacy shim" keys
    # ----------------------------
    legacy_metrics = {
        "metrics.cfid":                   generative.get("cfid_macro"),
        "metrics.cfid_macro":             generative.get("cfid_macro"),
        "metrics.fid_macro":              generative.get("fid_macro"),
        "metrics.kid":                    generative.get("kid"),
        "metrics.ms_ssim":                generative.get("diversity"),  # legacy naming in your repo
        "metrics.downstream.macro_f1":    util_RS.get("macro_f1"),
        "counts.num_real":                counts["train_real"],
        "counts.num_fake":                counts["synthetic"],

        # Your "gen_precision/gen_recall" columns:
        # Recommended meaning: downstream classifier macro precision/recall on REAL TEST.
        "metrics.gen_precision":          util_RS.get("macro_precision"),
        "metrics.gen_recall":             util_RS.get("macro_recall"),

        # Extra compatibility keys (harmless, can help older scripts)
        "metrics.downstream.precision":   util_RS.get("macro_precision"),
        "metrics.downstream.recall":      util_RS.get("macro_recall"),

    }

    # ----------------------------
    # Summary record written to JSON
    # ----------------------------
    summary = {
        "model": model_name,
        "seed":  int(seed),

        "images": counts,
        "generative": generative,

        "utility_real_only": util_R,
        "utility_real_plus_synth": util_RS,

        "deltas_RS_minus_R": deltas,

        # Stamp helps you distinguish runtime vs backfilled summaries
        "metrics_meta": {
            "computed_at": "runtime",
            "metrics_version": "phase1_runtime_v1",
            "kid_mode": "inception_poly_mmd_v1",
            "gen_pr_mode": "downstream_macro_precision_recall",
        },

        # Flattened keys for scripts that expect old columns
        **legacy_metrics,
    }

    return summary


# ==============================================================================
# 5) Writer that outputs a console log + JSON line (single line per run)
# ==============================================================================

def write_summary_with_gcs_core(
    *,
    model_name: str,
    seed: int,
    real_dirs: Dict[str, str],
    synth_dir: str,
    fid_cap_per_class: int,
    output_json: str,
    output_console: str,
    metrics: Dict,
    notes: str = "phase2-real",
) -> Dict:
    """
    Accepts raw `metrics` from compute_all_metrics(...) and writes:
      - a console-friendly text block
      - ONE JSON line that includes both structured blocks and flattened legacy keys

    Important:
    - Keeps backward-compatible flattened keys expected by scripts.
    - Exports kid + downstream macro precision/recall if available.
    - Adds a small metrics_meta stamp to distinguish runtime-generated summaries.
    """
    import json
    import numpy as np

    # ----------------------------
    # Utility mapping (stable schema)
    # ----------------------------
    def _map_util_names(util_block: Dict) -> Dict:
        if not isinstance(util_block, dict):
            return {}
        return {
            "accuracy":           util_block.get("accuracy"),
            "macro_f1":           util_block.get("macro_f1"),
            "macro_precision":    util_block.get("macro_precision"),
            "macro_recall":       util_block.get("macro_recall"),
            "balanced_accuracy":  util_block.get("bal_acc"),
            "macro_auprc":        util_block.get("macro_auprc"),
            "recall_at_1pct_fpr": util_block.get("recall_at_1pct_fpr"),
            "ece":                util_block.get("ece"),
            "brier":              util_block.get("brier"),
            "per_class":          util_block.get("per_class"),
        }

    # ----------------------------
    # Pull KID if compute_all_metrics returned it
    # ----------------------------
    kid = metrics.get("kid")

    # ----------------------------
    # Generative block
    # ----------------------------
    gen = {
        "fid":            metrics.get("fid_macro"),
        "fid_macro":      metrics.get("fid_macro"),
        "cfid_macro":     metrics.get("cfid_macro"),
        "kid":            kid,
        "js":             metrics.get("js"),
        "kl":             metrics.get("kl"),
        "diversity":      metrics.get("diversity"),
        "cfid_per_class": metrics.get("cfid_per_class"),
        "fid_domain":     metrics.get("fid_domain"),
    }

    # ----------------------------
    # Utility blocks
    # ----------------------------
    util_R  = _map_util_names(metrics.get("real_only") or {})
    util_RS = _map_util_names(metrics.get("real_plus_synth") or {})

    # ----------------------------
    # Best-effort counts from file paths (works for CLI usage that passes dirs)
    # ----------------------------
    def _safe_count(npy_path: str) -> int | None:
        try:
            p = Path(npy_path)
            if p.suffix == ".npy" and p.exists():
                arr = np.load(p, mmap_mode="r")
                return int(arr.shape[0])
        except Exception:
            pass
        return None

    def _count_synth(dir_str: str) -> int | None:
        """
        Supports either:
          - x_synth.npy
          - gen_class_*.npy shards
        """
        try:
            d = Path(dir_str)
            x_all = d / "x_synth.npy"
            if x_all.exists():
                arr = np.load(x_all, mmap_mode="r")
                return int(arr.shape[0])

            total = 0
            found = False
            for gx in sorted(d.glob("gen_class_*.npy")):
                arr = np.load(gx, mmap_mode="r")
                total += int(arr.shape[0])
                found = True
            return total if found else None
        except Exception:
            return None

    images = {
        "train_real": _safe_count(real_dirs.get("train", "")),
        "val_real":   _safe_count(real_dirs.get("val", "")),
        "test_real":  _safe_count(real_dirs.get("test", "")),
        "synthetic":  _count_synth(synth_dir) if synth_dir else None,
    }

    # ----------------------------
    # Single consolidated record
    # (structured blocks + flattened legacy keys)
    # ----------------------------
    record = {
        "model": model_name,
        "seed": int(seed),

        "generative": gen,
        "utility_real_only": util_R,
        "utility_real_plus_synth": util_RS,
        "images": images,

        # Stamp to indicate these values were produced at runtime
        "metrics_meta": {
            "computed_at": "runtime",
            "metrics_version": "phase2_runtime_v1",
            "kid_mode": "inception_poly_mmd_v1",
            "gen_pr_mode": "downstream_macro_precision_recall",
        },

        # flattened legacy keys for scripts/plots
        "metrics.cfid":                gen.get("cfid_macro"),
        "metrics.cfid_macro":          gen.get("cfid_macro"),
        "metrics.fid_macro":           gen.get("fid_macro"),
        "metrics.kid":                 kid,  # FIXED (was None)
        "metrics.ms_ssim":             gen.get("diversity"),  # legacy mapping in your repo
        "metrics.downstream.macro_f1": util_RS.get("macro_f1"),

        # Add these so collect/plots can use them consistently (optional but very useful)
        "metrics.gen_precision":       util_RS.get("macro_precision"),
        "metrics.gen_recall":          util_RS.get("macro_recall"),
        "metrics.downstream.precision": util_RS.get("macro_precision"),
        "metrics.downstream.recall":    util_RS.get("macro_recall"),

        "counts.num_real":             images.get("train_real"),
        "counts.num_fake":             images.get("synthetic"),
    }

    # ----------------------------
    # I/O
    # ----------------------------
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_console).parent.mkdir(parents=True, exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [f"[{ts}] {model_name} | seed={seed} | notes={notes}"]

    if gen.get("fid") is not None:
        lines.append(f"  FID: {gen['fid']:.4f}")
    if gen.get("cfid_macro") is not None:
        lines.append(f"  cFID (macro): {gen['cfid_macro']:.4f}")
    if gen.get("kid") is not None:
        lines.append(f"  KID: {gen['kid']:.6f}")
    if gen.get("diversity") is not None:
        lines.append(f"  Diversity: {gen['diversity']:.4f}")
    if gen.get("js") is not None or gen.get("kl") is not None:
        lines.append(f"  JS: {gen.get('js')} | KL: {gen.get('kl')}")
    if util_RS.get("macro_f1") is not None:
        lines.append(f"  Macro-F1 (R+S): {util_RS['macro_f1']:.4f}")
    if util_RS.get("macro_precision") is not None and util_RS.get("macro_recall") is not None:
        lines.append(f"  Macro-P/R (R+S): {util_RS['macro_precision']:.4f} / {util_RS['macro_recall']:.4f}")
    if any(v is not None for v in images.values()):
        lines.append(f"  Images: {images}")
    lines.append("")

    Path(output_console).write_text("\n".join(lines))

    with open(output_json, "a") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")

    return record

