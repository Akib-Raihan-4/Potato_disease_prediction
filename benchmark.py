"""Potato leaf disease benchmark: every experiment in the paper.

Five models under stratified 5-fold cross-validation (every image is tested exactly once):
  compact_cnn       6-block CNN trained from scratch
  mobilenetv2_frz   MobileNetV2, ImageNet weights frozen, new softmax head
  mobilenetv2_ft    MobileNetV2, head first, then all layers fine-tuned
  efficientnetb0_ft EfficientNet-B0, same two-stage fine-tuning
  resnet50_ft       ResNet-50, same two-stage fine-tuning
Plus robustness to six field-like image corruptions, a learning curve on 10/25/50 % of the
training data, CPU latency and model size, and McNemar / Friedman tests.

Usage: python benchmark.py --data PlantVillage --out results   (GPU recommended)
"""
import argparse, base64, gzip, json, os, tempfile, time
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras
from keras import layers
from scipy.stats import binomtest, friedmanchisquare
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

CLASSES = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]
MODELS = ["compact_cnn", "mobilenetv2_frz", "mobilenetv2_ft", "efficientnetb0_ft", "resnet50_ft"]
CORRUPTIONS = ["noise", "blur", "dark", "low_contrast", "jpeg", "occlusion"]
BATCH, SIZE, FOLDS = 32, 256, 5


def load_images(root):
    X, y = [], []
    for i, c in enumerate(CLASSES):
        for p in sorted((Path(root) / c).iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                img = tf.image.resize(tf.io.decode_image(tf.io.read_file(str(p)), channels=3, expand_animations=False), (SIZE, SIZE))
                X.append(tf.cast(tf.round(img), tf.uint8).numpy()); y.append(i)
    return np.stack(X), np.array(y)


def augment(seed):
    return keras.Sequential([layers.RandomFlip("horizontal_and_vertical", seed=seed), layers.RandomRotation(0.2, seed=seed)])


def backbone(name):
    if name.startswith("mobilenetv2"):
        return keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(224, 224, 3)), keras.applications.mobilenet_v2.preprocess_input
    if name.startswith("efficientnetb0"):
        return keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=(224, 224, 3)), lambda x: x
    return keras.applications.ResNet50(include_top=False, weights="imagenet", input_shape=(224, 224, 3)), keras.applications.resnet50.preprocess_input


def build(name, seed):
    """Every model takes 256x256 RGB images with values 0-255."""
    inp = keras.Input((SIZE, SIZE, 3))
    x = augment(seed)(inp)
    if name == "compact_cnn":
        x = layers.Rescaling(1 / 255)(x)
        for f in (32, 64, 64, 64, 64, 64):
            x = layers.MaxPooling2D()(layers.Conv2D(f, 3, activation="relu")(x))
        x = layers.Dense(64, activation="relu")(layers.Flatten()(x))
        return keras.Model(inp, layers.Dense(3, activation="softmax", dtype="float32")(x)), None
    base, prep = backbone(name)
    base.trainable = False
    x = base(prep(layers.Resizing(224, 224)(x)), training=False)  # BatchNorm stays in inference mode
    x = layers.Dropout(0.2)(layers.GlobalAveragePooling2D()(x))
    return keras.Model(inp, layers.Dense(3, activation="softmax", dtype="float32")(x)), base


def fit(model, tr, va, epochs, lr, patience):
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h = model.fit(tr, validation_data=va, epochs=epochs, verbose=0,
                  callbacks=[keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True)])
    return len(h.history["loss"]), {k: [round(float(v), 4) for v in vs] for k, vs in h.history.items()}


def ds(X, y, shuffle, seed):
    d = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        d = d.shuffle(len(X), seed=seed)
    return d.batch(BATCH).map(lambda a, b: (tf.cast(a, tf.float32), b)).prefetch(tf.data.AUTOTUNE)


def train(name, X, y, seed):
    xtr, xva, ytr, yva = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed)
    tr, va = ds(xtr, ytr, True, seed), ds(xva, yva, False, seed)
    keras.utils.set_random_seed(seed)
    model, base = build(name, seed)
    t0 = time.time()
    if name == "compact_cnn":
        ep, hist = fit(model, tr, va, 50, 1e-3, 10)
    elif name.endswith("_frz"):
        ep, hist = fit(model, tr, va, 30, 1e-3, 10)
    else:  # two-stage fine-tuning
        ep1, hist = fit(model, tr, va, 10, 1e-3, 5)
        base.trainable = True
        ep2, h2 = fit(model, tr, va, 20, 1e-5, 5)
        ep = ep1 + ep2
        hist = {k: hist[k] + h2[k] for k in hist}
    return model, ep, time.time() - t0, hist


def corrupt(X, kind, seed):
    rng = np.random.default_rng(seed)
    x = X.astype(np.float32)
    if kind == "noise":
        x = x + rng.normal(0, 20, x.shape)
    elif kind == "blur":
        x = tf.nn.depthwise_conv2d(x, gauss_kernel(2.0), [1, 1, 1, 1], "SAME").numpy()
    elif kind == "dark":
        x = x * 0.5
    elif kind == "low_contrast":
        m = x.mean((1, 2, 3), keepdims=True); x = m + 0.4 * (x - m)
    elif kind == "jpeg":
        x = np.stack([tf.image.adjust_jpeg_quality(tf.cast(i, tf.uint8), 15).numpy() for i in X]).astype(np.float32)
    elif kind == "occlusion":  # one 80x80 grey square per image
        for i in range(len(x)):
            r, c = rng.integers(0, SIZE - 80, 2); x[i, r:r + 80, c:c + 80] = 128
    return np.clip(x, 0, 255).astype(np.uint8)


def gauss_kernel(sigma, k=9):
    a = np.exp(-((np.arange(k) - k // 2) ** 2) / (2 * sigma ** 2)); K = np.outer(a, a); K /= K.sum()
    return np.repeat(K[:, :, None, None], 3, 2).astype(np.float32)


def predict(model, X):
    return model.predict(ds(X, np.zeros(len(X)), False, 0), verbose=0).argmax(1)


def efficiency(m):
    """Size and single-image CPU latency of a float32 copy (weights do not affect either)."""
    keras.mixed_precision.set_global_policy("float32")
    with tf.device("/CPU:0"):
        model, base = build(m, 0)
        if base is not None:
            base.trainable = True
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.keras"); model.save(p); mb = os.path.getsize(p) / 2 ** 20
        x = np.random.randint(0, 255, (1, SIZE, SIZE, 3)).astype(np.float32)
        for _ in range(5): model(x, training=False)
        t0 = time.perf_counter()
        for _ in range(30): model(x, training=False)
    ms = (time.perf_counter() - t0) / 30 * 1000
    trainable = model.count_params() if m.endswith("_ft") or m == "compact_cnn" else None
    if base is not None and m.endswith("_frz"):
        base.trainable = False
        trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    return {"params": int(model.count_params()), "trainable": int(trainable), "cpu_ms": ms, "mb": mb}


def holm(p):
    o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="PlantVillage")
    ap.add_argument("--out", default="results")
    ap.add_argument("--fractions", nargs="*", type=float, default=[0.1, 0.25, 0.5])
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline")
    a = ap.parse_args()
    global FOLDS
    if a.smoke:
        FOLDS = 2
        a.fractions = [0.5]
        _fit = globals()["fit"]
        globals()["fit"] = lambda model, tr, va, epochs, lr, patience: _fit(model, tr, va, 1, lr, patience)
    keras.mixed_precision.set_global_policy("mixed_float16")
    out = Path(a.out); out.mkdir(exist_ok=True)
    X, y = load_images(a.data)
    if a.smoke:
        keep = np.concatenate([np.where(y == i)[0][:40] for i in range(3)]); X, y = X[keep], y[keep]
    skf = StratifiedKFold(FOLDS, shuffle=True, random_state=42)
    oof = {m: np.full(len(y), -1) for m in MODELS}
    rows, lc, eff = [], [], {}
    for fold, (tri, tei) in enumerate(skf.split(X, y)):
        for m in MODELS:
            model, ep, secs, hist = train(m, X[tri], y[tri], fold)
            pred = predict(model, X[tei]); oof[m][tei] = pred
            rep = classification_report(y[tei], pred, target_names=CLASSES, output_dict=True, zero_division=0)
            row = {"model": m, "fold": fold, "epochs": ep, "train_s": secs, "acc": float((pred == y[tei]).mean()),
                   "macro_f1": float(f1_score(y[tei], pred, average="macro")),
                   "bal_acc": float(balanced_accuracy_score(y[tei], pred)),
                   "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score")} for c in CLASSES},
                   "corrupt": {k: float((predict(model, corrupt(X[tei], k, fold)) == y[tei]).mean()) for k in CORRUPTIONS}}
            if fold == 0:
                row["history"] = hist
            rows.append(row)
            print(f"fold {fold} {m}: acc {row['acc']:.4f} F1 {row['macro_f1']:.4f} ep {ep} {secs:.0f}s "
                  f"corrupt {np.mean(list(row['corrupt'].values())):.3f}", flush=True)
            keras.backend.clear_session()
        for frac in a.fractions:  # learning curve: subsample the training fold, same test fold
            sub, _ = train_test_split(tri, train_size=frac, stratify=y[tri], random_state=fold)
            for m in ("compact_cnn", "mobilenetv2_ft"):
                model, ep, secs, _ = train(m, X[sub], y[sub], fold)
                lc.append({"model": m, "fold": fold, "frac": frac, "n_train": len(sub),
                           "acc": float((predict(model, X[tei]) == y[tei]).mean())})
                keras.backend.clear_session()
        json.dump({"rows": rows, "lc": lc, "eff": eff}, open(out / "partial.json", "w"))

    eff = {m: efficiency(m) for m in MODELS}
    # Statistics: McNemar (exact) on the out-of-fold predictions, Friedman on per-fold accuracy.
    correct = {m: oof[m] == y for m in MODELS}
    pairs = [(a_, b_) for i, a_ in enumerate(MODELS) for b_ in MODELS[i + 1:]]
    raw = []
    for a_, b_ in pairs:
        n01 = int((correct[a_] & ~correct[b_]).sum()); n10 = int((~correct[a_] & correct[b_]).sum())
        raw.append(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)
    adj = holm(np.array(raw))
    accs = {m: [r["acc"] for r in rows if r["model"] == m] for m in MODELS}
    summary = {
        "n": int(len(y)), "counts": np.bincount(y).tolist(), "eff": eff,
        "friedman_p": float(friedmanchisquare(*accs.values()).pvalue),
        "mcnemar_holm": {f"{a_} vs {b_}": [float(p), float(q), int((correct[a_] & ~correct[b_]).sum()), int((~correct[a_] & correct[b_]).sum())]
                         for (a_, b_), p, q in zip(pairs, raw, adj)},
        "oof": {m: {"acc": float(correct[m].mean()), "macro_f1": float(f1_score(y, oof[m], average="macro")),
                    "cm": confusion_matrix(y, oof[m]).tolist()} for m in MODELS},
    }
    for m in MODELS:
        rs = [r for r in rows if r["model"] == m]
        summary[m] = {k: [float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs], ddof=1))]
                      for k in ("acc", "macro_f1", "bal_acc", "epochs", "train_s")}
        summary[m]["per_class"] = {c: {k: float(np.mean([r["per_class"][c][k] for r in rs])) for k in ("precision", "recall", "f1-score")} for c in CLASSES}
        summary[m]["corrupt"] = {k: [float(np.mean([r["corrupt"][k] for r in rs])), float(np.std([r["corrupt"][k] for r in rs], ddof=1))] for k in CORRUPTIONS}
        summary[m]["history0"] = next(r["history"] for r in rs if r["fold"] == 0)
    summary["lc"] = {f"{m}|{f}": [float(np.mean([r["acc"] for r in lc if r["model"] == m and r["frac"] == f])),
                                  float(np.std([r["acc"] for r in lc if r["model"] == m and r["frac"] == f], ddof=1)),
                                  int(np.mean([r["n_train"] for r in lc if r["model"] == m and r["frac"] == f]))]
                     for m in ("compact_cnn", "mobilenetv2_ft") for f in a.fractions}
    json.dump({"rows": rows, "lc": lc}, open(out / "runs.json", "w"))
    json.dump(summary, open(out / "summary.json", "w"))
    print("@@SUMMARY@@" + json.dumps(summary, separators=(",", ":")) + "@@END@@")
    print("@@RUNS@@" + base64.b64encode(gzip.compress(json.dumps({"rows": rows, "lc": lc}).encode())).decode() + "@@END@@")


if __name__ == "__main__":
    main()
