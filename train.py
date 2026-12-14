"""Potato leaf disease classification: compact CNN vs. MobileNetV2 transfer learning.

Each run draws a fresh stratified 70/15/15 split, so test images never reach training.
Usage: python train.py --data PlantVillage --runs 5 --out results
       python train.py --runs 1 --models compact_cnn --save potato_cnn.keras
"""
import argparse, json, os, time
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras
from keras import layers
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

CLASSES = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]
BATCH = 32


def list_images(root):
    paths, labels = [], []
    for i, c in enumerate(CLASSES):
        for p in sorted((Path(root) / c).iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                paths.append(str(p)); labels.append(i)
    return np.array(paths), np.array(labels)


def make_ds(paths, labels, size, training, seed):
    def load(p, y):
        img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        return tf.image.resize(img, (size, size)), y
    ds = tf.data.Dataset.from_tensor_slices((paths, labels)).map(load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(paths), seed=seed)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)


def augmentation(seed):
    return keras.Sequential([layers.RandomFlip("horizontal_and_vertical", seed=seed),
                             layers.RandomRotation(0.2, seed=seed)], name="augment")


def compact_cnn(seed):
    """The original 6-block CNN (about 184k parameters)."""
    blocks = []
    for f in (32, 64, 64, 64, 64, 64):
        blocks += [layers.Conv2D(f, 3, activation="relu"), layers.MaxPooling2D()]
    return keras.Sequential([keras.Input((256, 256, 3)), layers.Rescaling(1 / 255), augmentation(seed), *blocks,
                             layers.Flatten(), layers.Dense(64, activation="relu"),
                             layers.Dense(len(CLASSES), activation="softmax")], name="compact_cnn")


def mobilenet(seed):
    base = keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    base.trainable = False
    x = inp = keras.Input((224, 224, 3))
    x = augmentation(seed)(x)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    return keras.Model(inp, layers.Dense(len(CLASSES), activation="softmax")(x), name="mobilenetv2")


MODELS = {"compact_cnn": (compact_cnn, 256, 50, 1e-3), "mobilenetv2": (mobilenet, 224, 30, 1e-3)}


def run(name, split, seed, save=None):
    build, size, epochs, lr = MODELS[name]
    keras.utils.set_random_seed(seed)
    (xtr, ytr), (xva, yva), (xte, yte) = split
    tr, va, te = make_ds(xtr, ytr, size, True, seed), make_ds(xva, yva, size, False, seed), make_ds(xte, yte, size, False, seed)
    model = build(seed)
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    stop = keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
    t0 = time.time()
    hist = model.fit(tr, validation_data=va, epochs=epochs, callbacks=[stop], verbose=0)
    train_s = time.time() - t0
    if save:
        model.save(save)
    t0 = time.time()
    prob = model.predict(te, verbose=0)
    infer_ms = 1000 * (time.time() - t0) / len(yte)
    pred = prob.argmax(1)
    rep = classification_report(yte, pred, target_names=CLASSES, output_dict=True, zero_division=0)
    return {"model": name, "seed": seed, "params": model.count_params(),
            "trainable": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
            "epochs_run": len(hist.history["loss"]), "train_s": train_s, "infer_ms": infer_ms,
            "acc": float((pred == yte).mean()), "macro_f1": float(f1_score(yte, pred, average="macro")),
            "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score")} for c in CLASSES},
            "cm": confusion_matrix(yte, pred, labels=range(len(CLASSES))).tolist(),
            "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="PlantVillage")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--out", default="results")
    ap.add_argument("--save", help="save the last trained model here (.keras) for the API")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths, labels = list_images(a.data)
    results = []
    for seed in range(a.runs):
        xtr, xtmp, ytr, ytmp = train_test_split(paths, labels, test_size=0.3, stratify=labels, random_state=seed)
        xva, xte, yva, yte = train_test_split(xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
        assert not set(xte) & set(xtr) and not set(xte) & set(xva)
        split = ((xtr, ytr), (xva, yva), (xte, yte))
        for name in a.models:
            r = run(name, split, seed, a.save if seed == a.runs - 1 and name == a.models[-1] else None)
            results.append(r)
            print(f"seed {seed} {name}: acc {r['acc']:.4f} F1 {r['macro_f1']:.4f} "
                  f"epochs {r['epochs_run']} {r['train_s']:.0f}s", flush=True)
            json.dump({"counts": {c: int((labels == i).sum()) for i, c in enumerate(CLASSES)},
                       "split_sizes": [len(xtr), len(xva), len(xte)], "runs": results},
                      open(f"{a.out}/results.json", "w"), indent=1)
    for name in a.models:
        rs = [r for r in results if r["model"] == name]
        acc, f1 = np.array([r["acc"] for r in rs]), np.array([r["macro_f1"] for r in rs])
        print(f"{name}: acc {acc.mean():.4f}±{acc.std(ddof=1) if len(rs) > 1 else 0:.4f} "
              f"macro-F1 {f1.mean():.4f}±{f1.std(ddof=1) if len(rs) > 1 else 0:.4f}")


if __name__ == "__main__":
    main()
