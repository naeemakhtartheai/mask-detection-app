"""Train the mask classifier (MobileNetV2 transfer learning).

Usage:
    python training/train.py --data path/to/dataset --out backend/mask_detector_model.h5

The dataset folder must contain two sub-folders: with_mask/ and without_mask/.
We used the open dataset from github.com/chandrikadeb7/Face-Mask-Detection (MIT).
"""
import argparse
import json

import numpy as np
import tensorflow as tf
from tensorflow import keras

IMG = 224
CLASS_NAMES = ["Mask", "No Mask"]  # with_mask -> 0, without_mask -> 1 (alphabetical folder order)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="backend/mask_detector_model.h5")
    ap.add_argument("--epochs", type=int, default=4)
    args = ap.parse_args()

    kw = dict(image_size=(IMG, IMG), batch_size=32, seed=42, validation_split=0.2, label_mode="int")
    train = keras.utils.image_dataset_from_directory(args.data, subset="training", **kw)
    val = keras.utils.image_dataset_from_directory(args.data, subset="validation", **kw)
    assert train.class_names == ["with_mask", "without_mask"], train.class_names

    aug = keras.Sequential([keras.layers.RandomFlip("horizontal"), keras.layers.RandomRotation(0.08),
                            keras.layers.RandomZoom(0.15), keras.layers.RandomContrast(0.2)])
    base = keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False, weights="imagenet")
    base.trainable = False

    inp = keras.Input((IMG, IMG, 3))          # expects RGB pixels in 0-255
    x = aug(inp)
    x = keras.layers.Rescaling(1 / 127.5, offset=-1)(x)   # MobileNetV2 input range
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(2, activation="softmax")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train.prefetch(tf.data.AUTOTUNE), validation_data=val.prefetch(tf.data.AUTOTUNE), epochs=args.epochs)

    y_true, y_pred = [], []
    for xb, yb in val:
        y_true += list(yb.numpy())
        y_pred += list(model.predict(xb, verbose=0).argmax(1))
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    cm = [[int(((y_true == i) & (y_pred == j)).sum()) for j in range(2)] for i in range(2)]
    metrics = {"val_accuracy": float((y_true == y_pred).mean()), "confusion_matrix": cm, "classes": CLASS_NAMES,
               "val_images": int(len(y_true))}
    for i, c in enumerate(CLASS_NAMES):
        tp = cm[i][i]; prec = tp / max(1, sum(cm[r][i] for r in range(2))); rec = tp / max(1, sum(cm[i]))
        metrics[c] = {"precision": round(prec, 4), "recall": round(rec, 4)}
    print(json.dumps(metrics, indent=2))
    with open("training/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    model.save(args.out)


if __name__ == "__main__":
    main()
