"""
Transfer learning training script for the flower classifier.

- Merges all Train folders from Set_A ... Set_Z
- Uses EfficientNetB0 with ImageNet weights + light fine-tuning
- Saves the best model to `model_efficientnet.keras` and class order to `class_names.txt`

Run: `python train_efficientnet.py`
"""

from __future__ import annotations

import pathlib
import zipfile
from collections import Counter, defaultdict

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0

AUTOTUNE = tf.data.AUTOTUNE

DATASET_URLS = {
    "A": "https://raw.githubusercontent.com/AdTekDev/EmT.DS/main/EmT%20Test%2001/Set_A.zip",
    "B": "https://raw.githubusercontent.com/AdTekDev/EmT.DS/main/EmT%20Test%2001/Set_B.zip",
    "C": "https://raw.githubusercontent.com/AdTekDev/EmT.DS/main/EmT%20Test%2001/Set_C.zip",
    "X": "https://raw.githubusercontent.com/AdTekDev/EmT.DS/main/EmT%20Test%2001/Set_X.zip",
    "Y": "https://raw.githubusercontent.com/AdTekDev/EmT.DS/main/EmT%20Test%2001/Set_Y.zip",
    "Z": "https://raw.githubusercontent.com/AdTekDev/EmT.DS/main/EmT%20Test%2001/Set_Z.zip",
}
DATASET_KEYS = ["A", "B", "C", "X", "Y", "Z"]

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
VAL_SPLIT = 0.2
SEED = 42

EPOCHS_HEAD = 15
EPOCHS_FINE = 10
FINE_TUNE_AT = 200  # unfreeze top layers after this index

MODEL_PATH = "model_efficientnet.keras"
CLASS_NAMES_FILE = "class_names.txt"


def normalize_label(name: str) -> str:
    """Lowercase and normalize separators for consistent labels."""
    name = name.lower().replace("_", " ").replace("-", " ")
    tokens = name.split()
    # Drop trailing numeric tokens commonly present in test filenames (e.g., "hoa ban 011")
    while tokens and tokens[-1].isdigit():
        tokens.pop()
    name = " ".join(tokens) if tokens else name
    return name


def ensure_dataset(key: str) -> pathlib.Path:
    """Download and extract a dataset split if missing."""
    target_dir = pathlib.Path(f"Set_{key}")
    if (target_dir / "Train").exists():
        return target_dir

    zip_path = pathlib.Path(f"Set_{key}.zip")
    if not zip_path.exists():
        url = DATASET_URLS.get(key)
        if not url:
            raise ValueError(f"No download URL for set {key}")
        zip_path = pathlib.Path(
            tf.keras.utils.get_file(
                fname=f"Set_{key}.zip",
                origin=url,
                cache_dir=str(pathlib.Path(".").resolve()),
                cache_subdir="",
                extract=False,
            )
        )

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(path=pathlib.Path("."))

    if (target_dir / "Train").exists():
        return target_dir
    raise RuntimeError(f"Set_{key} could not be extracted")


def collect_training_samples():
    allowed_ext = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths: list[str] = []
    labels: list[str] = []
    label_to_display: dict[str, str] = {}

    for key in DATASET_KEYS:
        try:
            ds_dir = ensure_dataset(key)
        except Exception as exc:  # noqa: PERF203 - explicit logging
            print(f"Skip Set_{key}: {exc}")
            continue

        train_dir = ds_dir / "Train"
        if not train_dir.exists():
            continue

        for class_dir in train_dir.iterdir():
            if not class_dir.is_dir():
                continue
            _, _, cls_name = class_dir.name.partition(" - ")
            cls_name = cls_name.strip() or class_dir.name
            label_key = normalize_label(cls_name)
            label_to_display.setdefault(label_key, cls_name)

            for img_path in class_dir.glob("*"):
                if img_path.suffix.lower() in allowed_ext:
                    image_paths.append(str(img_path))
                    labels.append(label_key)

    if not image_paths:
        raise RuntimeError("No training images found.")

    return image_paths, labels, label_to_display


def stratified_split(paths, labels, val_split: float, seed: int):
    """Split train/val per class to keep class balance."""
    rng = np.random.default_rng(seed)
    per_class = defaultdict(list)
    for path, lbl in zip(paths, labels):
        per_class[lbl].append(path)

    train_paths, train_labels, val_paths, val_labels = [], [], [], []
    for lbl, items in per_class.items():
        items = np.array(items)
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_split))) if len(items) > 1 else 0
        n_val = min(n_val, len(items) - 1) if len(items) > 1 else 0
        val_items = items[:n_val]
        train_items = items[n_val:]
        if len(train_items) == 0 and len(items) > 0:
            train_items = val_items[:1]
            val_items = val_items[1:]

        train_paths.extend(train_items.tolist())
        train_labels.extend([lbl] * len(train_items))
        val_paths.extend(val_items.tolist())
        val_labels.extend([lbl] * len(val_items))

    return train_paths, train_labels, val_paths, val_labels


def load_image(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32)
    return img, label


def make_dataset(paths, labels, shuffle: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)
    ds = ds.cache()
    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(AUTOTUNE)
    return ds


def build_model(num_classes: int):
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name="augmentation",
    )

    base_model = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        pooling="avg",
        input_shape=IMG_SIZE + (3,),
    )
    base_model.trainable = False

    inputs = layers.Input(shape=IMG_SIZE + (3,), name="image")
    x = data_augmentation(inputs)
    x = base_model(x, training=False)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def enable_fine_tuning(model: tf.keras.Model, lr: float, fine_tune_at: int):
    base_model = model.get_layer("efficientnetb0")
    base_model.trainable = True
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def collect_test_samples(class_to_index):
    test_paths, test_labels, skipped = [], [], []
    compact_map = {k.replace(" ", ""): v for k, v in class_to_index.items()}
    for key in DATASET_KEYS:
        test_dir = pathlib.Path(f"Set_{key}") / "Test"
        if not test_dir.exists():
            continue

        for img_path in sorted(test_dir.glob("*")):
            stem = img_path.stem
            parts = stem.split("_", 1)
            name_part = parts[1] if len(parts) > 1 else parts[0]
            label_key = normalize_label(name_part)
            label_key_compact = label_key.replace(" ", "")
            if label_key in class_to_index:
                test_paths.append(str(img_path))
                test_labels.append(class_to_index[label_key])
            elif label_key_compact in compact_map:
                test_paths.append(str(img_path))
                test_labels.append(compact_map[label_key_compact])
            else:
                skipped.append(img_path.name)
    return test_paths, test_labels, skipped


def save_class_names(class_ids, label_to_display):
    with open(CLASS_NAMES_FILE, "w", encoding="utf-8") as f:
        for cid in class_ids:
            f.write(f"{label_to_display.get(cid, cid)}\n")


def main():
    tf.keras.utils.set_random_seed(SEED)

    image_paths, labels, label_to_display = collect_training_samples()
    print(f"Found {len(image_paths)} images across {len(label_to_display)} classes.")

    class_ids = sorted(label_to_display.keys())
    class_to_index = {cid: i for i, cid in enumerate(class_ids)}
    labels_idx = [class_to_index[lbl] for lbl in labels]

    train_paths, train_labels, val_paths, val_labels = stratified_split(
        image_paths, labels_idx, VAL_SPLIT, SEED
    )
    print(f"Train: {len(train_paths)} | Val: {len(val_paths)}")

    class_counts = Counter(train_labels)
    class_weight = {
        idx: len(train_labels) / (len(class_counts) * count)
        for idx, count in class_counts.items()
    }
    print("Class weights:", class_weight)

    train_ds = make_dataset(train_paths, train_labels, shuffle=True)
    val_ds = make_dataset(val_paths, val_labels, shuffle=False)

    model = build_model(num_classes=len(class_ids))

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
        ),
    ]

    print("Stage 1: train classification head")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_HEAD,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )

    print("Stage 2: fine-tune upper EfficientNet blocks")
    model = enable_fine_tuning(model, lr=5e-5, fine_tune_at=FINE_TUNE_AT)
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINE,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )

    print("Evaluating best checkpoint...")
    model = tf.keras.models.load_model(MODEL_PATH)
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"Validation accuracy: {val_acc:.4f}")

    test_paths, test_labels, skipped = collect_test_samples(class_to_index)
    if test_paths:
        test_ds = make_dataset(test_paths, test_labels, shuffle=False)
        test_loss, test_acc = model.evaluate(test_ds, verbose=0)
        print(f"Known-class test accuracy: {test_acc:.4f}")
    if skipped:
        skipped_unique = sorted(set(skipped))
        print(f"Skipped test images (class not in training): {len(skipped_unique)}")
        print(skipped_unique)

    save_class_names(class_ids, label_to_display)
    print(f"Saved model -> {MODEL_PATH}")
    print(f"Saved class names -> {CLASS_NAMES_FILE}")


if __name__ == "__main__":
    main()
