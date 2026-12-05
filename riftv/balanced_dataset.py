"""Frozen, stratified MNIST test selection. Never overwrites historical data."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from riftv.adaptive_sfi import sha256
from riftv.adaptive_storage import atomic_write_json
from riftv.adaptive_validation import image_hash, load_arrays


def mnist_pool(cfg, override=None):
    path = (Path(override) if override else cfg.resolve_path(cfg.balanced_dataset.input_npz)
            if cfg.balanced_dataset.input_npz else Path.home() / ".keras/datasets/mnist.npz")
    if not path.is_file():
        raise FileNotFoundError(f"Official MNIST test NPZ absent: {path}. Supply --mnist-pool (x_test/y_test).")
    return path


def read_mnist_test(path):
    with np.load(path, allow_pickle=False) as data:
        raw, labels = data["x_test"], data["y_test"]
    if (raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[1:] != (28, 28)
            or labels.shape != (len(raw),) or not np.issubdtype(labels.dtype, np.integer)
            or set(labels.tolist()) != set(range(10))):
        raise ValueError("Expected official MNIST test uint8 [N,28,28] and labels 0..9")
    images = np.pad(raw.astype(np.float32)[..., None] / np.float32(255),
                    ((0, 0), (2, 2), (2, 2), (0, 0)))
    return images, labels.astype(np.int64)


def prepare_balanced(cfg, pool_path=None):
    b = cfg.balanced_dataset
    pool = mnist_pool(cfg, pool_path)
    destination = cfg.subset_npz_path
    mp = destination.with_suffix(".manifest.json")
    if destination.resolve() == pool.resolve():
        raise ValueError("Output cannot replace the input pool")
    if destination.exists() or mp.exists():
        manifest = verify_balanced(cfg)
        if manifest["input_pool_sha256"] != sha256(pool):
            raise ValueError("Input pool changed; choose a new dataset filename")
        return destination
    x, y = read_mnist_test(pool)
    hashes = [image_hash(img) for img in x]
    rng = np.random.default_rng(b.seed)
    selected, seen = [], set()
    for label in range(10):
        chosen = []
        # Deduplication precedes quota completion; no image is selected twice.
        for index in rng.permutation(np.flatnonzero(y == label)):
            if hashes[index] not in seen:
                chosen.append(int(index))
                seen.add(hashes[index])
            if len(chosen) == b.images_per_class:
                break
        if len(chosen) != b.images_per_class:
            raise ValueError(f"Class {label} has insufficient distinct images for quota {b.images_per_class}")
        selected.extend(chosen)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, images=x[selected], labels=y[selected],
                        test_indices=np.array(selected, dtype=np.int64))
    manifest = {"schema_version": 2, "protocol": "search-validation-v2", "dataset": "MNIST", "partition": "test",
                "input_pool": str(pool.resolve()), "input_pool_sha256": sha256(pool),
                "subset_sha256": sha256(destination), "selection_seed": b.seed,
                "images_per_class": b.images_per_class,
                "distribution": dict(Counter(map(str, y[selected]))),
                "original_ids": selected, "labels": y[selected].tolist(),
                "image_sha256": [hashes[i] for i in selected],
                "preprocessing": {"input": "uint8 28x28", "normalization": "float32 / 255",
                                  "padding": [2, 2, 2, 2], "shape": [32, 32, 1], "dtype": "float32"},
                "split": {"search": list(range(len(selected)))},
                "duplicates": {"original_ids": 0, "image_hashes": 0},
                "interpretation": "40 per class is an initial cost/support compromise, not a precision guarantee"}
    atomic_write_json(mp, manifest)
    verify_balanced(cfg)
    return destination


def verify_balanced(cfg):
    path = cfg.subset_npz_path
    m = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    b = cfg.balanced_dataset
    if m.get("protocol") != "search-validation-v2" or "holdout" in m.get("split", {}):
        raise ValueError("Legacy balanced search/holdout manifest: preserve it and prepare a NEW dataset path.")
    if (m["subset_sha256"] != sha256(path) or m["selection_seed"] != b.seed
            or m["images_per_class"] != b.images_per_class):
        raise ValueError("Balanced dataset hash/selection differs from configuration")
    x, y, ids = load_arrays(path)
    hashes = list(map(image_hash, x))
    search = m["split"]["search"]
    if (x.shape != (10 * b.images_per_class, 32, 32, 1)
            or x.min() < 0 or x.max() > 1 or np.any(x[:, :2]) or np.any(x[:, -2:])
            or np.any(x[:, :, :2]) or np.any(x[:, :, -2:])
            or len(set(hashes)) != len(x) or hashes != m["image_sha256"]
            or ids.tolist() != m["original_ids"] or y.tolist() != m["labels"]
            or search != list(range(len(y)))):
        raise ValueError("Balanced content, IDs, preprocessing, duplicates or split invalid")
    for label in range(10):
        if (sum(y == label) != b.images_per_class or sum(y[search] == label) != b.images_per_class
                or m["distribution"].get(str(label)) != b.images_per_class):
            raise ValueError("Balanced class/split quota differs from frozen manifest")
    return m
