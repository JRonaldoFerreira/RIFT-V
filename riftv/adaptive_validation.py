"""Independent validation data, appended after the unchanged discovery IDs.

No downloads or serial operations occur here. The preparation CLI accepts an
official MNIST npz (x_test/y_test) or an explicitly preprocessed test pool.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from riftv.adaptive_sfi import sha256
from riftv.config import load_config


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        def pick(keys):
            return next(data[k].copy() for k in keys if k in data)
        x = pick(("images", "x_test", "x"))
        y = pick(("labels", "y_test", "y"))
        ids = next((data[k].copy() for k in ("test_indices", "indices") if k in data), np.arange(len(y)))
    if x.ndim != 4 or y.ndim != 1 or ids.ndim != 1 or len(x) != len(y) or len(ids) != len(y):
        raise ValueError("Expected NHWC images and matching one-dimensional labels/IDs.")
    if not np.isfinite(x).all() or not np.issubdtype(y.dtype, np.integer) or np.any(y < 0):
        raise ValueError("Images must be finite and labels nonnegative integers.")
    if (not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0)
            or len(set(ids.tolist())) != len(ids)):
        raise ValueError("Dataset original IDs must be unique nonnegative integers.")
    return x.astype(np.float32), y.astype(np.int64), ids.astype(np.int64)


def image_hash(image):
    """Canonical normalized MNIST pixels, with shape and little-endian encoding.

    Float32 rounding at 1/255 boundaries is removed. Other image domains retain
    their exact float32 representation; labels never participate in the hash.
    """
    x = np.asarray(image, dtype="<f4")
    if x.min() >= 0 and x.max() <= 1 and np.allclose(x * 255, np.rint(x * 255), atol=2e-5, rtol=0):
        payload = b"u8:" + np.rint(x * 255).astype(np.uint8).tobytes()
    else:
        payload = b"f32:" + x.tobytes()
    return hashlib.sha256(str(x.shape).encode() + payload).hexdigest()


def _manifest_path(path):
    return Path(path).with_suffix(".manifest.json")


def examined_images(cfg):
    hashes, ids, provenance = set(), set(), []
    for value in cfg.adaptive.validation.previously_examined_npz:
        path = cfg.resolve_path(value)
        x, _, indices = load_arrays(path)
        hashes.update(image_hash(image) for image in x)
        ids.update(indices.tolist())
        provenance.append({"path": str(path.resolve()), "sha256": sha256(path)})
    return hashes, ids, provenance


def prepare_validation(cfg, pool_path, partition="MNIST test"):
    v = cfg.adaptive.validation
    v.validate()
    if not v.enabled:
        raise ValueError("Enable adaptive.validation first.")
    destination = cfg.resolve_path(v.subset_npz)
    if destination.resolve() in (cfg.subset_npz_path.resolve(), Path(pool_path).resolve()):
        raise ValueError("Validation output must be separate from the original and input pool.")
    if destination.exists() or _manifest_path(destination).exists():
        raise FileExistsError("Validation data already exists; use a new destination to preserve provenance.")
    original, _, original_ids = load_arrays(cfg.subset_npz_path)
    # Only raw MNIST test data gets implicit preprocessing: normalize and pad.
    with np.load(pool_path, allow_pickle=False) as data:
        raw = data["x_test"] if "x_test" in data else None
        if raw is not None and raw.ndim == 3:
            if raw.dtype != np.uint8 or raw.shape[1:] != (28, 28):
                raise ValueError("Raw MNIST requires uint8 [N,28,28] test images.")
            x = raw.astype(np.float32)[..., None] / np.float32(255)
            if original.shape[1:] == (32, 32, 1):
                x = np.pad(x, ((0, 0), (2, 2), (2, 2), (0, 0)))
            y = data["y_test"].copy()
            ids = np.arange(len(y))
        else:
            x, y, ids = load_arrays(pool_path)
    if x.shape[1:] != original.shape[1:] or y.ndim != 1 or len(x) != len(y):
        raise ValueError("Validation preprocessing/shape differs from the discovery dataset.")
    if not np.isfinite(x).all() or not np.issubdtype(y.dtype, np.integer) or np.any(y < 0):
        raise ValueError("Invalid test pool.")
    forbidden = {image_hash(img) for img in original}
    examined_hashes, examined_ids, examined_provenance = examined_images(cfg)
    forbidden.update(examined_hashes)
    hashes = [image_hash(img) for img in x]
    # Exclude duplicates within the pool too, without silently replacing selected images.
    unique, seen = [], set(forbidden)
    forbidden_ids = set(original_ids.tolist())
    forbidden_ids.update(examined_ids)
    for i, digest in enumerate(hashes):
        if digest not in seen and int(ids[i]) not in forbidden_ids:
            unique.append(i)
            seen.add(digest)
    rng = np.random.default_rng(v.seed)
    def draw(candidates, n):
        if len(candidates) < n:
            raise ValueError(f"Insufficient independent images: requested {n}, available {len(candidates)}.")
        return rng.permutation(candidates)[:n].tolist()
    selected = draw([i for i in unique if y[i] == cfg.adaptive.source_class], v.source_samples)
    controls = [i for i in unique if y[i] != cfg.adaptive.source_class]
    if v.stratify_controls:
        classes = sorted(set(y[y != cfg.adaptive.source_class].tolist()))
        if not classes:
            raise ValueError("No control classes in test pool.")
        # No capacity redistribution: an undersupplied stratum is an explicit error.
        for j, label in enumerate(classes):
            selected += draw([i for i in controls if y[i] == label],
                             v.control_samples // len(classes) + int(j < v.control_samples % len(classes)))
    else:
        selected += draw(controls, v.control_samples)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, images=x[selected], labels=y[selected], test_indices=ids[selected])
    manifest = {"schema_version": 3, "partition": partition,
                "model_sha256": sha256(cfg.tflite_path),
                "preprocessing": "normalized NHWC float32; raw MNIST padded by 2 for 32x32 models",
                "input_pool_sha256": sha256(Path(pool_path)), "input_pool": str(Path(pool_path).resolve()),
                "original_subset_sha256": sha256(cfg.subset_npz_path),
                "previously_examined": examined_provenance,
                "subset_sha256": sha256(destination), "selection": asdict(v),
                "source_class": cfg.adaptive.source_class, "target_class": cfg.adaptive.target_class,
                "requested": {"source": v.source_samples, "control": v.control_samples},
                "selected": {"source": v.source_samples, "control": v.control_samples},
                "image_ids": ids[selected].tolist(), "labels": y[selected].tolist(),
                "image_sha256": [hashes[i] for i in selected], "overlap_count": 0,
                "sharing_policy": "Reused for transitions with the same source and selection; shared images are not independent replications"}
    _manifest_path(destination).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return destination


def validation_data(cfg):
    """Verify file identity, selection intent, counts, IDs and content disjointness."""
    v = cfg.adaptive.validation
    if not v.enabled:
        return None
    path = cfg.resolve_path(v.subset_npz)
    manifest = json.loads(_manifest_path(path).read_text(encoding="utf-8"))
    revised = (cfg.adaptive.workflow.enabled or "diverse" in cfg.adaptive.search_methods or cfg.adaptive.pool_policy == "stratified"
               or cfg.adaptive.combination_domain == "inter_operator")
    if revised and manifest.get("schema_version", 1) < 3:
        raise ValueError("Validation belongs to a previous methodology; prepare NEW unexamined images for V3.")
    requested_selection = asdict(v)
    recorded_selection = dict(manifest["selection"])
    # Historical manifests predate this optional exclusion list.
    recorded_selection.setdefault("previously_examined_npz", [])
    if manifest.get("schema_version", 1) >= 2:
        # A generated YAML may spell the same destination as an absolute path.
        # File location is not a sampling choice; content hashes still bind it.
        requested_selection.pop("subset_npz")
        recorded_selection.pop("subset_npz")
    if (manifest["original_subset_sha256"] != sha256(cfg.subset_npz_path)
            or manifest["subset_sha256"] != sha256(path)
            or recorded_selection != requested_selection
            or manifest["source_class"] != cfg.adaptive.source_class
            or (manifest.get("schema_version", 1) < 2 and manifest["target_class"] != cfg.adaptive.target_class)):
        raise ValueError("Validation provenance/config/hash differs; prepare a new validation dataset.")
    if manifest.get("model_sha256", sha256(cfg.tflite_path)) != sha256(cfg.tflite_path):
        raise ValueError("Validation model identity changed; prepare a new independent dataset.")
    x, y, ids = load_arrays(path)
    original, _, original_ids = load_arrays(cfg.subset_npz_path)
    hashes = [image_hash(img) for img in x]
    examined_hashes, examined_ids, provenance = examined_images(cfg)
    if (set(hashes) & examined_hashes or set(ids.tolist()) & examined_ids
            or manifest.get("previously_examined", []) != provenance):
        raise ValueError("Validation overlaps previously examined images or exclusion provenance changed.")
    if x.shape[1:] != original.shape[1:] or set(hashes) & {image_hash(img) for img in original}:
        raise ValueError("Validation shape differs or overlaps the original SFI images.")
    if set(ids.tolist()) & set(original_ids.tolist()):
        raise ValueError("Validation original IDs overlap the original SFI images.")
    if (len(set(hashes)) != len(hashes) or hashes != manifest["image_sha256"]
            or ids.tolist() != manifest["image_ids"] or y.tolist() != manifest["labels"]):
        raise ValueError("Validation content/IDs differ from provenance.")
    if int(sum(y == cfg.adaptive.source_class)) != v.source_samples or int(sum(y != cfg.adaptive.source_class)) != v.control_samples:
        raise ValueError("Validation selected counts differ from requested counts.")
    return x, y, ids, manifest


def validation_exposure(cfg, out, context=None, selection_hash=None):
    """A fresh subset can be exposed by one frozen experiment, with safe resume."""
    if not cfg.adaptive.workflow.enabled:
        return
    from riftv.adaptive_storage import atomic_write_json
    path = cfg.resolve_path(cfg.adaptive.validation.subset_npz).with_suffix(".usage.json")
    identity = {"experiment": str(Path(out).resolve()),
                "subset_sha256": sha256(cfg.resolve_path(cfg.adaptive.validation.subset_npz))}
    if context is not None:
        identity.update(context=context, selected_groups_sha256=selection_hash)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if any(old.get(k) != v for k, v in identity.items()):
            raise ValueError("Independent dataset already exposed in another experiment/selection; prepare NEW unexamined images.")
    elif context is not None:
        # Persist before the first independent golden inference, even if it crashes.
        atomic_write_json(path, identity)


def labels_from_validation(cfg):
    return validation_data(cfg)[1]


def compiled_dataset(cfg, out):
    data = validation_data(cfg)
    if data is None:
        return cfg.subset_npz_path, None
    x, y, ids = load_arrays(cfg.subset_npz_path)
    vx, vy, vi, manifest = data
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    combined = out / "adaptive_compiled_images.npz"
    np.savez_compressed(combined, images=np.concatenate((x, vx)), labels=np.concatenate((y, vy)),
                        test_indices=np.concatenate((ids, vi)))
    (out / "validation_dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return combined, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--mnist-npz", required=True, type=Path, help="Local official mnist.npz with x_test/y_test")
    parser.add_argument("--partition", default="MNIST test")
    args = parser.parse_args()
    print(prepare_validation(load_config(args.config), args.mnist_npz, args.partition))


if __name__ == "__main__":
    main()
