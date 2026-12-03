import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from riftv.adaptive_sfi import sha256
from riftv.config import load_config


@pytest.fixture
def adaptive_fixture(tmp_path):
    """Synthetic provenance for unit tests only; not a hardware SFI campaign."""
    repo = Path(__file__).resolve().parents[1]
    source = tmp_path / "source"
    source.mkdir()
    subset = tmp_path / "subset.npz"
    np.savez(subset, images=np.zeros((4, 28, 28, 1), dtype=np.float32),
             labels=np.array([1, 0, 1, 0]), test_indices=np.arange(4))
    model = repo / "models" / "lenet5_mnist_int8.tflite"
    (source / "firmware.bin").write_bytes(b"synthetic fixture; not ESP32 firmware")
    (source / "config.yaml").write_text("synthetic_fixture: true\n", encoding="utf-8")
    records = []
    for bit in [6, 7]:
        for image, label in enumerate([1, 0, 1, 0]):
            records.append(dict(event="result", phase="fault", mode="fault", fault_model="register",
                                fault_id=bit, image_id=image, label=label, pred_class=8 if label == 1 else 0,
                                golden_pred_class_ref=label, status="ok", injection_status="injected",
                                inferred=False, operator_index=3, time_slot_index=0, time_slot_count=1,
                                register_id=16, bit_index=bit))
    csv = source / "classified_results.csv"
    pd.DataFrame(records).to_csv(csv, index=False)
    raw_csv = source / "results.csv"
    pd.DataFrame(records).to_csv(raw_csv, index=False)
    selected_csv = source / "selected_register_faults.csv"
    pd.DataFrame([dict(fault_id=bit, op_index=3, time_slot_index=0,
                       time_slot_count=1, register_id=16, bit_index=bit)
                  for bit in [6, 7]]).to_csv(selected_csv, index=False)
    manifest = dict(campaign_type="register", fault_duration="transient", adaptive_enabled=False,
                    model_sha256=sha256(model), subset_sha256=sha256(subset),
                    firmware_sha256=sha256(source / "firmware.bin"), config_sha256=sha256(source / "config.yaml"),
                    classified_results_sha256=sha256(csv), results_sha256=sha256(raw_csv),
                    selected_faults_sha256=sha256(selected_csv), selected_faults_count=2,
                    sampling={"seed": 1337},
                    resolved_config={"campaign": {"register": {
                        "registers": ["a7"], "bits": "all", "slot_count": 1,
                        "target_ops": ["CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"]}}})
    (source / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    raw = dict(experiment={"name": "fixture"}, model={"tflite": str(model), "subset_npz": str(subset)},
               campaign={"type": "register", "fault_duration": "transient",
                         "register": {"slot_count": 1, "registers": ["a7"]}},
               firmware={"src_dir": str(tmp_path / "firmware")},
               adaptive={"enabled": True, "initial_sfi_csv": str(csv), "candidate_pool_size": 2,
                         "beam_width": 2, "max_group_evaluations": 3, "random_seeds": [42],
                         "search_image_ids": [0, 1], "holdout_image_ids": [2, 3]},
               output={"dir": str(tmp_path / "out")})
    path = tmp_path / "adaptive.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_config(path), source, raw
