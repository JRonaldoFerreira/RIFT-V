"""Check the interrupted campaign on a disposable copy, without serial access."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import tempfile

from riftv.adaptive_search import AdaptiveSearch, RegisterFault
from riftv.adaptive_sfi import import_sfi, labels_from_subset, sha256, split_images
from riftv.adaptive_storage import context_digest, storage_compatible_context
from riftv.adaptive_validation import validation_data
from riftv.config import load_config


class NewHardwareRequired(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg, run = load_config(args.config), args.run_dir.resolve()
    names = ["checkpoint.json", "checkpoint.tmp", "manifest.json", "observations.jsonl", "protocol.jsonl"]
    before = {name: sha256(run / name) for name in names}
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    state = json.loads((run / "checkpoint.json").read_text(encoding="utf-8"))
    pending = json.loads((run / "checkpoint.tmp").read_text(encoding="utf-8"))
    split = split_images(cfg)
    validation = validation_data(cfg)
    validation_manifest = None
    if validation is not None:
        _, labels, _, validation_manifest = validation
        start = len(labels_from_subset(cfg.subset_npz_path))
        split["validation"] = list(range(start, start + len(labels)))
    current = {key: manifest[key] for key in ("config", "split", "validation_dataset", "firmware_hash",
               "capabilities", "source", "model_sha256", "campaign", "configured_firmware",
               "host_code_sha256", "golden_identity")}
    code_root = Path(__file__).resolve().parents[1] / "riftv"
    current.update(config=asdict(cfg.adaptive), campaign=asdict(cfg.campaign),
                   configured_firmware=asdict(cfg.firmware), split=split,
                   validation_dataset=validation_manifest, source=sha256(run / "sfi_source_manifest.json"),
                   model_sha256=sha256(cfg.tflite_path), host_code_sha256={name: sha256(code_root / name)
                       for name in [*manifest["host_code_sha256"], "adaptive_storage.py"]})
    compatible = storage_compatible_context(current, manifest)
    assert context_digest(compatible) == state["context"] == manifest["context"]
    assert pending["context"] == state["context"] and pending["fingerprint"] == state["fingerprint"]
    assert pending["cache"] == state["cache"]  # The uncommitted change was cache reuse only.
    with tempfile.TemporaryDirectory(prefix="riftv_checkpoint_resume_") as directory:
        scratch = Path(directory)
        # Re-audit the SFI input in the copy; never rewrite the experiment's files.
        pool = import_sfi(cfg, scratch, split_images(cfg))
        assert sha256(scratch / "sfi_source_manifest.json") == manifest["source"]
        shutil.copy2(run / "checkpoint.json", scratch / "checkpoint.json")

        def stop_before_hardware(_):
            raise NewHardwareRequired

        search = AdaptiveSearch(cfg.adaptive, pool, stop_before_hardware, scratch, state["context"])
        beam = search.run("beam")
        assert len(search.methods["beam"]) == 90 and len(search.cache) == 90
        assert beam == state["cache"][state["summaries"]["beam"]["best_signature"]]
        try:
            search.run("random", 1337)
        except NewHardwareRequired:
            pass
        else:
            raise AssertionError("Expected a new hardware candidate after reusing cached scores")
        resumed_random = len(search.methods["random:1337"])
        assert resumed_random >= len(state["methods"]["random:1337"])
        assert len(search.cache) == 90
    assert {name: sha256(run / name) for name in names} == before
    report = {"committed_beam": len(state["methods"]["beam"]),
              "committed_random_1337": len(state["methods"]["random:1337"]),
              "pending_random_1337": len(pending["methods"]["random:1337"]),
              "physical_groups_retained": len(state["cache"]),
              "random_reuses_on_disposable_copy": resumed_random,
              "original_context_preserved": True, "scientific_config_and_source_audit_match": True,
              "original_files_sha256": before, "original_files_unchanged": True,
              "pending_file_promoted": False, "hil_executed": False,
              "firmware_identity_scope": "frozen manifest; live handshake/golden still required on resume"}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
