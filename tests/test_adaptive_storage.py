"""Atomic checkpoint failures, real Windows sharing locks and audited resume."""
import ctypes
import errno
import json
import os
from pathlib import Path

import pytest

from riftv import adaptive_storage as storage
from riftv.adaptive_campaign import AdaptiveCampaign
from riftv.adaptive_protocol import DynamicClient
from riftv.adaptive_search import AdaptiveSearch
from riftv.adaptive_sfi import sha256
from riftv.config import AdaptiveConfig
from test_adaptive_campaign import CampaignMock
from test_adaptive_progress import RecordingProgress, faults, score


def windows_error(code):
    error = PermissionError(errno.EACCES, "simulated Windows sharing lock")
    error.winerror = code
    return error


@pytest.mark.parametrize("code", [5, 32, 33])
def test_transient_windows_lock_retries_replace_without_touching_previous(tmp_path, monkeypatch, code):
    target = tmp_path / "checkpoint.json"
    target.write_text('{"old": true}', encoding="utf-8")
    old = target.read_bytes()
    replace = Path.replace
    attempts, sleeps = [], []

    def locked(path, destination):
        attempts.append(path)
        if len(attempts) <= 3:
            assert target.read_bytes() == old
            assert json.loads(path.read_text()) == {"new": True}
            raise windows_error(code)
        return replace(path, destination)

    monkeypatch.setattr(Path, "replace", locked)
    monkeypatch.setattr(storage.time, "sleep", sleeps.append)
    storage.atomic_write_json(target, {"new": True})
    assert json.loads(target.read_text()) == {"new": True}
    assert len(attempts) == 4 and len(set(attempts)) == 1
    assert sleeps == [.05, .1, .2]
    assert not list(tmp_path.glob("*.tmp"))


def test_permanent_lock_is_bounded_and_retains_valid_checkpoint_and_pending_file(tmp_path, monkeypatch):
    target = tmp_path / "checkpoint.json"
    target.write_text('{"committed": 90}', encoding="utf-8")
    stale = tmp_path / "checkpoint.tmp"
    stale.write_text("old pending evidence", encoding="utf-8")
    before = target.read_bytes()
    attempts, sleeps = [], []

    def locked(path, destination):
        attempts.append(path)
        raise windows_error(5)

    monkeypatch.setattr(Path, "replace", locked)
    monkeypatch.setattr(storage.time, "sleep", sleeps.append)
    with pytest.raises(PermissionError):
        storage.atomic_write_json(target, {"committed": 91})
    assert len(attempts) == 10 and sum(sleeps) == 3.25
    assert target.read_bytes() == before
    assert json.loads(attempts[-1].read_text()) == {"committed": 91}
    assert stale.read_text() == "old pending evidence"


@pytest.mark.parametrize("error", [PermissionError(errno.EACCES, "Unix permissions"),
                                   OSError(errno.ENOSPC, "disk full"), windows_error(87)])
def test_unrelated_storage_error_is_not_retried(tmp_path, monkeypatch, error):
    target = tmp_path / "checkpoint.json"
    target.write_text("old", encoding="utf-8")
    calls = []

    def fail(path, destination):
        calls.append(path)
        raise error

    monkeypatch.setattr(Path, "replace", fail)
    monkeypatch.setattr(storage.time, "sleep", lambda _: pytest.fail("unrelated error retried"))
    with pytest.raises(OSError) as caught:
        storage.atomic_write_json(target, {"new": True})
    assert caught.value is error and len(calls) == 1
    assert target.read_text() == "old"


def test_fsync_failure_preserves_previous_checkpoint(tmp_path, monkeypatch):
    target = tmp_path / "checkpoint.json"
    target.write_text("old", encoding="utf-8")

    def fail(_):
        raise OSError(errno.ENOSPC, "disk full during flush")

    monkeypatch.setattr(storage.os, "fsync", fail)
    with pytest.raises(OSError, match="disk full"):
        storage.atomic_write_json(target, {"new": True})
    assert target.read_text() == "old"


def test_nonfinite_data_does_not_create_temporary_files(tmp_path):
    with pytest.raises(ValueError):
        storage.atomic_write_json(tmp_path / "checkpoint.json", {"asr": float("nan")})
    assert not list(tmp_path.iterdir())


def test_checkpoint_retry_keeps_single_hardware_evaluation_and_resumes_from_cache(tmp_path, monkeypatch):
    cfg, pool, calls = AdaptiveConfig(max_group_evaluations=3), faults(2), []

    def evaluate(group):
        calls.append(group)
        return score(group)

    progress = RecordingProgress()
    search = AdaptiveSearch(cfg, pool, evaluate, tmp_path, "same", progress.callback)
    search._progress_start("beam")
    replace = Path.replace
    failures = []

    def locked(path, destination):
        if destination.name == "checkpoint.json" and len(failures) < 3:
            failures.append(path)
            raise windows_error(5)
        return replace(path, destination)

    monkeypatch.setattr(Path, "replace", locked)
    monkeypatch.setattr(storage.time, "sleep", lambda _: None)
    result = search._one((pool[0],), "beam")
    assert len(calls) == progress.methods["beam"].completed == 1
    assert len(failures) == 3
    resumed = AdaptiveSearch(cfg, pool, lambda _: pytest.fail("hardware replayed"), tmp_path, "same")
    assert resumed._one((pool[0],), "beam") == result


def test_failed_second_checkpoint_keeps_first_committed_group(tmp_path, monkeypatch):
    cfg, pool = AdaptiveConfig(max_group_evaluations=3), faults(2)
    search = AdaptiveSearch(cfg, pool, score, tmp_path, "same")
    search._one((pool[0],), "beam")
    before = search.path.read_bytes()
    replace = Path.replace

    def locked(path, destination):
        if destination.name == "checkpoint.json":
            raise windows_error(5)
        return replace(path, destination)

    monkeypatch.setattr(Path, "replace", locked)
    monkeypatch.setattr(storage.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError):
        search._one((pool[1],), "beam")
    assert search.path.read_bytes() == before
    resumed = AdaptiveSearch(cfg, pool, score, tmp_path, "same")
    assert len(resumed.cache) == len(resumed.methods["beam"]) == 1


def test_trajectory_export_failure_does_not_lose_committed_group(tmp_path, monkeypatch):
    search = AdaptiveSearch(AdaptiveConfig(max_group_evaluations=3), faults(2), score, tmp_path, "same")
    replace = Path.replace

    def locked(path, destination):
        if destination.name == "search_trajectory.jsonl":
            raise windows_error(5)
        return replace(path, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", locked)
        patch.setattr(storage.time, "sleep", lambda _: None)
        with pytest.warns(RuntimeWarning, match="Checkpoint committed"):
            search._one((faults(2)[0],), "beam")
    resumed = AdaptiveSearch(search.cfg, search.pool, score, tmp_path, "same")
    resumed._save()
    assert len(resumed.cache) == 1
    assert [json.loads(s) for s in (tmp_path / "search_trajectory.jsonl").read_text().splitlines()] == resumed.events


@pytest.mark.skipif(os.name != "nt", reason="requires a native Windows sharing lock")
def test_real_windows_reader_without_delete_sharing_releases_during_retry(tmp_path, monkeypatch):
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                  wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    target = tmp_path / "checkpoint.json"
    target.write_text("old", encoding="utf-8")
    handle = kernel.CreateFileW(str(target), 0x80000000, 3, None, 3, 0x80, None)
    assert handle != wintypes.HANDLE(-1).value, ctypes.get_last_error()
    sleeps = []

    def release(delay):
        nonlocal handle
        sleeps.append(delay)
        assert target.read_text() == "old"
        assert kernel.CloseHandle(handle)
        handle = None

    monkeypatch.setattr(storage.time, "sleep", release)
    try:
        storage.atomic_write_json(target, {"new": True})
    finally:
        if handle is not None:
            kernel.CloseHandle(handle)
    assert sleeps == [.05]  # The first actual os.replace was denied by Windows.
    assert json.loads(target.read_text()) == {"new": True}


def compatibility_fixture():
    old = {name: values[0] for name, values in storage.LEGACY_STORAGE_HOSTS.items()}
    old["adaptive_protocol.py"] = "unchanged protocol"
    previous = {"host_code_sha256": old, "config": {"seed": 1337}, "split": [1, 2],
                "firmware_hash": "same firmware", "golden_identity": [[1, 1, 1]]}
    previous["context"] = storage.context_digest(previous)
    current = {key: value for key, value in previous.items() if key != "context"}
    current["host_code_sha256"] = {**old, **{name: values[0] for name, values in
                                          storage.PATCHED_STORAGE_HOSTS.items()},
                                   "adaptive_storage.py": "actual runtime helper"}
    return current, previous


def test_only_listed_storage_patch_can_preserve_legacy_context():
    current, previous = compatibility_fixture()
    compatible = storage.storage_compatible_context(current, previous)
    assert storage.context_digest(compatible) == previous["context"]
    assert compatible["host_code_sha256"] == previous["host_code_sha256"]
    assert current["host_code_sha256"] != previous["host_code_sha256"]


def test_subsequent_legacy_resume_rejects_changed_storage_helper():
    current, previous = compatibility_fixture()
    previous["storage_compatibility"] = {"runtime_host_code_sha256": dict(current["host_code_sha256"])}
    current["host_code_sha256"]["adaptive_storage.py"] = "unreviewed helper change"
    assert storage.storage_compatible_context(current, previous) is current


@pytest.mark.parametrize("field,value", [("config", {"seed": 42}), ("split", [2, 3]),
                                         ("firmware_hash", "changed"), ("golden_identity", [[1, 1, 8]])])
def test_storage_compatibility_rejects_scientific_identity_changes(field, value):
    current, previous = compatibility_fixture()
    current[field] = value
    assert storage.storage_compatible_context(current, previous) is current


@pytest.mark.parametrize("name", ["adaptive_campaign.py", "adaptive_search.py", "adaptive_protocol.py"])
def test_storage_compatibility_rejects_unlisted_host_source(name):
    current, previous = compatibility_fixture()
    current["host_code_sha256"][name] = "unreviewed source change"
    assert storage.storage_compatible_context(current, previous) is current


@pytest.mark.parametrize("name", ["adaptive_campaign.py", "adaptive_search.py"])
def test_approved_storage_patch_hash_matches_actual_source(name):
    root = Path(storage.__file__).parent
    assert sha256(root / name) in storage.PATCHED_STORAGE_HOSTS[name]


def test_campaign_resumes_legacy_storage_context_without_replaying_observations(adaptive_fixture, tmp_path):
    cfg, _, _ = adaptive_fixture
    out = tmp_path / "legacy_resume"
    mock = CampaignMock(cfg)
    client = DynamicClient(mock, cfg.serial)
    AdaptiveCampaign(cfg, out, client, RecordingProgress("off")).search()
    manifest_path, checkpoint_path = out / "manifest.json", out / "checkpoint.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["host_code_sha256"].pop("adaptive_storage.py")
    manifest["host_code_sha256"].update({name: values[0] for name, values in
                                         storage.LEGACY_STORAGE_HOSTS.items()})
    identity = {key: manifest[key] for key in ("config", "split", "validation_dataset", "firmware_hash",
                "capabilities", "source", "model_sha256", "campaign", "configured_firmware",
                "host_code_sha256", "golden_identity")}
    legacy_context = manifest["context"] = storage.context_digest(identity)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    checkpoint = json.loads(checkpoint_path.read_text())
    checkpoint["context"] = legacy_context
    checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    before = (out / "observations.jsonl").read_bytes()
    dispatched = len([cmd for cmd in mock.commands if cmd["cmd"] == "run_dynamic"])
    AdaptiveCampaign(cfg, out, client, RecordingProgress("off")).search()
    AdaptiveCampaign(cfg, out, client, RecordingProgress("off")).search()
    resumed_manifest = json.loads(manifest_path.read_text())
    assert resumed_manifest["context"] == legacy_context
    assert resumed_manifest["host_code_sha256"] == manifest["host_code_sha256"]
    assert resumed_manifest["storage_compatibility"]["context_preserved"]
    actual_runtime = resumed_manifest["storage_compatibility"]["runtime_host_code_sha256"]
    assert actual_runtime["adaptive_storage.py"] == sha256(Path(storage.__file__))
    assert (out / "observations.jsonl").read_bytes() == before
    assert len([cmd for cmd in mock.commands if cmd["cmd"] == "run_dynamic"]) == dispatched
