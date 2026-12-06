"""Bounded atomic writes and explicitly audited storage-only resume compatibility."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time


# Only these released source files may be substituted on a legacy resume.
# Each pair contains the LF and CRLF SHA256 of the exact reviewed source.
LEGACY_STORAGE_HOSTS = {
    "adaptive_campaign.py": ("8bb95f6d71f8db988b8f7d91355ce3473b7d8634271f8b56ca5736a98859ef03",
                             "21070dafb67a74074d982be7f2029add6a6c7c104968e7f9b3a9ef90de7466e4"),
    "adaptive_search.py": ("3ccc52c6635f8c455ee0ac0993bbf9fb1f042a0992487e7a8e4c40fd120d4098",
                           "63bdc78826ff711dda4f23a619384509d311b63504858954261b26201e91b239"),
}
PATCHED_STORAGE_HOSTS = {
    "adaptive_campaign.py": ("4a9fc7b72064222db79a7f7b6415c24b8fb7fb0764996964e8af0f12234a281e",
                             "76eb430943ef2373a28103ae1a0fd447d31325b5a620cbdd5faee2844fa62e7d"),
    "adaptive_search.py": ("a1ebfed74db1ad50768947b7ed03ba5d3b3d9173f0baa72ae397ea62bd02a52e",
                           "5d073880cd14cf8d0593d4bf1b37da77532a7393b9570d9b67f311a683aac0af"),
}


def atomic_write_text(path: Path, text: str):
    """Keep the old target intact until a complete, flushed sibling can replace it.

    Windows readers (including indexers/scanners) may briefly deny deletion of
    an otherwise writable file. Retry only its access/sharing/lock errors, for
    at most 3.25 seconds of backoff; never unlink the destination as a fallback.
    A failed write/replace retains its unique temporary file for diagnosis.
    """
    path = Path(path)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(10):
            try:
                temporary.replace(path)
                return
            except OSError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 9:
                    raise
                time.sleep(min(.05 * 2 ** attempt, .5))
    except OSError as exc:
        if hasattr(exc, "add_note"):
            exc.add_note(f"Atomic write did not complete; previous target retained. Temporary file: {temporary}")
        raise


def atomic_write_json(path: Path, value):
    # Serialize before opening a temporary file; reject nonfinite scientific data.
    atomic_write_text(path, json.dumps(value, indent=2, allow_nan=False))


def context_digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def storage_compatible_context(current: dict, previous: dict | None) -> dict:
    """Preserve an old identity only for the exact, listed persistence patch.

    All other host sources, config, split, SFI source, firmware, datasets and
    golden identities must still hash to the original context. The caller
    records the actual runtime sources separately in the manifest. Unlisted
    changes use their real identity and fail the normal session-context check.
    """
    if previous is None or context_digest(current) == previous.get("context"):
        return current
    from riftv.adaptive_compatibility import observability_compatible_context
    compatible = observability_compatible_context(current, previous)
    if compatible is not current:
        return compatible
    old = previous.get("host_code_sha256", {})
    new = current["host_code_sha256"]
    recorded_runtime = previous.get("storage_compatibility", {}).get("runtime_host_code_sha256")
    if recorded_runtime is not None and recorded_runtime != new:
        return current
    if set(new) - set(old) != {"adaptive_storage.py"} or set(old) - set(new):
        return current
    changed = {name for name in old if old[name] != new[name]}
    if changed != set(LEGACY_STORAGE_HOSTS):
        return current
    if any(old[name] not in LEGACY_STORAGE_HOSTS[name]
           or new[name] not in PATCHED_STORAGE_HOSTS[name] for name in changed):
        return current
    compatible = {**current, "host_code_sha256": old}
    return compatible if context_digest(compatible) == previous.get("context") else current
