"""Deterministic bounded beam search, random comparison and resumable cache."""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

from riftv.config import AdaptiveConfig, DISCOVERY_REGISTER_EXCLUSIONS


@dataclass(frozen=True, order=True)
class RegisterFault:
    op: int
    slot: int
    slots: int
    reg: int
    bit: int

    def __post_init__(self):
        if any(type(v) is not int for v in asdict(self).values()):
            raise ValueError("Fault coordinates must be integers.")
        if not (0 <= self.op < 32 and 0 <= self.slot < self.slots <= 255
                and 0 <= self.reg < 31 and 0 <= self.bit < 32):
            raise ValueError("Invalid RegisterFI coordinates.")
        if self.reg in {item["register_id"] for item in DISCOVERY_REGISTER_EXCLUSIONS.values()}:
            raise ValueError("Structural registers are excluded from directed discovery.")


def canonical_group(faults: Iterable[RegisterFault]) -> tuple[RegisterFault, ...]:
    group = tuple(sorted(faults))
    if not 1 <= len(group) <= 2 or len(set(group)) != len(group):
        raise ValueError("A dynamic group must contain 1 or 2 distinct faults.")
    if len({(f.op, f.slot, f.slots) for f in group}) != 1:
        raise ValueError("Adaptive pilot requires the same operator and slot.")
    return group


def signature(faults: Iterable[RegisterFault]) -> str:
    return json.dumps([asdict(f) for f in canonical_group(faults)], sort_keys=True, separators=(",", ":"))


def group_id(faults: Iterable[RegisterFault]) -> int:
    return int(hashlib.sha256(signature(faults).encode()).hexdigest()[:7], 16)


def selection_key(score: dict, cfg: AdaptiveConfig) -> tuple:
    acceptable = (score["source_attempts"] >= cfg.min_source_attempts
                  and score["control_attempts"] >= cfg.min_control_attempts
                  and score["availability"] >= 1 - cfg.max_unavailability
                  and score["application_coverage"] >= cfg.min_application_coverage)
    return (int(acceptable), score["asr_integral"], score["preservation_integral"],
            -score["group_size"], score["availability"], score["application_coverage"])


class AdaptiveSearch:
    """Cache key includes the immutable experiment context supplied by the caller.

    Evaluations commit atomically after a complete group; an interrupted group is
    rerun and its individual attempts remain in the observation log.
    """

    def __init__(self, cfg: AdaptiveConfig, pool: list[RegisterFault], evaluate: Callable,
                 output_dir: Path, context: str):
        self.cfg, self.pool, self.evaluate = cfg, list(dict.fromkeys(pool)), evaluate
        self.out = Path(output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.context = context
        self.cache: dict[str, dict] = {}
        self.methods: dict[str, list[str]] = {}
        self.beam: list[str] = []
        self.path = self.out / "checkpoint.json"
        if self.path.exists():
            state = json.loads(self.path.read_text(encoding="utf-8"))
            if state["context"] != context:
                raise ValueError("Checkpoint context differs (firmware/data/config/SFI). Use a new run directory.")
            self.cache, self.methods = state["cache"], state["methods"]
            self.beam = state.get("beam", [])

    def _save(self):
        state = {"context": self.context, "seed": self.cfg.seed, "cache": self.cache,
                 "methods": self.methods, "beam": self.beam,
                 "evaluations": len(self.cache)}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(self.path)

    def _one(self, group, method):
        group = canonical_group(group)
        key = signature(group)
        order = self.methods.setdefault(method, [])
        if key in order:
            return self.cache[key]
        with (self.out / "candidates.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"method": method, "signature": key, "cached": key in self.cache}) + "\n")
        if key not in self.cache:
            score = self.evaluate(group)
            self.cache[key] = {**score, "group_size": len(group), "group_id": group_id(group),
                               "faults": [asdict(f) for f in group]}
            self.cache[key]["constraints_satisfied"] = bool(selection_key(self.cache[key], self.cfg)[0])
        order.append(key)
        self._save()
        return self.cache[key]

    def _best(self, keys):
        # Stable canonical signature breaks ties identically across resumes.
        return sorted(keys, key=lambda k: (tuple(-v for v in selection_key(self.cache[k], self.cfg)), k))

    def run(self, method="beam", seed=None):
        budget = self.cfg.max_group_evaluations
        method_id = method if seed is None else f"{method}:{seed}"
        if method not in ("beam", "random", "exhaustive"):
            raise ValueError(f"Unknown adaptive search method: {method}")
        if method == "exhaustive":
            # An exhaustive label is valid only for the entire declared pool.
            total = len(self.pool) + (sum(
                (a.op, a.slot, a.slots) == (b.op, b.slot, b.slots)
                for a, b in itertools.combinations(self.pool, 2)
            ) if self.cfg.max_group_size == 2 else 0)
            if total > budget:
                raise ValueError(f"Exhaustive subspace needs {total} evaluations; budget is {budget}.")
        # Confirm all retained SFI individuals under this firmware and images.
        for fault in self.pool:
            if len(self.methods.get(method_id, [])) >= budget:
                break
            self._one((fault,), method_id)
        singles = [signature((f,)) for f in self.pool if signature((f,)) in self.cache]
        self.beam = self._best(singles)[:self.cfg.beam_width]
        if self.cfg.max_group_size == 2:
            pairs = []
            beam_faults = {RegisterFault(**self.cache[k]["faults"][0]) for k in self.beam}
            for a, b in itertools.combinations(self.pool, 2):
                try:
                    group = canonical_group((a, b))
                except ValueError:
                    continue
                if method != "beam" or a in beam_faults or b in beam_faults:
                    pairs.append(group)
            if method == "random":
                random.Random(self.cfg.seed if seed is None else seed).shuffle(pairs)
            for group in pairs:
                key = signature(group)
                if key not in self.methods.get(method_id, []) and len(self.methods.get(method_id, [])) >= budget:
                    break
                score = self._one(group, method_id)
                if (method == "beam" and self.cfg.stop_policy == "target_asr"
                        and score["asr_integral"] >= self.cfg.target_asr
                        and selection_key(score, self.cfg)[0]):
                    break
        keys = self.methods.get(method_id, [])
        if not keys:
            raise ValueError("No candidates evaluated.")
        self.beam = self._best(keys)[:self.cfg.beam_width]
        self._save()
        return self.cache[self.beam[0]]
