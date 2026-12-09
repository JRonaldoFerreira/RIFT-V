"""Feedback-driven multilevel search with bounded, resumable method budgets."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Iterable

from riftv.config import AdaptiveConfig, DISCOVERY_REGISTER_EXCLUSIONS, MAX_DYNAMIC_FAULTS
from riftv.adaptive_storage import atomic_write_json, atomic_write_text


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


def canonical_group(faults: Iterable[RegisterFault], domain="intra_operator") -> tuple[RegisterFault, ...]:
    group = tuple(sorted(faults))
    if not 1 <= len(group) <= MAX_DYNAMIC_FAULTS or len(set(group)) != len(group):
        raise ValueError(f"A dynamic group needs 1..{MAX_DYNAMIC_FAULTS} distinct faults.")
    if domain == "mixed":
        domain = group_domain(group)
    if domain == "intra_operator":
        if len({(f.op, f.slot, f.slots) for f in group}) != 1:
            raise ValueError("Adaptive groups require the same operator and slot.")
    elif domain == "inter_operator":
        if len(group) > 2 or len({f.op for f in group}) != len(group):
            raise ValueError("Experimental inter_operator groups require at most two distinct operators.")
    else:
        raise ValueError("Unknown combination domain.")
    return group


def group_domain(faults):
    return "inter_operator" if len({f.op for f in faults}) > 1 else "intra_operator"


def signature(faults: Iterable[RegisterFault]) -> str:
    faults = tuple(faults)
    return json.dumps([asdict(f) for f in canonical_group(faults, group_domain(faults))], sort_keys=True, separators=(",", ":"))


def group_id(faults: Iterable[RegisterFault]) -> int:
    return int(hashlib.sha256(signature(faults).encode()).hexdigest()[:7], 16)


def neural_selection_value(score, cfg):
    if getattr(cfg, "selection_policy", "asr_then_preservation") != "asr_preservation_target_margin":
        return ()
    value = score.get("target_margin_gain_integral")
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Target-margin selection requires a finite target_margin_gain_integral score.")
    return (value,)


def selection_key(score: dict, cfg: AdaptiveConfig) -> tuple:
    if not score.get("evaluation_completed", True):
        # Even an infeasible COMPLETE evaluation outranks a censored one.
        # Bounds describe the frozen set, never a selected subset estimate.
        return (-1, score.get("asr_lower_bound", 0.), score.get("preservation_lower_bound", 0.),
                -score["group_size"], score["availability"], score["application_coverage"])
    acceptable = (score["source_attempts"] >= cfg.min_source_attempts
                  and score["control_attempts"] >= cfg.min_control_attempts
                  and score["availability"] >= 1 - cfg.max_unavailability
                  and score["application_coverage"] >= cfg.min_application_coverage)
    return (int(acceptable), score["asr_integral"], score["preservation_integral"],
            *neural_selection_value(score, cfg),
            -score["group_size"], score["availability"], score["application_coverage"])


def temporal_search_pool(cfg, pool):
    """Bounded temporal expansion of audited spatial seeds; no borrowed scores.

    Preserve the original coordinates and namespaces. Choose compatible blocks
    (up to max_group_size per original context) so new slots support intra-op
    combinations as well as distributed pairs. All singles are measured anew
    by every strategy, consuming its existing budget and shared physical cache.
    """
    pool = list(dict.fromkeys(pool))
    w = cfg.workflow
    if not w.temporal_search_enabled:
        return pool
    # Consolidated workflow audits an original single-slot campaign. Filtering
    # makes expansion idempotent when rebuilding plans from an expanded pool.
    buckets = defaultdict(list)
    for fault in pool:
        if fault.slots == 1:
            buckets[(fault.op, fault.slot, fault.slots)].append(fault)
    seeds = []
    ordered = sorted(buckets.values(), key=lambda bucket: -min(len(bucket), cfg.max_group_size))
    for bucket in ordered:
        seeds.extend(bucket[:min(cfg.max_group_size, w.temporal_faults - len(seeds))])
        if len(seeds) == w.temporal_faults:
            break
    for fault in pool:
        if len(seeds) == w.temporal_faults:
            break
        if fault.slots == 1 and fault not in seeds:
            seeds.append(fault)
    return list(dict.fromkeys([*pool, *(replace(fault, slot=slot, slots=w.temporal_slot_count)
                                      for fault in seeds for slot in range(w.temporal_slot_count))]))


class GroupDomain:
    """Compatibility buckets permit exact counts and lazy enumeration/unranking."""

    def __init__(self, pool, max_size, combination_domain="intra_operator"):
        if type(max_size) is not int or not 1 <= max_size <= MAX_DYNAMIC_FAULTS:
            raise ValueError(f"max_group_size must be in 1..{MAX_DYNAMIC_FAULTS}.")
        self.pool = list(dict.fromkeys(pool))
        self.combination_domain = combination_domain
        if combination_domain not in ("intra_operator", "inter_operator", "mixed"):
            raise ValueError("Unknown combination domain.")
        if combination_domain == "inter_operator" and max_size > 2:
            raise ValueError("Interoperator domain is restricted to pairs.")
        buckets = defaultdict(list)
        for f in self.pool:
            canonical_group((f,))
            buckets[(f.op, f.slot, f.slots)].append(f)
        self.buckets = [tuple(sorted(buckets[k])) for k in sorted(buckets)]
        self.max_size = min(max_size, max(map(len, self.buckets), default=0))
        self.blocks = [(k, bucket, math.comb(len(bucket), k))
                       for k in range(1, self.max_size + 1)
                       for bucket in self.buckets if len(bucket) >= k]
        self.cross_blocks = []
        if combination_domain == "mixed" and max_size >= 2:
            ops = defaultdict(list)
            for f in sorted(self.pool):
                ops[f.op].append(f)
            self.cross_blocks = [(2, (tuple(left), tuple(right)), len(left)*len(right))
                                 for left, right in itertools.combinations(ops.values(), 2)]
            self.blocks += self.cross_blocks
            if self.cross_blocks:
                self.max_size = max(self.max_size, 2)
        if combination_domain == "inter_operator":
            ops = defaultdict(list)
            for f in sorted(self.pool):
                ops[f.op].append(f)
            self.max_size = min(max_size, len(ops))
            self.blocks = [(1, tuple(self.pool), len(self.pool))] if self.pool else []
            if self.max_size == 2:
                self.blocks += [(2, (tuple(left), tuple(right)), len(left)*len(right))
                                for left, right in itertools.combinations(ops.values(), 2)]
        self.counts = {k: sum(n for size, _, n in self.blocks if size == k)
                       for k in range(1, self.max_size + 1)}
        self.total = sum(self.counts.values())

    def cross_block(self, k, bucket):
        return k == 2 and (self.combination_domain == "inter_operator" or
                           (self.combination_domain == "mixed" and isinstance(bucket[0], tuple)))

    def groups(self, min_size=1):
        for k, bucket, _ in self.blocks:
            if k >= min_size:
                if self.cross_block(k, bucket):
                    yield from itertools.product(*bucket)
                else:
                    yield from itertools.combinations(bucket, k)

    def at(self, rank, min_size=2, max_size=None):
        """Lexicographic combination unranking without storing combinations."""
        if type(rank) is not int or rank < 0:
            raise IndexError("Group rank outside domain.")
        for k, bucket, count in self.blocks:
            if k < min_size or (max_size is not None and k > max_size):
                continue
            if rank >= count:
                rank -= count
                continue
            if self.cross_block(k, bucket):
                left, right = bucket
                return left[rank // len(right)], right[rank % len(right)]
            chosen, start = [], 0
            for remaining in range(k, 0, -1):
                for i in range(start, len(bucket) - remaining + 1):
                    n = math.comb(len(bucket) - i - 1, remaining - 1)
                    if rank < n:
                        chosen.append(bucket[i])
                        start = i + 1
                        break
                    rank -= n
            return tuple(chosen)
        raise IndexError("Group rank outside domain.")

    def random_groups(self, seed, min_size=2, max_size=None):
        # Lazy Fisher-Yates: uniform without replacement over ALL nonsingle groups.
        # Memory is O(evaluations), independent of the combinatorial domain.
        rng = random.Random(seed)
        remaining = sum(n for k, n in self.counts.items()
                        if k >= min_size and (max_size is None or k <= max_size))
        swaps = {}
        while remaining:
            pos = rng.randrange(remaining)
            rank = swaps.get(pos, pos)
            remaining -= 1
            replacement = swaps.pop(remaining, remaining)
            if pos != remaining:
                swaps[pos] = replacement
            yield self.at(rank, min_size, max_size)


def stratified_order(items, seed):
    """Seeded round-robin across operator/slot/register contexts, ignoring bits."""
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for key in sorted(items):
        group = items[key][0]
        context = tuple(sorted({(f.op, f.slot, f.slots, f.reg) for f in group}))
        buckets[context].append(key)
    contexts = sorted(buckets)
    rng.shuffle(contexts)
    for keys in buckets.values():
        rng.shuffle(keys)
    while contexts:
        next_contexts = []
        for context in contexts:
            yield buckets[context].pop()
            if buckets[context]:
                next_contexts.append(context)
        contexts = next_contexts


def diverse_seed_rows(ranking, size, seed):
    if not ranking or size <= 0:
        return []
    # Architectural context AND observed behaviour. ASR is exploratory only;
    # zero-ASR, preserved and disruptive seeds get a turn too.
    def behaviour(row):
        return ("directed" if row.get("asr_integral", 0) > 0 else "zero_asr",
                "preserved" if row.get("preservation_integral", 0) >= .8 else "disruptive")
    buckets = defaultdict(list)
    for row in ranking:
        f = row["fault"]
        buckets[(f["op"], f["slot"], f["slots"], f["reg"], *behaviour(row))].append(row)
    rng = random.Random(seed)
    contexts = sorted(buckets)
    rng.shuffle(contexts)
    for values in buckets.values():
        rng.shuffle(values)
    selected = [ranking[0]]  # Keep the strongest individual as an independent baseline.
    # A rare behavioural stratum must not disappear just because its context
    # occurred late in the seeded round-robin. Reserve one per behaviour first.
    behaviours = sorted({behaviour(r) for r in ranking})
    for category in behaviours:
        if len(selected) < size and category not in {behaviour(r) for r in selected}:
            selected.append(rng.choice([r for r in ranking if behaviour(r) == category]))
    operators = sorted({r["fault"]["op"] for r in ranking})
    rng.shuffle(operators)
    for op in operators:
        if len(selected) < size and op not in {r["fault"]["op"] for r in selected}:
            selected.append(rng.choice([r for r in ranking if r["fault"]["op"] == op]))
    while contexts and len(selected) < size:
        remaining = []
        for key in contexts:
            row = buckets[key].pop()
            if row not in selected and len(selected) < size:
                selected.append(row)
            if buckets[key]:
                remaining.append(key)
        contexts = remaining
    return selected


def comparison_pool(cfg, pool):
    """Reduced domain is an explicit SFI-ranked prefix, frozen before HIL scores."""
    pool = list(dict.fromkeys(pool))
    cfg.exhaustive.validate()
    if cfg.exhaustive.domain == "reduced_pool":
        n = cfg.exhaustive.pool_size
        if n > len(pool):
            raise ValueError("exhaustive.pool_size exceeds the effective SFI pool.")
        return pool[:n]
    return pool


def validate_search_budget(cfg, domain):
    minimum = len(domain.pool) + max(0, domain.max_size - 1)
    if not domain.pool:
        raise ValueError("No valid candidates.")
    if cfg.max_group_evaluations < minimum:
        raise ValueError(f"Budget needs at least {minimum} evaluations: all "
                         f"{len(domain.pool)} individuals and one per reachable later level.")


class AdaptiveSearch:
    """Commit finalized evaluations (including explicit censoring); replay interruptions."""

    CHECKPOINT_VERSION = 2

    def __init__(self, cfg: AdaptiveConfig, pool: list[RegisterFault], evaluate: Callable,
                 output_dir: Path, context: str, progress: Callable | None = None):
        self.cfg, self.evaluate = cfg, evaluate
        self.progress = progress
        self._reported_best = {}
        self.original_pool = list(dict.fromkeys(pool))
        self.pool = comparison_pool(cfg, pool)
        self.domain = GroupDomain(self.pool, cfg.max_group_size, cfg.combination_domain)
        self.out = Path(output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.context = context
        self.fingerprint = hashlib.sha256(json.dumps({
            "config": asdict(cfg), "pool": [asdict(f) for f in self.original_pool],
            "version": self.CHECKPOINT_VERSION,
        }, sort_keys=True).encode()).hexdigest()
        self.cache: dict[str, dict] = {}
        self.methods: dict[str, list[str]] = {}
        self.levels: dict[str, dict] = {}
        self.summaries: dict[str, dict] = {}
        self.events: list[dict] = []
        self.beam: list[str] = []
        self.path = self.out / "checkpoint.json"
        if self.path.exists():
            state = json.loads(self.path.read_text(encoding="utf-8"))
            if (state.get("version") != self.CHECKPOINT_VERSION
                    or state.get("context") != context or state.get("fingerprint") != self.fingerprint):
                raise ValueError("Checkpoint context/config/pool/schema differs. Use a new run directory.")
            self.cache, self.methods = state["cache"], state["methods"]
            self.levels, self.summaries = state["levels"], state["summaries"]
            self.events, self.beam = state["events"], state["beam"]
        if cfg.max_group_evaluations >= self.domain.total:
            warnings.warn(f"Budget {cfg.max_group_evaluations} is not restrictive: the effective "
                          f"search domain contains {self.domain.total} valid groups.", UserWarning)
        self._write_domain()
        if self.progress is not None:
            attempts = defaultdict(lambda: [0, 0])
            requests = self.out / "candidates.jsonl"
            if requests.exists():
                with requests.open(encoding="utf-8") as fh:
                    for line in fh:
                        row = json.loads(line)
                        counts = attempts[row["method"]]
                        counts[0] += 1
                        counts[1] += int(not row["cached"])
            self._notify("search_ready", domain_size=self.domain.total, cache_size=len(self.cache),
                         plan=self.progress_plan(), methods=self.methods, summaries=self.summaries,
                         evaluations=[e for e in self.events if e["event"] == "evaluation"],
                         best=self.cache[self._best(self.cache)[0]] if self.cache else None,
                         attempts=dict(attempts), resumed=self.path.exists())

    def _notify(self, event, **fields):
        if self.progress is not None:
            self.progress({"event": event, **fields})

    def progress_plan(self):
        names = [*self.cfg.search_methods, *(f"random:{seed}" for seed in self.cfg.random_seeds)]
        if self.cfg.exhaustive.enabled:
            names.append("exhaustive")
        return {name: self.budget(name) for name in names}

    def _progress_start(self, method, limit=None):
        if self.progress is not None:
            keys = self.methods.get(method, [])
            best = self._best(keys)[0] if keys else None
            self._reported_best[method] = best
            self._notify("method_started", method=method, budget=2 if method == "pilot" else self.budget(method),
                         limit=min(self.budget(method), self.domain.total) if limit is None else limit,
                         best=self.cache[best] if best else None)

    def _write_domain(self):
        data = {"domain": self.cfg.exhaustive.domain, "combination_domain": self.cfg.combination_domain,
                "selection": f"Frozen {self.cfg.pool_policy} pool before current-firmware search",
                "original_pool_size": len(self.original_pool), "effective_pool_size": len(self.pool),
                "pool": [asdict(f) for f in self.pool], "valid_groups": self.domain.total,
                "groups_by_cardinality": self.domain.counts,
                "requested_max_group_size": self.cfg.max_group_size,
                "reachable_max_group_size": self.domain.max_size}
        data["selection_policy"] = self.cfg.selection_policy
        data["temporal_coordinates"] = [dict(op=op, slot=slot, slots=slots, candidates=n)
            for (op, slot, slots), n in sorted(Counter(
                (f.op, f.slot, f.slots) for f in self.pool).items())]
        if self.cfg.combination_domain == "mixed":
            data["pair_domains"] = {name: GroupDomain(self.pool, 2, name).counts.get(2, 0)
                                    for name in ("intra_operator", "inter_operator")}
            data["inter_operator_limit"] = "transient pairs on distinct operators only"
        (self.out / "search_domain.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _save(self):
        state = {"version": self.CHECKPOINT_VERSION, "context": self.context,
                 "fingerprint": self.fingerprint, "cache": self.cache, "methods": self.methods,
                 "beam": self.beam, "levels": self.levels, "events": self.events,
                 "summaries": self.summaries, "evaluations": len(self.cache)}
        atomic_write_json(self.path, state)
        # This projection is regenerated from atomic checkpoint state on resume.
        trajectory = self.out / "search_trajectory.jsonl"
        try:
            atomic_write_text(trajectory, "".join(json.dumps(e, allow_nan=False) + "\n" for e in self.events))
        except OSError as exc:
            warnings.warn(f"Checkpoint committed; trajectory export will be regenerated on resume: {exc}",
                          RuntimeWarning)

    def budget(self, method):
        return (self.cfg.exhaustive.max_group_evaluations if method == "exhaustive"
                else self.cfg.max_group_evaluations)

    def costs(self, method):
        """Separate committed physical groups from starts, including interrupted attempts."""
        keys = self.methods.get(method, [])
        completed = [e for e in self.events
                     if e["event"] == "evaluation" and e["method"] == method]
        physical = sum(e["physical_evaluations"] for e in completed)
        path = self.out / "candidates.jsonl"
        requests = ([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                    if path.exists() else [])
        attempts = [r for r in requests if r["method"] == method]
        return {
            "requested_group_evaluations": len(keys),
            "hardware_group_evaluations": physical,
            "physical_completed_group_evaluations": physical,
            "physical_group_attempts": sum(not r["cached"] for r in attempts),
            "request_attempts": len(attempts),
            "cache_reuses": len(keys) - physical,
            "physical_inferences_dispatched": sum(e.get("physical_inferences_dispatched", 0) for e in completed),
            "budget": self.budget(method),
            "summary": self.summaries.get(method, {}),
        }

    def _one(self, group, method, predecessor=None):
        group = canonical_group(group, self.cfg.combination_domain)
        if len(group) > self.cfg.max_group_size or any(f not in self.pool for f in group):
            raise ValueError("Group outside the configured search domain.")
        key = signature(group)
        order = self.methods.setdefault(method, [])
        if key in order:
            return self.cache[key]
        if len(order) >= self.budget(method):
            raise ValueError(f"Evaluation budget exhausted for {method}.")
        cached = key in self.cache
        with (self.out / "candidates.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"method": method, "signature": key, "cached": cached,
                                 "cardinality": len(group), "predecessor": predecessor}) + "\n")
        self._notify("group_started", method=method, cardinality=len(group), cached=cached,
                     signature=key, group_id=group_id(group))
        start = time.monotonic()
        try:
            if not cached:
                score = self.evaluate(group)
                self.cache[key] = {**score, "group_size": len(group), "group_id": group_id(group),
                                   "combination_domain": group_domain(group),
                                   "faults": [asdict(f) for f in group]}
                self.cache[key]["constraints_satisfied"] = selection_key(self.cache[key], self.cfg)[0] > 0
            order.append(key)
            self.events.append({"event": "evaluation", "method": method, "signature": key,
                                "cardinality": len(group), "predecessor": predecessor,
                                "logical_evaluations": len(order), "cached": cached,
                                "physical_evaluations": int(not cached),
                                "physical_inferences_dispatched": 0 if cached else self.cache[key].get("dispatched", 0),
                                "physical_elapsed_s": 0. if cached else time.monotonic() - start,
                                "score": self.cache[key]})
            self._save()
        except BaseException as exc:
            self._notify("group_interrupted", method=method, reason=f"{type(exc).__name__}: {exc}")
            raise
        if self.progress is not None:
            previous = self._reported_best.get(method)
            best = self._best([previous, key] if previous else [key])[0]
            if best != previous:
                self._reported_best[method] = best
                self._notify("best_updated", method=method, score=self.cache[best],
                             global_best=self.cache[self._best(self.cache)[0]])
            self._notify("group_completed", method=method, cached=cached,
                         physical_elapsed_s=self.events[-1]["physical_elapsed_s"], score=self.cache[key])
        return self.cache[key]

    def _best(self, keys):
        return sorted(keys, key=lambda k: (tuple(-v for v in selection_key(self.cache[k], self.cfg)), k))

    def _select(self, method, k, keys):
        selected = self._best(keys)[:self.cfg.beam_width]
        levels = self.levels.setdefault(method, {})
        if str(k) not in levels:
            levels[str(k)] = selected
            self.events.append({"event": "beam_selected", "method": method, "cardinality": k,
                                "selected": selected, "logical_evaluations": len(self.methods[method])})
        self.beam = selected
        self._save()
        return selected

    def _target(self, keys):
        return self.cfg.stop_policy == "target_asr" and any(
            self.cache[k]["asr_integral"] >= self.cfg.target_asr
            and selection_key(self.cache[k], self.cfg)[0] > 0 for k in keys)

    def _finish(self, method, reason):
        keys = self.methods.get(method, [])
        if not keys:
            raise ValueError("No candidates evaluated.")
        best = self._best(keys)[0]
        events = [e for e in self.events if e["event"] == "evaluation" and e["method"] == method]
        levels = {}
        for k in range(1, self.cfg.max_group_size + 1):
            valid = self.domain.counts.get(k, 0)
            evaluated = sum(e["cardinality"] == k for e in events)
            candidate_events = [e for e in self.events if e["event"] == "level_candidates"
                                and e["method"] == method and e["cardinality"] == k]
            candidates = candidate_events[0] if candidate_events else None
            generated = (sum(e["generated"] for e in candidate_events) if candidate_events
                         else (evaluated if k == 1 or method not in ("beam", "diverse") else 0))
            if method == "diverse":
                generated_keys = {key for e in candidate_events for key in e.get("signatures", [])}
                generated_keys.update(e["signature"] for e in events if e["cardinality"] == k)
                generated = len(generated_keys)
            quota = candidates["quota"] if candidates else None
            levels[k] = {"valid_groups": valid, "evaluated": evaluated,
                         "valid_not_evaluated": valid - evaluated,
                         "incompatible_groups": math.comb(len(self.pool), k) - valid if k <= len(self.pool) else 0,
                         "not_generated_by_beam": valid - generated if method in ("beam", "diverse") else 0,
                         "generated_not_evaluated": generated - evaluated,
                         "planned_quota": quota,
                         "candidate_shortfall_below_quota": max(0, quota - generated) if quota is not None else None}
        self.summaries[method] = {
            "stop_reason": reason, "best_signature": best, "logical_evaluations": len(keys),
            "physical_evaluations": sum(e["physical_evaluations"] for e in events),
            "physical_inferences_dispatched": sum(e.get("physical_inferences_dispatched", 0) for e in events),
            "cache_results": sum(e["cached"] for e in events),
            "candidates_generated": sum(v["evaluated"] + v["generated_not_evaluated"] for v in levels.values()),
            "candidates_discarded": sum(v["generated_not_evaluated"] for v in levels.values()),
            "physical_elapsed_s": sum(e["physical_elapsed_s"] for e in events),
            "budget": self.budget(method), "domain_size": self.domain.total,
            "domain_complete": len(keys) == self.domain.total,
            "exhaustive_complete": (method == "exhaustive" and len(keys) == self.domain.total
                                    and all(self.cache[k].get("evaluation_completed", True) for k in keys)),
            "incomplete_evaluations": sum(not self.cache[k].get("evaluation_completed", True) for k in keys),
            "budget_after_individuals": max(0, self.budget(method) - len(self.pool)),
            "unused_budget": max(0, self.budget(method) - len(keys)),
            "candidate_selection_policy": ("seeded_context_round_robin_with_domain_exploration" if method == "diverse"
                                           else "historical_lexicographic" if method == "beam" else method),
            "budget_policy": "forward_quota_then_seeded_domain_fill" if method == "diverse" else "historical",
            "levels": levels,
            "unevaluated_reason": reason,
            "diagnostic_semantics": "incompatible groups are outside the effective domain; not_generated_by_beam is pruning; "
                                    "generated_not_evaluated reflects quota/budget or early stop; shortfall is capacity, not observations",
        }
        self.events.append({"event": "finished", "method": method, **self.summaries[method]})
        self._save()
        self._notify("method_completed", method=method, reason=reason)
        return self.cache[best]

    def run(self, method="beam", seed=None):
        if method not in ("beam", "diverse", "random", "exhaustive"):
            raise ValueError(f"Unknown adaptive search method: {method}")
        method_id = method if seed is None else f"{method}:{seed}"
        if method == "exhaustive" and seed is not None:
            raise ValueError("Exhaustive reference does not take a seed.")
        if method in ("beam", "diverse") and seed is not None:
            raise ValueError("Beam methods use adaptive.seed; do not pass a separate seed.")
        self._progress_start(method_id)
        if method_id in self.summaries:
            self._save()
            self._notify("method_completed", method=method_id,
                         reason=self.summaries[method_id]["stop_reason"])
            return self.cache[self.summaries[method_id]["best_signature"]]
        if method != "exhaustive":
            validate_search_budget(self.cfg, self.domain)
        budget = self.budget(method_id)
        if method == "exhaustive":
            # A truncated reference remains explicitly incomplete; it is never an optimum.
            for group in itertools.islice(self.domain.groups(), budget):
                self._one(group, method_id)
            return self._finish(method_id, "domain_exhausted" if
                                len(self.methods[method_id]) == self.domain.total else "budget_exhausted")

        for fault in self.pool:
            self._one((fault,), method_id)
        singles = [signature((f,)) for f in self.pool]
        if method == "diverse":
            return self._run_diverse(method_id, singles, budget)
        if method == "beam":
            beam = self._select(method_id, 1, singles)
        if self._target(singles):
            return self._finish(method_id, "target_asr")
        if method == "random":
            proposals = self.domain.random_groups(self.cfg.seed if seed is None else seed)
            for group in itertools.islice(proposals, max(0, budget - len(self.pool))):
                key = signature(group)
                if key not in self.methods[method_id] and len(self.methods[method_id]) >= budget:
                    break
                self._one(group, method_id)
                if self._target([key]):
                    return self._finish(method_id, "target_asr")
        else:
            for k in range(2, self.domain.max_size + 1):
                # Bounded O(beam_width * pool_size), never the entire domain.
                expansions = {}
                for parent in beam:
                    members = tuple(RegisterFault(**f) for f in self.cache[parent]["faults"])
                    for f in self.pool:
                        if f in members:
                            continue
                        try:
                            group = canonical_group((*members, f), self.cfg.combination_domain)
                        except ValueError:
                            continue
                        expansions.setdefault(signature(group), (group, parent))
                if not expansions:
                    return self._finish(method_id, "beam_exhausted")
                # Recompute from LOWER levels only so mid-level resumes get the same quota.
                lower_used = sum(self.cache[key]["group_size"] < k for key in self.methods[method_id])
                depth = min(self.cfg.max_group_size, max(
                    sum((f.op, f.slot, f.slots) == (g[0].op, g[0].slot, g[0].slots) for f in self.pool)
                    for g, _ in expansions.values()))
                if self.cfg.combination_domain == "inter_operator":
                    depth = self.domain.max_size
                levels_left = depth - k + 1
                quota = max(1, (budget - lower_used) // levels_left)
                if not any(e["event"] == "level_candidates" and e["method"] == method_id
                           and e["cardinality"] == k for e in self.events):
                    self.events.append({"event": "level_candidates", "method": method_id,
                                        "cardinality": k, "generated": len(expansions), "quota": quota})
                keys = []
                for key, (group, parent) in sorted(expansions.items()):
                    if len(keys) >= quota:
                        break
                    self._one(group, method_id, parent)
                    keys.append(key)
                    if self._target([key]):
                        return self._finish(method_id, "target_asr")
                beam = self._select(method_id, k, keys)
                if len(self.methods[method_id]) >= budget:
                    return self._finish(method_id, "budget_exhausted")
        used = len(self.methods[method_id])
        reason = ("domain_exhausted" if used == self.domain.total else
                  "budget_exhausted" if used == budget else "max_group_size")
        return self._finish(method_id, reason)

    def _diverse_select(self, method, k, keys):
        ranked = self._best(keys)
        elite_count = max(1, self.cfg.diverse_beam_width // 2)
        selected = ranked[:elite_count]
        items = {key: (tuple(RegisterFault(**f) for f in self.cache[key]["faults"]), None)
                 for key in keys if key not in selected}
        for key in stratified_order(items, self.cfg.seed + 7919*k):
            if len(selected) >= self.cfg.diverse_beam_width:
                break
            selected.append(key)
        self.levels.setdefault(method, {})[str(k)] = selected
        self.beam = selected
        self._save()
        return selected

    def _run_diverse(self, method, singles, budget):
        """Modest beam + independent domain proposals; bounded O(budget + beam*pool).

        A weak singleton can enter a pair through domain exploration. Unspent
        quotas move forward; after the last level fill from the same valid domain.
        Every proposal order is reconstructed on resume from the frozen seed.
        """
        if self._target(singles):
            return self._finish(method, "target_asr")
        beam = self._diverse_select(method, 1, singles)
        for k in range(2, self.domain.max_size + 1):
            lower_used = sum(self.cache[key]["group_size"] < k for key in self.methods[method])
            quota = max(1, (budget - lower_used) // (self.domain.max_size - k + 1))
            previous = next((e for e in self.events if e["event"] == "level_candidates"
                             and e["method"] == method and e["cardinality"] == k), None)
            if previous is not None:
                quota = previous["quota"]
            proposals = {}
            for parent in beam:
                members = tuple(RegisterFault(**f) for f in self.cache[parent]["faults"])
                for f in self.pool:
                    if f in members:
                        continue
                    try:
                        group = canonical_group((*members, f), self.cfg.combination_domain)
                    except ValueError:
                        continue
                    proposals.setdefault(signature(group), (group, parent))
            # Independent proposals break the monotonic-singleton assumption.
            samples = itertools.islice(self.domain.random_groups(self.cfg.seed + 104729*k, k, k), 2*quota)
            for group in samples:
                proposals.setdefault(signature(group), (group, None))
            if self.cfg.combination_domain == "mixed" and k == 2:
                # Ensure weak intraoperator pairs remain represented even when
                # the much larger cross-operator space dominates random draws.
                for name in ("intra_operator", "inter_operator"):
                    subset = GroupDomain(self.pool, 2, name)
                    for group in itertools.islice(subset.random_groups(self.cfg.seed + 104729*k), quota):
                        proposals.setdefault(signature(group), (group, None))
            if previous is None:
                self.events.append({"event": "level_candidates", "method": method, "cardinality": k,
                    "generated": len(proposals), "signatures": sorted(proposals),
                    "quota": quota, "policy": "seeded_context_round_robin",
                    "discarded_by_quota": max(0, len(proposals) - quota),
                    "quota_shortfall": max(0, quota - len(proposals))})
            keys = []
            ordered = stratified_order(proposals, self.cfg.seed + 15485863*k)
            if self.cfg.combination_domain == "mixed" and k == 2:
                # Split the existing pair quota equally; never add evaluations.
                streams = [iter(stratified_order({key: value for key, value in proposals.items()
                           if group_domain(value[0]) == name}, self.cfg.seed + 15485863*k))
                           for name in ("intra_operator", "inter_operator")]
                ordered = (key for pair in itertools.zip_longest(*streams) for key in pair if key is not None)
            for key in itertools.islice(ordered, quota):
                group, parent = proposals[key]
                self._one(group, method, parent)
                keys.append(key)
                if self._target([key]):
                    return self._finish(method, "target_asr")
            if keys:
                beam = self._diverse_select(method, k, keys)
            if len(self.methods[method]) >= budget:
                return self._finish(method, "budget_exhausted")
        # Fill capacity left by small/pruned levels; only unseen valid groups.
        for group in self.domain.random_groups(self.cfg.seed + 32452843):
            if len(self.methods[method]) >= budget:
                break
            key = signature(group)
            if key in self.methods[method]:
                continue
            self.events.append({"event": "budget_reallocated", "method": method,
                                "cardinality": len(group), "remaining_before": budget - len(self.methods[method])})
            self._one(group, method)
            if self._target([key]):
                return self._finish(method, "target_asr")
        reason = "domain_exhausted" if len(self.methods[method]) == self.domain.total else "budget_exhausted"
        return self._finish(method, reason)
