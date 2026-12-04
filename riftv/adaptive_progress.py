"""Terminal-only adaptive telemetry. No experimental files or search decisions.

ETA uses the last 20 committed physical group durations (at least two samples).
It estimates work to the effective domain/budget limit, excluding known cache
capacity; pruning, early stopping and future cache hits may shorten it. On resume,
elapsed includes persisted physical time plus time in the current session.
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from collections import deque
from dataclasses import dataclass, field


def duration(seconds):
    if seconds is None:
        return "unavailable"
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}" if hours else f"{minutes:02}:{seconds:02}"


@dataclass
class MethodProgress:
    budget: int
    limit: int
    completed: int = 0
    physical: int = 0
    reused: int = 0
    attempts: int = 0
    physical_attempts: int = 0
    interrupted: int = 0
    finished: bool = False
    historical_s: float = 0.
    started: float | None = None
    best: dict | None = None
    samples: deque = field(default_factory=lambda: deque(maxlen=20))


class AdaptiveProgress:
    """Dependency-free, throttled event consumer; ASCII/CR works in PowerShell.

    Plain mode never emits control characters. Off mode never writes. Output
    errors disable presentation so a closed log pipe cannot abort an experiment.
    The injected stream and monotonic clock also support hardware-free tests.
    """

    def __init__(self, mode="auto", interval_s=2., *, stream=None, clock=None):
        if mode not in ("auto", "plain", "off"):
            raise ValueError("adaptive progress mode must be auto, plain or off")
        self.stream = sys.stderr if stream is None else stream
        self.clock = clock or time.monotonic
        self.enabled = mode != "off"
        self.interactive = (mode == "auto" and bool(getattr(self.stream, "isatty", lambda: False)())
                            and os.environ.get("TERM") != "dumb")
        self.interval = interval_s
        self.last_update = float("-inf")
        self.line_width = 0
        self.last_best = None
        self.started = self.clock()
        self.methods: dict[str, MethodProgress] = {}
        self.current = None
        self.group = None
        self.golden = None
        self.recovering = False
        self.phase = "initializing"
        self.campaign_phase = None
        self.domain = 0
        self.cache_size = 0
        self.samples = deque(maxlen=20)
        self.historical_s = 0.

    @property
    def callback(self):
        return self if self.enabled else None

    def _write(self, line, *, live=False):
        try:
            if self.interactive and live:
                width = max(20, shutil.get_terminal_size((120, 20)).columns - 1)
                line = line[:width]
                self.stream.write("\r" + line + " " * max(0, self.line_width - len(line)))
                self.line_width = len(line)
            else:
                if self.line_width:
                    self.stream.write("\n")
                    self.line_width = 0
                self.stream.write(line + "\n")
            self.stream.flush()
        except (OSError, ValueError, UnicodeError):
            self.enabled = False

    def _method(self, name, budget=0, limit=None):
        if name not in self.methods:
            self.methods[name] = MethodProgress(budget, budget if limit is None else limit)
        elif budget:
            self.methods[name].budget = budget
            self.methods[name].limit = budget if limit is None else limit
        return self.methods[name]

    def _restore(self, event):
        self.domain = event["domain_size"]
        self.cache_size = event["cache_size"]
        plan = {"pilot": 2} if self.campaign_phase == "pilot" else event["plan"]
        self.methods = {name: MethodProgress(budget, min(budget, self.domain))
                        for name, budget in plan.items()}
        for row in event["evaluations"]:
            method = self._method(row["method"])
            method.completed += 1
            method.physical += row["physical_evaluations"]
            method.reused += int(row["cached"])
            if not row["cached"]:
                elapsed = row["physical_elapsed_s"]
                method.historical_s += elapsed
                self.historical_s += elapsed
                method.samples.append(elapsed)
                self.samples.append(elapsed)
        for name, counts in event["attempts"].items():
            method = self._method(name)
            method.attempts, method.physical_attempts = counts
            method.interrupted = max(0, method.attempts - method.completed)
        for name in event["summaries"]:
            self._method(name).finished = True
        if event["resumed"]:
            self._write("[RESUME] Validated checkpoint detected; committed groups restored")
            for name, method in self.methods.items():
                self._write(f"[{name.upper()}] {method.completed}/{method.limit} "
                            f"{'completed' if method.finished else 'committed'} | Physical={method.physical} "
                            f"Reused={method.reused} Interrupted={method.interrupted}")

    def _eta(self, method):
        remaining = 0 if method.finished else max(0, method.limit - method.completed)
        physical_left = min(remaining, max(0, self.domain - self.cache_size)) if self.domain else remaining
        if not physical_left:
            return 0.
        samples = method.samples if len(method.samples) >= 2 else self.samples
        if len(samples) < 2:
            return None
        fraction = 0.
        if self.group and not self.group["cached"] and self.group["total"]:
            fraction = self.group["images"] / self.group["total"]
        return sum(samples) / len(samples) * max(0, physical_left - fraction)

    def _best_text(self, method):
        best = method.best
        if not best:
            return "Best=unavailable"
        return (f"Best ASR={best['asr_integral']:.1%} Preserve={best['preservation_integral']:.1%} "
                f"faults={best['group_size']} feasible={best.get('constraints_satisfied', False)}")

    def _render(self, *, force=False):
        now = self.clock()
        if not force and now - self.last_update < self.interval:
            return
        self.last_update = now
        if self.golden is not None:
            done, total = self.golden
            prefix = "RECOVERY/GOLDEN" if self.recovering else "GOLDEN"
            self._write(f"[{prefix}] images={done}/{total} | elapsed={duration(now - self.started)}",
                        live=True)
            return
        if self.current is None:
            self._write(f"[PHASE] {self.phase} | elapsed={duration(now - self.started)}", live=True)
            return
        method = self.methods[self.current]
        done, limit = method.completed, method.limit
        remaining = 0 if method.finished else max(0, limit - done)
        elapsed = method.historical_s + (now - method.started if method.started is not None else 0.)
        group = self.group
        image = ""
        if group:
            count, total = group["images"], group["total"]
            pct = 100 * count / total if total else 0.
            image = (f" | Group {done + 1}/{limit} k={group['size']} images={count}/{total} ({pct:.1f}%)"
                     if not group["cached"] else " | cache hit")
        pct = 100 * done / limit if limit else 0.
        bar = (" [" + "=" * int(pct / 10) + "." * (10 - int(pct / 10)) + "]"
               if self.interactive else "")
        text = (f"[{self.current.upper()}]{bar} {done}/{limit} ({pct:.1f}%) limit; remaining<={remaining}"
                f"{image} | elapsed={duration(elapsed)} ETA~{duration(self._eta(method))}"
                f" | Physical={method.physical} Reused={method.reused}"
                f" Requests={method.attempts} Attempts={method.physical_attempts}"
                f" Interrupted={method.interrupted} | {self._best_text(method)}")
        if self.interactive:
            # Keep the live line short enough for common PowerShell windows;
            # best-score changes get a separate durable line at the same throttle.
            best_text = self._best_text(method)
            if method.best and best_text != self.last_best:
                self._write(f"[BEST][{self.current.upper()}] {best_text}")
                self.last_best = best_text
            image = (f" k={group['size']} img={group['images']}/{group['total']}" if group else "")
            text = (f"[{self.current.upper()}]{bar} {done}/{limit}<= {image}"
                    f" | t={duration(elapsed)} ETA~{duration(self._eta(method))}"
                    f" P={method.physical} C={method.reused} I={method.interrupted}")
        self._write(text, live=True)

    def _campaign(self, completed=False):
        methods = list(self.methods.values())
        done = sum(m.completed for m in methods)
        limit = sum(m.completed if m.finished else m.limit for m in methods)
        remaining = max(0, limit - done)
        physical_left = min(remaining, max(0, self.domain - self.cache_size)) if self.domain else remaining
        eta = (sum(self.samples) / len(self.samples) * physical_left if len(self.samples) >= 2
               else None) if physical_left else 0.
        self._write(f"[CAMPAIGN] Methods completed: {sum(m.finished for m in methods)}/{len(methods)}"
                    f" | Logical evaluations: {done}/{limit}{'' if completed else ' (limit)'}"
                    f" remaining<={remaining} ETA~{duration(eta)}"
                    f" | Physical={sum(m.physical for m in methods)} Reused={sum(m.reused for m in methods)}"
                    f" | elapsed={duration(self.historical_s + self.clock() - self.started)}")

    def __call__(self, event):
        if not self.enabled:
            return
        kind = event["event"]
        if kind == "campaign_started":
            self.started = self.clock()
            self.methods.clear()
            self.samples.clear()
            self.historical_s = 0.
            self.current = self.group = self.golden = None
            self.domain = self.cache_size = 0
            self.last_best = None
            self.phase = event["phase"]
            self.campaign_phase = self.phase
            self._write("=" * 56 + "\nRIFT-V | ADAPTIVE REGISTERFI " + self.phase.upper())
            self._write(f"Target: {event['target']} | {event['port']} | {event['transport']}\n"
                        f"Transition: {event['source']} -> {event['target_class']} | "
                        f"Candidate pool: {event.get('pool_size', 'frozen')} | "
                        f"Max group size: {event['max_size']} | Search images: {event['images']}")
            if "plan" in event:
                self._write(f"Valid domain: {event['domain_size']} groups; budgets are upper limits")
                for name, budget in event["plan"].items():
                    self._write(f"  {name.upper()}: up to {min(budget, event['domain_size'])} groups "
                                f"(configured budget={budget})")
            self._write("=" * 56)
        elif kind == "search_ready":
            self._restore(event)
        elif kind == "evaluation_phase_ready":
            # The durable phase cache confirms a prefix of frozen winners. Restore
            # that prefix before displaying the method; partial groups are replayed.
            method = self._method(event["method"], event["budget"])
            method.completed = method.attempts = event["completed"]
            method.physical = method.physical_attempts = len(event["measured"])
            method.reused = method.completed - method.physical
            method.historical_s = sum(s.get("elapsed_s", 0.) for s in event["measured"].values())
            self.historical_s += method.historical_s
            method.samples.extend(s.get("elapsed_s", 0.) for s in event["measured"].values())
            self.domain = self.cache_size = 0
            if method.completed:
                self._write(f"[RESUME] {event['method'].upper()} {method.completed}/{method.limit} "
                            "frozen winners restored from validated evaluation cache/report")
        elif kind == "phase_started":
            self.phase = event["phase"]
            self._write(f"[PHASE] {self.phase}")
        elif kind == "method_started":
            self.current = event["method"]
            method = self._method(self.current, event["budget"], event["limit"])
            method.started = self.clock()
            method.best = event.get("best")
            self.group = None
            action = ("Already completed" if method.finished else
                      f"Resuming from evaluation {method.completed + 1}" if method.completed else "Starting")
            self._write(f"[{self.current.upper()}] {action}")
            self._render(force=True)
        elif kind == "group_started":
            self.current = event["method"]
            method = self._method(self.current)
            method.attempts += 1
            method.physical_attempts += int(not event["cached"])
            self.group = {"size": event["cardinality"], "images": 0, "total": 0,
                          "cached": event["cached"]}
            self._render()
        elif kind == "evaluation_started":
            if self.group is not None:
                self.group["total"] = event["total"]
            self._render()
        elif kind == "image_completed":
            if self.group is not None:
                self.group["images"] = event["completed"]
                self.group["total"] = event["total"]
            if event["status"] != "ok" or event["partial"]:
                self._write(f"[WARNING] {self.current or self.phase} image={event['image']} "
                            f"status={event['status']} applied_mask={event['applied_mask']} "
                            f"partial_or_unapplied={event['partial']}")
            self._render()
        elif kind == "group_completed":
            method = self._method(event["method"])
            method.completed += 1
            method.physical += int(not event["cached"])
            method.reused += int(event["cached"])
            if not event["cached"]:
                self.cache_size += 1
                method.samples.append(event["physical_elapsed_s"])
                self.samples.append(event["physical_elapsed_s"])
            self.group = None
            self._render()
        elif kind == "best_updated":
            self._method(event["method"]).best = event["score"]
        elif kind == "group_interrupted":
            method = self._method(event["method"])
            method.interrupted += 1
            self.group = None
            self._write(f"[INTERRUPTED] {event['method'].upper()} | "
                        f"{method.completed} groups committed | {event['reason']}")
        elif kind == "method_completed":
            method = self._method(event["method"])
            method.finished = True
            self.group = None
            self._render(force=True)
            self._write(f"[{event['method'].upper()}] Completed | {method.completed}/{method.limit} "
                        f"| reason={event['reason']} | {self._best_text(method)}")
            self._campaign()
        elif kind == "golden_started":
            self.golden = (0, event["total"])
            self._render(force=True)
        elif kind == "golden_image_completed":
            self.golden = (event["completed"], event["total"])
            self._render()
        elif kind == "golden_completed":
            self._write(f"[GOLDEN] Verified {event['total']} images")
            self.golden = None
        elif kind == "recovery_started":
            self.recovering = True
            self._write(f"[RECOVERY] Starting | image={event['image']} | {event['reason']}")
        elif kind in ("recovery_completed", "recovery_failed"):
            self.recovering = False
            self.golden = None
            self._write(f"[RECOVERY] {'Completed' if kind == 'recovery_completed' else 'FAILED'} "
                        f"| {event.get('method', event.get('reason', ''))}")
        elif kind == "campaign_completed":
            self._campaign(completed=True)
        elif kind == "campaign_interrupted":
            self._write(f"[CAMPAIGN] Interrupted | {event['reason']} | committed checkpoints retained")
        elif kind == "heartbeat":
            self._render()

    def close(self):
        if self.enabled and self.line_width:
            self._write("")
