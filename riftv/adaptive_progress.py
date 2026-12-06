"""Adaptive terminal/file telemetry. No experimental writes or search decisions.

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
import statistics
import math
import threading
from datetime import datetime
from pathlib import Path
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
    early_stopped: int = 0
    fully_evaluated: int = 0
    finished_s: float | None = None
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
        if isinstance(interval_s, bool) or not isinstance(interval_s, (int, float)) or not math.isfinite(interval_s) or interval_s <= 0:
            raise ValueError("adaptive progress interval must be finite and positive")
        self.stream = sys.stderr if stream is None else stream
        self.clock = clock or time.monotonic
        self.enabled = mode != "off"
        self.terminal_enabled = self.enabled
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
        self.crashes = self.recoveries = self.golden_rechecks = self.timeouts = 0
        self.recovery_s = 0.
        self.unstable = False
        self.clean_groups = 0
        self.physical_signatures = set()
        self.global_best = None
        self.session_started = self.started
        self.phase_started = self.started
        self.last_progress = self.started
        self.last_event = self.started
        self.activity = None
        self.validated_checkpoint = False
        self.resume_command = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None
        self._log = None
        self._log_path = None
        self._pending = []

    def start(self, run_dir=None):
        """Explicit lifecycle: one read-only monitor, also covering initialization."""
        if not self.enabled:
            return self
        with self._lock:
            if run_dir is not None and self._log is None:
                self.attach_log(run_dir)
            if self._thread is None or not self._thread.is_alive():
                self._stop.clear()
                self._thread = threading.Thread(target=self._monitor, name="riftv-progress", daemon=True)
                self._thread.start()
        return self

    def attach_log(self, run_dir):
        with self._lock:
            if not self.enabled or self._log is not None:
                return
            path = Path(run_dir) / "adaptive_progress.log"
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                self._log = path.open("a", encoding="utf-8", newline="\n", buffering=1)
                self._log_path = path
                for line in self._pending:
                    self._log.write(line)
                self._log.flush()
                self._pending.clear()
            except OSError as exc:
                self._write(f"[WARNING] Cannot open progress log {path}: {exc}")

    def _monitor(self):
        while not self._stop.wait(self.interval):
            # This thread only reads presentation state under the consumer lock.
            with self._lock:
                if self.enabled and not self._stop.is_set():
                    self._heartbeat()

    def _heartbeat(self):
        now = self.clock()
        age = now - self.last_progress
        status = "prolonged wait" if age >= max(10., 3 * self.interval) else "waiting"
        self._write(f"[WAITING] Phase: {self.phase} | elapsed={duration(now - self.session_started)} "
                    f"| last observed progress={duration(age)} ago | process active; {status}; advancement unconfirmed")
        self._render(force=True)

    @staticmethod
    def _bar(done, total):
        if not total:
            return "[working; total unknown]"
        filled = min(20, max(0, int(20 * done / total)))
        return "[" + "#" * filled + "-" * (20 - filled) + "]"

    def interrupted(self, reason, run_dir=None):
        """Report only observed/validated persistence, never infer it from a file."""
        with self._lock:
            checkpoint = "validated committed checkpoint" if self.validated_checkpoint else "no checkpoint validated in this session"
            self._write(f"[INTERRUPTED] Phase: {self.phase} | elapsed={duration(self.clock() - self.session_started)} "
                        f"| {reason} | {checkpoint}")
            self._write(f"[STATE] committed={sum(m.completed for m in self.methods.values())} "
                        f"physical={sum(m.physical for m in self.methods.values())} "
                        f"cached={sum(m.reused for m in self.methods.values())} | results={run_dir or 'not resolved'}")
            self._write("[RESUME] Existing files alone do not prove checkpoint validity; identity checks run on resume. "
                        "Incomplete work may be repeated.")
            if self.resume_command:
                self._write("[RESUME] " + self.resume_command)

    @property
    def callback(self):
        return self if self.enabled else None

    def _write(self, line, *, live=False):
        if not self.enabled:
            return
        stamped = "".join(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {part}\n"
                          for part in line.splitlines())
        if self._log is not None:
            try:
                self._log.write(stamped)
                self._log.flush()
            except (OSError, ValueError) as exc:
                failed_log = self._log
                self._log = None
                try:
                    failed_log.close()
                except OSError:
                    pass
                line += f"\n[WARNING] Progress log unavailable: {exc}"
        elif self._log_path is None:
            self._pending.append(stamped)
        if not self.terminal_enabled:
            return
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
            self.terminal_enabled = False
            self.enabled = self._log is not None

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
        self.historical_s = 0.
        self.samples.clear()
        self.physical_signatures.update(row["score"]["group_id"] for row in event["evaluations"]
                                        if not row["cached"] and row["score"].get("dispatched", 1))
        for row in event["evaluations"]:
            method = self._method(row["method"])
            method.completed += 1
            method.physical += row["physical_evaluations"]
            method.reused += int(row["cached"])
            method.early_stopped += bool(row.get("score", {}).get("early_stopped"))
            method.fully_evaluated += row.get("score", {}).get("evaluation_completed", True)
            if not row["cached"]:
                elapsed = row["physical_elapsed_s"]
                method.historical_s += elapsed
                self.historical_s += elapsed
                if row.get("score", {}).get("evaluation_completed", True):
                    method.samples.append(elapsed)
                    self.samples.append(elapsed)
                self.unstable = row.get("score", {}).get("recoveries", 0) >= 2
        for name, counts in event["attempts"].items():
            method = self._method(name)
            method.attempts, method.physical_attempts = counts
            method.interrupted = max(0, method.attempts - method.completed)
        for name in event["summaries"]:
            self._method(name).finished = True
        self.global_best = event.get("best")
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
        if self._unstable():
            return None
        samples = method.samples if len(method.samples) >= 2 else self.samples
        if len(samples) < 2:
            return None
        fraction = 0.
        if self.group and not self.group["cached"] and self.group["total"]:
            fraction = self.group["images"] / self.group["total"]
        return sum(samples) / len(samples) * max(0, physical_left - fraction)

    def _unstable(self):
        if self.recovering or self.unstable:
            return True
        if len(self.samples) >= 2:
            mean = statistics.mean(self.samples)
            if mean and statistics.pstdev(self.samples) / mean > .75:
                return True
            if self.group and not self.group["cached"] and self.clock() - self.group["started"] > 2 * mean:
                return True
        return False

    def _eta_text(self, value):
        if value is None:
            return "unavailable - unstable execution" if self._unstable() else "unavailable - insufficient samples"
        # Approximate display, with coarser precision for longer estimates.
        return duration(round(value / 10) * 10 if value >= 60 else value)

    def _best_text(self, method):
        best = method.best
        if not best:
            return "Best=unavailable"
        asr = self._metric_text(best, "target_successes", "source_attempts", "asr_integral")
        preservation = self._metric_text(best, "preserved", "control_attempts", "preservation_integral")
        state = " [INCOMPLETE; bounds only]" if not best.get("evaluation_completed", True) else ""
        phase = "Search" if self.campaign_phase is None or self.campaign_phase.startswith(("search", "pilot")) else self.current
        return (f"Best {phase} ASR={asr} Preservation={preservation}{state} "
                f"faults={best['group_size']} feasible={best.get('constraints_satisfied', False)}")

    @staticmethod
    def _metric_text(score, numerator, denominator, metric):
        if numerator in score and denominator in score:
            n, d = score[numerator], score[denominator]
            return f"{n}/{d} ({n/d:.1%})" if d else f"{n}/0 (unavailable)"
        return f"{score[metric]:.1%}"

    def _render(self, *, force=False):
        now = self.clock()
        if not force and now - self.last_update < self.interval:
            return
        self.last_update = now
        if self.methods or self.campaign_phase:
            self._campaign()
        if self.activity is not None:
            event = self.activity
            done, total = event.get("completed", 0), event.get("total")
            elapsed = now - self.phase_started
            count = f" {done}/{total} ({done/total:.1%})" if total else ""
            eta = elapsed / done * (total - done) if done and total else None
            self._write(f"[{event.get('category', 'INIT')}] {self._bar(done, total)}{count} "
                        f"| {self.phase} | {event.get('detail', '')} | elapsed={duration(elapsed)} "
                        f"ETA~{duration(eta)}", live=True)
            return
        if self.golden is not None:
            done, total = self.golden
            prefix = "RECOVERY/GOLDEN" if self.recovering else "GOLDEN"
            elapsed = now - self.golden_started_at
            eta = elapsed / done * (total - done) if done and total else None
            percent = f" ({done/total:.1%})" if total else ""
            self._write(f"[{prefix}] {self._bar(done, total)} images={done}/{total}{percent} "
                        f"| elapsed={duration(elapsed)} ETA~{duration(eta)}",
                        live=True)
            return
        if self.current is None:
            self._write(f"[PHASE] [working; total unknown] {self.phase} | elapsed={duration(now - self.started)}", live=True)
            return
        method = self.methods[self.current]
        done, limit = method.completed, method.limit
        remaining = 0 if method.finished else max(0, limit - done)
        elapsed = method.historical_s + ((method.finished_s or now) - method.started if method.started is not None else 0.)
        group = self.group
        image = ""
        if group:
            count, total = group["images"], group["total"]
            pct = 100 * count / total if total else 0.
            image = (f" | Group {done + 1}/{limit} k={group['size']} {self._bar(count, total)} images={count}/{total} ({pct:.1f}%)"
                     if not group["cached"] else " | cache hit")
        pct = 100 * done / method.budget if method.budget else 0.
        bar = " " + self._bar(done, method.budget)
        text = (f"[{self.current.upper()}]{bar} {done}/{limit} ({pct:.1f}% of budget cap={method.budget}); remaining<={remaining}"
                f"{image} | elapsed={duration(elapsed)} ETA~{self._eta_text(self._eta(method))}"
                f" | Physical={method.physical} Reused={method.reused}"
                f" Requests={method.attempts} Attempts={method.physical_attempts}"
                f" Interrupted={method.interrupted} Complete={method.fully_evaluated} Incomplete={method.early_stopped} | {self._best_text(method)}")
        if self.interactive:
            # Keep the live line short enough for common PowerShell windows;
            # best-score changes get a separate durable line at the same throttle.
            best_text = self._best_text(method)
            if method.best and best_text != self.last_best:
                self._write(f"[BEST][{self.current.upper()}] {best_text}")
                self.last_best = best_text
            image = (f" k={group['size']} img={group['images']}/{group['total']}" if group else "")
            text = (f"[{self.current.upper()}]{bar} {done}/{limit}<= {image}"
                    f" | t={duration(elapsed)} ETA~{self._eta_text(self._eta(method))}"
                    f" P={method.physical} C={method.reused} I={method.interrupted}")
        self._write(text, live=True)

    def _campaign(self, completed=False):
        methods = list(self.methods.values())
        done = sum(m.completed for m in methods)
        limit = sum(m.completed if m.finished else m.limit for m in methods)
        remaining = max(0, limit - done)
        budget = sum(m.budget for m in methods)
        physical_left = min(remaining, max(0, self.domain - self.cache_size)) if self.domain else remaining
        eta = (sum(self.samples) / len(self.samples) * physical_left if len(self.samples) >= 2 and not self._unstable()
               else None) if physical_left else 0.
        index = list(self.methods).index(self.current) + 1 if self.current in self.methods else 0
        finished = ",".join(name for name, m in self.methods.items() if m.finished) or "none"
        text = (f"[CAMPAIGN] Methods completed: {sum(m.finished for m in methods)}/{len(methods)}"
                f" current={index}/{len(methods)} ({self.current or self.phase}) | finished={finished}"
                f" | elapsed={duration(self.historical_s + self.clock() - self.started)}")
        text += (f"\n  Logical evaluations: {done}/{limit} (remaining limit) | {done}/{budget} of budget cap"
                 f" ({done/budget:.1%}) remaining<={remaining} Global ETA~{self._eta_text(eta)}" if budget
                 else "\n  Awaiting method plan")
        text += (f"\n  Physical={sum(m.physical for m in methods)} Reused={sum(m.reused for m in methods)}"
                 f" | Distinct hardware groups={len(self.physical_signatures) or self.cache_size}"
                 f"\n  Crashes={self.crashes} Recoveries={self.recoveries} Golden rechecks={self.golden_rechecks}"
                 f" | Group recoveries={self.group['recoveries'] if self.group else 0} Timeouts={self.timeouts}"
                 f" Recovery time={duration(self.recovery_s)}")
        if self.global_best:
            text += "\n  Global " + self._best_text(MethodProgress(0, 0, best=self.global_best))
        # A durable global line accompanies each throttled update, including
        # golden/recovery phases; the compact method line remains interactive.
        self._write(text)

    def __call__(self, event):
        with self._lock:
            self._consume(event)

    def _consume(self, event):
        if not self.enabled:
            return
        kind = event["event"]
        self.last_event = self.clock()
        if kind in ("image_completed", "golden_image_completed", "group_completed", "transition_completed",
                    "recovery_completed", "search_ready", "work_progress", "work_completed"):
            self.last_progress = self.last_event
        if kind in ("work_started", "work_progress", "work_completed"):
            self.phase = event.get("phase", self.phase)
            if kind == "work_started":
                self.phase = event["phase"]
                self.phase_started = event.get("started_at", self.clock())
            self.activity = dict(event) if kind == "work_started" else {**(self.activity or {}), **event}
            self._render(force=kind != "work_progress")
            if kind == "work_completed":
                self.activity = None
            return
        if kind == "hardware_status":
            self._write(f"[HARDWARE] {event['detail']}")
            self.phase = event['detail']
            return
        if kind == "serial_wait":
            self.phase = event['detail']
            self.activity = None
            return
        if kind == "serial_timeout":
            self._write(f"[TIMEOUT] {event['detail']}")
            return
        if kind == "transition_completed":
            self._render(force=True)
            return
        if kind == "campaign_started":
            self.started = self.clock()
            self.methods.clear()
            self.samples.clear()
            self.historical_s = 0.
            self.crashes = self.recoveries = self.golden_rechecks = self.timeouts = 0
            self.recovery_s = 0.
            self.unstable = self.recovering = False
            self.clean_groups = 0
            self.physical_signatures.clear()
            self.current = self.group = self.golden = None
            self.domain = self.cache_size = 0
            self.last_best = None
            self.global_best = None
            self.phase = event["phase"]
            self.campaign_phase = self.phase
            self._write("=" * 56 + "\nRIFT-V | ADAPTIVE REGISTERFI " + self.phase.upper())
            self._write(f"Target: {event['target']} | {event['port']} | {event['transport']}\n"
                        f"Transition: {event['source']} -> {event['target_class']} | "
                        f"Candidate pool: {event.get('pool_size', 'frozen')} | "
                        f"Max group size: {event['max_size']} | Search images: {event['images']}")
            if "crash_policy" in event:
                policy = event["crash_policy"]
                if policy["enabled"]:
                    self._write(f"[CRASH POLICY] ENABLED | consecutive confirmed crashes="
                                f"{policy['max_consecutive_confirmed_crashes']} | "
                                f"recoveries/group={policy['max_recoveries_per_group']}")
                else:
                    self._write("[WARNING] CRASH POLICY DISABLED: repeated crashes will NOT stop a group. "
                                "Enable adaptive.crash_policy.enabled in a NEW run to use the cutoff.")
                self._write(f"[GOLDEN POLICY] up to {event['golden_max_attempts']} complete passes; "
                            "partial references are never accepted")
            if "plan" in event:
                self.domain = event["domain_size"]
                self.methods = {name: MethodProgress(budget, min(budget, self.domain))
                                for name, budget in event["plan"].items()}
                self._write(f"Valid domain: {event['domain_size']} groups; budgets are upper limits")
                for name, budget in event["plan"].items():
                    self._write(f"  {name.upper()}: up to {min(budget, event['domain_size'])} groups "
                                f"(configured budget={budget})")
            self._write("=" * 56)
        elif kind == "search_ready":
            self._restore(event)
            self.validated_checkpoint = event["resumed"]
        elif kind == "telemetry_restored":
            events = event["events"]
            self.physical_signatures.update(event.get("physical_group_ids", []))
            starts = [e for e in events if e["event"] == "recovery_started"]
            self.crashes = sum(e.get("confirmed_crash", False) for e in starts)
            self.timeouts = sum(e.get("status") == "timeout" for e in starts)
            self.recoveries = len(starts)
            recovering = False
            self.golden_rechecks = 0
            for e in events:
                if e["event"] == "recovery_started":
                    recovering = True
                elif e["event"] in ("recovery_completed", "recovery_failed"):
                    recovering = False
                elif e["event"] == "golden_started" and recovering:
                    self.golden_rechecks += 1
            self.recovery_s = sum(e.get("elapsed_s", 0.) for e in events
                                  if e["event"] in ("recovery_completed", "recovery_failed"))
        elif kind == "evaluation_phase_ready":
            self.validated_checkpoint |= event["completed"] > 0
            # The durable phase cache confirms a prefix of frozen winners. Restore
            # that prefix before displaying the method; partial groups are replayed.
            method = self._method(event["method"], event["budget"])
            method.completed = method.attempts = event["completed"]
            method.physical = method.physical_attempts = len(event["measured"])
            method.reused = method.completed - method.physical
            method.early_stopped = sum(s.get("early_stopped", False) for s in event["measured"].values())
            method.fully_evaluated = method.completed - method.early_stopped
            method.historical_s = sum(s.get("elapsed_s", 0.) for s in event["measured"].values())
            self.historical_s += method.historical_s
            method.samples.extend(s.get("elapsed_s", 0.) for s in event["measured"].values())
            self.domain = self.cache_size = 0
            if method.completed:
                self._write(f"[RESUME] {event['method'].upper()} {method.completed}/{method.limit} "
                            "frozen winners restored from validated evaluation cache/report")
        elif kind == "phase_started":
            self.phase = event["phase"]
            self.phase_started = self.clock()
            self.activity = None
            self._write(f"[PHASE] {self.phase}")
        elif kind == "method_started":
            self.phase = event["method"]
            self.activity = None
            self.current = event["method"]
            method = self._method(self.current, event["budget"], event["limit"])
            if method.started is not None and method.finished_s is not None:
                method.historical_s += method.finished_s - method.started
            method.started = self.clock()
            method.finished_s = None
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
                          "cached": event["cached"], "recoveries": 0, "started": self.clock(),
                          "group_id": event.get("group_id")}
            self._render()
        elif kind == "evaluation_started":
            if self.group is not None:
                self.group["total"] = event["total"]
            self._render()
        elif kind == "image_completed":
            if event.get("dispatched") and event.get("group_id") is not None:
                self.physical_signatures.add(event["group_id"])
            if self.group is not None:
                self.group["images"] = event["completed"]
                self.group["total"] = event["total"]
            if event["status"] != "ok" or event["partial"]:
                self._write(f"[WARNING] {self.current or self.phase} image={event['image']} "
                            f"status={event['status']} applied_mask={event['applied_mask']} "
                            f"partial_or_unapplied={event['partial']}")
            self._render()
        elif kind == "group_completed":
            self.validated_checkpoint = True
            method = self._method(event["method"])
            method.completed += 1
            method.physical += int(not event["cached"])
            method.reused += int(event["cached"])
            method.early_stopped += bool(event.get("score", {}).get("early_stopped"))
            method.fully_evaluated += event.get("score", {}).get("evaluation_completed", True)
            if not event["cached"]:
                self.cache_size += 1
                if event.get("score", {}).get("evaluation_completed", True):
                    method.samples.append(event["physical_elapsed_s"])
                    self.samples.append(event["physical_elapsed_s"])
                if self.group and not self.group["recoveries"]:
                    self.clean_groups += 1
                    if self.clean_groups >= 2:
                        self.unstable = False
            self.group = None
            self._render()
        elif kind == "best_updated":
            self._method(event["method"]).best = event["score"]
            self.global_best = event.get("global_best", self.global_best)
        elif kind == "group_interrupted":
            method = self._method(event["method"])
            method.interrupted += 1
            self.group = None
            self._write(f"[INTERRUPTED] {event['method'].upper()} | "
                        f"{method.completed} groups committed | {event['reason']}")
        elif kind == "method_completed":
            method = self._method(event["method"])
            method.finished = True
            method.finished_s = self.clock()
            self.group = None
            self._render(force=True)
            self._write(f"[{event['method'].upper()}] Completed | {method.completed}/{method.limit} "
                        f"| reason={event['reason']} | {self._best_text(method)}")
            self._campaign()
        elif kind == "golden_started":
            self.phase = "Recovery: verifying golden reference" if self.recovering else "Golden inference"
            self.activity = None
            if self.recovering:
                self.golden_rechecks += 1
            self.golden = (0, event["total"])
            self.golden_started_at = self.clock()
            self._render(force=True)
        elif kind == "golden_image_completed":
            self.golden = (event["completed"], event["total"])
            self._render()
        elif kind == "golden_completed":
            self._write(f"[GOLDEN] Verified {event['total']} images")
            self.golden = None
        elif kind == "golden_restored":
            self.golden = None
            self._write(f"[GOLDEN] Restored {event['total']} cached references and measured timings; one warm-up verified")
        elif kind == "golden_incomplete":
            self.golden = None
            self._write(f"[GOLDEN] INCOMPLETE {event['received']}/{event['total']} | "
                        f"missing={event['missing_image_ids']} | attempt={event['attempt']}/{event['max_attempts']}")
        elif kind == "golden_retry":
            self.unstable = True
            self._write(f"[GOLDEN] Retrying COMPLETE pass {event['attempt']}/{event['max_attempts']} | "
                        "no fault inference will be dispatched until verification succeeds")
        elif kind == "recovery_started":
            self.phase = "Crash/timeout recovery: restoring communication"
            self.activity = None
            self.recovering = True
            if event.get("group_id") is not None:
                self.physical_signatures.add(event["group_id"])
            self.recoveries += 1
            self.crashes += bool(event.get("confirmed_crash"))
            self.timeouts += event.get("status") == "timeout"
            self.clean_groups = 0
            if self.group:
                self.group["recoveries"] += 1
                self.unstable |= self.group["recoveries"] >= 2
            self.unstable |= event.get("status") == "timeout"
            self._write(f"[RECOVERY] Starting | image={event['image']} | {event['reason']}")
            self._render(force=True)
        elif kind in ("recovery_completed", "recovery_failed"):
            self.phase = "Communication restored" if kind == "recovery_completed" else "Recovery failed"
            self.recovering = False
            self.golden = None
            self.recovery_s += event.get("elapsed_s", 0.)
            self._write(f"[RECOVERY] {'Completed' if kind == 'recovery_completed' else 'FAILED'} "
                        f"| {event.get('method', event.get('reason', ''))}")
        elif kind == "evaluation_early_stopped":
            self._write(f"[EARLY STOP] {self.current} | {event['reason']} | "
                        f"observed={event['observed']}/{event['total']} | remaining images NOT EXECUTED")
        elif kind == "campaign_completed":
            self._campaign(completed=True)
        elif kind == "campaign_interrupted":
            self._write(f"[CAMPAIGN] Interrupted | {event['reason']}")
        elif kind == "heartbeat":
            self._render()

    def close(self):
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        with self._lock:
            if self.enabled and self.line_width:
                self._write("")
            if self._log is not None:
                try:
                    self._log.close()
                except OSError as exc:
                    self._log = None
                    self._write(f"[WARNING] Could not close progress log cleanly: {exc}")
                self._log = None
