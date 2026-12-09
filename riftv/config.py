"""Declarative YAML configuration loader and schema for FI experiments."""
from __future__ import annotations

import datetime
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


# ---------------------------------------------------------------------------
# Schema dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    tflite: str
    subset_npz: str


@dataclass
class MemoryCampaignConfig:
    target_ops: List[str] = field(default_factory=lambda: ["CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"])


# Valid RISC-V GPR names (x1–x31) — must stay in sync with population.RISCV_REGISTERS.
VALID_REGISTER_NAMES = {
    "ra", "sp", "gp", "tp",
    "t0", "t1", "t2", "t3", "t4", "t5", "t6",
    "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
    "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7",
}

# Applies only to directed discovery. General reliability campaigns may use all GPRs.
DISCOVERY_REGISTER_EXCLUSIONS = {
    "sp": {"register_id": 1, "reason": "stack pointer: corruption threatens execution and availability"},
    "gp": {"register_id": 2, "reason": "global pointer: corruption threatens global-data access"},
    "ra": {"register_id": 0, "reason": "return address: corruption threatens control flow"},
}


@dataclass
class RegisterCampaignConfig:
    target_ops: List[str] = field(default_factory=lambda: ["CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"])
    slot_count: int = 3
    registers: Union[str, List[str]] = "all"
    bits: Union[str, List[int]] = "all"


@dataclass
class MultiInjectionConfig:
    enabled: bool = False
    count: int = 2
    num_groups: int = 500
    seed: int = 42


@dataclass
class CampaignConfig:
    type: str  # "memory", "register"
    fault_duration: str = "permanent"  # "transient" (per-operator, MicroFI) or "permanent" (whole inference)
    memory: Optional[MemoryCampaignConfig] = None
    register: Optional[RegisterCampaignConfig] = None
    multi_injection: Optional[MultiInjectionConfig] = None


@dataclass
class SamplingConfig:
    method: str = "stratified"
    confidence: float = 0.95
    margin: float = 0.05
    p_prior: float = 0.5
    seed: int = 1337
    group_by: List[str] = field(default_factory=lambda: ["op_index", "op_name"])


@dataclass
class FirmwareConfig:
    src_dir: str = "firmware/src"
    platform: str = "espressif32"
    board: str = "esp32-c3-devkitm-1"
    framework: str = "espidf"
    monitor_speed: int = 460800
    extra_build_flags: List[str] = field(default_factory=list)
    flash_size: Optional[str] = None          # e.g. "2MB", "4MB" — overrides board default
    idf_target: Optional[str] = None          # e.g. "esp32c6" — override IDF_TARGET
    sdkconfig_defaults: List[str] = field(default_factory=list)  # extra sdkconfig fragments
    tensor_arena_size_kb: Optional[int] = None  # None = auto-detect from heap at runtime
    partitions: Optional[str] = None         # custom CSV, relative to the firmware project


# Valid serial transports — extend this tuple when adding new channels.
VALID_TRANSPORTS = ("uart0", "usb_serial_jtag")


@dataclass
class SerialConfig:
    port: str = "COM3"
    baud: int = 460800
    boot_timeout_s: int = 30
    transport: str = "uart0"              # "uart0" or "usb_serial_jtag"
    run_port: Optional[str] = None        # capture port (defaults to *port* when None)
    reset_before_capture: Optional[bool] = None  # None = auto (True for uart0, False for usb_serial_jtag)
    supervisor_port: Optional[str] = None  # Pico supervisor COM port for out-of-band EN/RST reset
    max_hang_recoveries: int = 3          # HW reset attempts when firmware hangs without rebooting
    hang_recovery_delay_s: float = 2.0    # seconds to wait between HW reset attempts
    # ---- Crash-inference threshold (statistical / cost trade-off) -------
    # Number of consecutive crashes needed on the *same* fault index
    # before its remaining images are synthesized as ``inferred=True``
    # crash rows (skipping the actual dispatch + crash-recovery cost).
    # Any ok/SDC observation on the same fault resets the counter, so
    # the crashes must be strictly back-to-back.
    #
    # 0 (default)  → never infer; every (fault, image) pair is dispatched
    #                and measured.  Most statistically faithful — the only
    #                images skipped are those after a ``fatal_hang`` (chip
    #                physically unable to accept jobs).  Recommended.
    # 1            → infer immediately after the *first* crash.  Equivalent
    #                to the legacy "deterministic crash" assumption: cheap
    #                but biased for intermittent faults (a fault with true
    #                p_crash = 0.1 reported as 100 % crash if it tripped
    #                on the first image).
    # N ≥ 2        → require N consecutive crashes (1 original + N-1
    #                verification crashes) before inferring.  Middle ground
    #                between the two extremes.  N=6 misses intermittent
    #                faults with p_crash ≥ 0.95 about 77 % of the time but
    #                catches anything with p_crash ≤ 0.5 with ≥ 96.9 %
    #                probability.
    crash_inference_threshold: int = 0
    # ---- Adaptive job-timeout calibration --------------------------------
    # The host scheduler measures the worst inter-result gap during the
    # golden phase and uses ``max_gap × safety_factor`` as the per-job
    # timeout, clamped to [min_s, max_s].  This avoids waiting an
    # arbitrary ~60 s on tiny models while still leaving headroom on
    # large ones.  Set *safety_factor* to None to disable calibration
    # and fall back to *max_s* as a fixed timeout.
    job_timeout_safety_factor: Optional[float] = 20.0
    job_timeout_min_s: float = 1.0
    job_timeout_max_s: float = 60.0
    # Adaptive only: repeat an entire golden pass after a completed but
    # incomplete transmission. A timeout/identity failure is never retried here.
    adaptive_golden_max_attempts: int = 1

    def __post_init__(self):
        if (type(self.adaptive_golden_max_attempts) is not int
                or not 1 <= self.adaptive_golden_max_attempts <= 5):
            raise ValueError("serial.adaptive_golden_max_attempts must be an integer in 1..5.")


@dataclass
class OutputConfig:
    dir: str = "runs/{name}_{timestamp}"
    formats: List[str] = field(default_factory=lambda: ["csv", "jsonl"])


MAX_DYNAMIC_FAULTS = 32  # One uint32_t application bit per member on the device.


@dataclass
class AdaptiveProgressConfig:
    """Presentation settings kept outside the scientific adaptive fingerprint."""

    mode: str = "auto"
    interval_s: float = 2.0

    def __post_init__(self):
        import math
        if self.mode not in ("auto", "plain", "off"):
            raise ValueError("adaptive_progress.mode must be auto, plain or off.")
        if (type(self.interval_s) not in (int, float) or not math.isfinite(self.interval_s)
                or self.interval_s <= 0):
            raise ValueError("adaptive_progress.interval_s must be finite and positive.")


@dataclass
class ExhaustiveConfig:
    enabled: bool = True
    max_group_evaluations: int = 500
    domain: str = "full_pool"
    pool_size: Optional[int] = None

    def validate(self):
        if type(self.enabled) is not bool:
            raise ValueError("adaptive.exhaustive.enabled must be a YAML boolean.")
        if type(self.max_group_evaluations) is not int or self.max_group_evaluations < 1:
            raise ValueError("adaptive.exhaustive.max_group_evaluations must be positive.")
        if self.domain not in ("full_pool", "reduced_pool"):
            raise ValueError("adaptive.exhaustive.domain must be full_pool or reduced_pool.")
        if self.domain == "reduced_pool":
            if type(self.pool_size) is not int or self.pool_size < 1:
                raise ValueError("reduced_pool requires an explicit positive exhaustive.pool_size.")
        elif self.pool_size is not None:
            raise ValueError("exhaustive.pool_size is only valid with reduced_pool.")


@dataclass
class ValidationConfig:
    enabled: bool = False
    subset_npz: Optional[str] = None
    source_samples: int = 100
    control_samples: int = 100
    seed: int = 1337
    stratify_controls: bool = True
    previously_examined_npz: List[str] = field(default_factory=list)

    def validate(self):
        if (not isinstance(self.previously_examined_npz, list)
                or any(not isinstance(p, str) or not p for p in self.previously_examined_npz)):
            raise ValueError("validation.previously_examined_npz must list previously examined subsets.")
        for key in ("enabled", "stratify_controls"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"adaptive.validation.{key} must be a YAML boolean.")
        for key in ("source_samples", "control_samples", "seed"):
            value = getattr(self, key)
            if type(value) is not int or value < (0 if key == "seed" else 1):
                raise ValueError(f"Invalid adaptive.validation.{key}.")
        if self.enabled and not self.subset_npz:
            raise ValueError("Enabled validation requires subset_npz.")


@dataclass
class CrashPolicyConfig:
    """Adaptive-only operational limits; no inferred experimental outcomes."""

    enabled: bool = False
    max_consecutive_confirmed_crashes: int = 2
    max_recoveries_per_group: int = 4
    max_consecutive_reboots: int = 3
    max_communication_errors: int = 2
    max_evaluation_s: Optional[float] = None

    def validate(self):
        import math
        if type(self.enabled) is not bool:
            raise ValueError("adaptive.crash_policy.enabled must be a YAML boolean.")
        for key in ("max_consecutive_confirmed_crashes", "max_recoveries_per_group",
                    "max_consecutive_reboots", "max_communication_errors"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"adaptive.crash_policy.{key} must be a positive integer.")
        value = self.max_evaluation_s
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
            raise ValueError("adaptive.crash_policy.max_evaluation_s must be finite and positive or null.")


@dataclass
class AdaptiveWorkflowConfig:
    """One recommended experiment; advanced V3 features remain opt-in internally."""

    enabled: bool = False
    diagnostic_repetitions: int = 3
    diagnostic_faults: int = 1
    temporal_slot_count: int = 1
    temporal_search_enabled: bool = False
    temporal_faults: int = 3
    temporal_images_per_arm: int = 4
    exclude_previous_validation: bool = True

    def validate(self):
        if any(type(getattr(self, name)) is not bool for name in
               ("enabled", "exclude_previous_validation", "temporal_search_enabled")):
            raise ValueError("adaptive.workflow flags must be YAML booleans.")
        if type(self.diagnostic_repetitions) is not int or not 2 <= self.diagnostic_repetitions <= 5:
            raise ValueError("workflow.diagnostic_repetitions must be in 2..5.")
        for name, low, high in (("diagnostic_faults", 1, 8), ("temporal_slot_count", 1, 5),
                                ("temporal_faults", 1, 8), ("temporal_images_per_arm", 1, 10)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"workflow.{name} must be in {low}..{high}.")
        if self.temporal_search_enabled and (not self.enabled or self.temporal_slot_count < 2):
            raise ValueError("Temporal search requires workflow.enabled and temporal_slot_count >= 2.")


@dataclass
class AdaptiveConfig:
    """Opt-in host-driven RegisterFI; legacy sampling remains the default."""

    enabled: bool = False
    initial_sfi_csv: Optional[str] = None
    initial_sfi_manifest: Optional[str] = None
    require_initial_sfi: bool = True
    source_class: int = 1
    target_class: int = 8
    max_group_size: int = 2
    beam_width: int = 4
    candidate_pool_size: int = 12
    max_group_evaluations: int = 90
    exhaustive: ExhaustiveConfig = field(default_factory=ExhaustiveConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    crash_policy: CrashPolicyConfig = field(default_factory=CrashPolicyConfig)
    workflow: AdaptiveWorkflowConfig = field(default_factory=AdaptiveWorkflowConfig)
    same_operator_and_slot: bool = True
    combination_domain: str = "intra_operator"
    search_methods: List[str] = field(default_factory=lambda: ["beam"])
    diverse_beam_width: int = 8
    pool_policy: str = "legacy"
    output_vector: bool = False
    require_full_application: bool = True
    seed: int = 1337
    selection_policy: str = "asr_then_preservation"
    search_image_ids: List[int] = field(default_factory=list)
    random_seeds: List[int] = field(default_factory=lambda: [1337, 42, 2026])
    max_unavailability: float = 1.0
    min_application_coverage: float = 0.0
    target_asr: float = 1.0
    # At least five golden-correct observations per arm prevents 1/1 success
    # from ranking as a feasible result in the 100-image MNIST pilot.
    min_source_attempts: int = 5
    min_control_attempts: int = 5
    # Requested exploration quota is ceil(candidate_pool_size * fraction), for both pool policies.
    exploration_fraction: float = 0.25
    # "budget" compares preservation after perfect ASR; "target_asr" is opt-in.
    stop_policy: str = "budget"

    def __post_init__(self):
        if isinstance(self.workflow, dict):
            self.workflow = AdaptiveWorkflowConfig(**self.workflow)
        if not isinstance(self.workflow, AdaptiveWorkflowConfig):
            raise ValueError("adaptive.workflow must be a mapping.")
        if isinstance(self.crash_policy, dict):
            self.crash_policy = CrashPolicyConfig(**self.crash_policy)
        if not isinstance(self.crash_policy, CrashPolicyConfig):
            raise ValueError("adaptive.crash_policy must be a mapping.")
        if isinstance(self.validation, dict):
            self.validation = ValidationConfig(**self.validation)
        if not isinstance(self.validation, ValidationConfig):
            raise ValueError("adaptive.validation must be a mapping.")
        if isinstance(self.exhaustive, dict):
            self.exhaustive = ExhaustiveConfig(**self.exhaustive)
        if not isinstance(self.exhaustive, ExhaustiveConfig):
            raise ValueError("adaptive.exhaustive must be a mapping.")

    def seed_quotas(self) -> tuple[int, int]:
        """Requested (exploitation, exploration); preserve legacy ceiling rounding."""
        if type(self.candidate_pool_size) is not int or self.candidate_pool_size < 1:
            raise ValueError("adaptive.candidate_pool_size must be a positive integer.")
        if (type(self.exploration_fraction) not in (int, float)
                or not 0 <= self.exploration_fraction <= 1):
            raise ValueError("adaptive.exploration_fraction must be a finite number in [0, 1].")
        exploration = math.ceil(self.candidate_pool_size * self.exploration_fraction)
        return self.candidate_pool_size - exploration, exploration

    def validate(self, campaign: CampaignConfig) -> None:
        for name in ("enabled", "require_initial_sfi", "same_operator_and_slot", "require_full_application", "output_vector"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"adaptive.{name} must be a YAML boolean.")
        if not self.enabled:
            return
        if campaign.type != "register" or (campaign.multi_injection and campaign.multi_injection.enabled):
            raise ValueError("adaptive requires a single RegisterFI campaign (no static multi_injection).")
        if not self.require_initial_sfi:
            raise ValueError("adaptive.require_initial_sfi must be true: search requires audited SFI seeds.")
        if not self.require_full_application:
            raise ValueError("Adaptive experiments require full application.")
        if self.combination_domain not in ("intra_operator", "inter_operator", "mixed"):
            raise ValueError("Unsupported adaptive.combination_domain.")
        if self.same_operator_and_slot != (self.combination_domain == "intra_operator"):
            raise ValueError("same_operator_and_slot must agree with combination_domain.")
        if type(self.max_group_size) is not int or not 1 <= self.max_group_size <= MAX_DYNAMIC_FAULTS:
            raise ValueError(f"adaptive.max_group_size must be in 1..{MAX_DYNAMIC_FAULTS}.")
        if self.combination_domain == "inter_operator" and (
                self.max_group_size > 2 or campaign.fault_duration != "transient"):
            raise ValueError("Experimental inter_operator supports transient pairs only (max_group_size <= 2).")
        if self.combination_domain == "mixed" and (campaign.fault_duration != "transient" or self.max_group_size > 4):
            raise ValueError("Mixed domain supports transient intra-operator groups up to four and interoperator pairs only.")
        self.exhaustive.validate()
        self.validation.validate()
        self.crash_policy.validate()
        self.workflow.validate()
        if self.workflow.temporal_search_enabled and self.exhaustive.domain != "full_pool":
            raise ValueError("Temporal search requires exhaustive.domain=full_pool so new slots remain in the common pool.")
        if self.workflow.enabled:
            if (not self.validation.enabled or campaign.fault_duration != "transient"
                    or self.combination_domain not in ("intra_operator", "mixed") or self.max_group_size > 4
                    or not campaign.register or campaign.register.slot_count != 1):
                raise ValueError("Consolidated workflow requires independent validation, transient intra-operator or mixed groups, one SFI slot and at most four flips.")
            if (len(self.search_methods) != 1 or len(self.random_seeds) != 1
                    or self.stop_policy != "budget" or not self.crash_policy.enabled):
                raise ValueError("Consolidated workflow requires one adaptive method, one random seed, budget stopping and crash recovery limits.")
            if max(self.source_class, self.target_class) > 9:
                raise ValueError("Consolidated workflow is restricted to MNIST classes 0..9.")
        if (not isinstance(self.search_methods, list) or not self.search_methods
                or len(set(self.search_methods)) != len(self.search_methods)
                or any(m not in ("beam", "diverse") for m in self.search_methods)):
            raise ValueError("adaptive.search_methods must contain unique beam/diverse methods.")
        if self.pool_policy not in ("legacy", "stratified"):
            raise ValueError("adaptive.pool_policy must be legacy or stratified.")
        for key in ("beam_width", "diverse_beam_width", "candidate_pool_size", "max_group_evaluations"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"adaptive.{key} must be a positive integer.")
        if (type(self.source_class) is not int or type(self.target_class) is not int
                or self.source_class == self.target_class or min(self.source_class, self.target_class) < 0):
            raise ValueError("adaptive source and target classes must be different nonnegative integers.")
        if self.selection_policy not in ("asr_then_preservation", "asr_preservation_target_margin"):
            raise ValueError("Unsupported adaptive.selection_policy.")
        if self.selection_policy == "asr_preservation_target_margin" and not self.output_vector:
            raise ValueError("Target-margin selection requires adaptive.output_vector=true.")
        if self.selection_policy == "asr_preservation_target_margin" and max(self.source_class, self.target_class) > 9:
            raise ValueError("Target-margin selection requires output classes in 0..9.")
        for key in ("max_unavailability", "min_application_coverage", "target_asr"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"adaptive.{key} must be in [0, 1].")
        self.seed_quotas()
        if self.stop_policy not in ("budget", "target_asr"):
            raise ValueError("adaptive.stop_policy must be budget or target_asr.")
        for key in ("min_source_attempts", "min_control_attempts"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"adaptive.{key} must be a positive integer.")
        ids = self.search_image_ids
        if (not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids)
                or len(ids) != len(set(ids))):
            raise ValueError("adaptive.search_image_ids must be a list of unique nonnegative integers.")
        if not self.random_seeds or any(type(s) is not int for s in self.random_seeds):
            raise ValueError("adaptive.random_seeds must contain integer seeds.")
        if type(self.seed) is not int or self.seed < 0 or any(s < 0 for s in self.random_seeds):
            raise ValueError("adaptive seeds must be nonnegative integers.")
        reg = campaign.register
        if reg and (not 1 <= reg.slot_count <= 255 or reg.registers == [] or reg.bits == []):
            raise ValueError("Adaptive register domain must be nonempty, with slot_count in 1..255.")
        if reg and (reg.registers == "all" or set(reg.registers) & set(DISCOVERY_REGISTER_EXCLUSIONS)):
            raise ValueError("Adaptive discovery requires an explicit register list excluding "
                             + ", ".join(DISCOVERY_REGISTER_EXCLUSIONS) + ".")


@dataclass
class BalancedDatasetConfig:
    enabled: bool = False
    input_npz: Optional[str] = None
    images_per_class: int = 40
    seed: int = 1337
    planning_baseline_run: Optional[str] = None

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("balanced_dataset.enabled must be boolean")
        if any(type(v) is not int for v in (self.images_per_class, self.seed)):
            raise ValueError("Balanced quotas and seed must be integers")
        if self.images_per_class < 1 or self.seed < 0:
            raise ValueError("Require images_per_class > 0 and seed >= 0")


@dataclass
class TransitionDiscoveryConfig:
    enabled: bool = False
    mode: str = "recommendation"
    min_source_images: int = 20
    min_availability: float = 0.8
    min_application_coverage: float = 0.8
    difficult_below: float = 0.3
    intermediate_high_above: float = 0.8
    easy_at: float = 0.9
    auto_count: int = 3

    def __post_init__(self):
        if type(self.enabled) is not bool or self.mode not in ("manual", "recommendation", "automatic"):
            raise ValueError("Invalid transition_discovery enabled/mode")
        if any(type(v) is not int or v < 1 for v in (self.min_source_images, self.auto_count)):
            raise ValueError("Transition support and auto_count must be positive integers")
        if not 0 <= self.difficult_below <= self.intermediate_high_above < self.easy_at <= 1:
            raise ValueError("Invalid ordered difficulty thresholds")
        if not 0 <= self.min_availability <= 1 or not 0 <= self.min_application_coverage <= 1:
            raise ValueError("Invalid discovery availability/application thresholds")


@dataclass
class ExperimentConfig:
    name: str
    description: str
    model: ModelConfig
    campaign: CampaignConfig
    sampling: SamplingConfig
    firmware: FirmwareConfig
    serial: SerialConfig
    output: OutputConfig

    # Resolved at load time
    _root: Path = field(default=Path("."), repr=False)
    adaptive: AdaptiveConfig = field(default_factory=AdaptiveConfig)
    _config_path: Optional[Path] = field(default=None, repr=False)
    adaptive_progress: AdaptiveProgressConfig = field(default_factory=AdaptiveProgressConfig)
    balanced_dataset: BalancedDatasetConfig = field(default_factory=BalancedDatasetConfig)
    transition_discovery: TransitionDiscoveryConfig = field(default_factory=TransitionDiscoveryConfig)

    # ---- helpers -----------------------------------------------------------

    def resolve_path(self, p: str) -> Path:
        """Resolve a path relative to the config file's parent directory."""
        if self.adaptive.workflow.enabled:
            p = p.replace("{source}", str(self.adaptive.source_class)).replace("{target}", str(self.adaptive.target_class))
        path = Path(p)
        if path.is_absolute():
            return path
        return (self._root / path).resolve()

    def resolve_output_dir(self) -> Path:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        rendered = self.output.dir.replace("{name}", self.name).replace("{timestamp}", ts)
        return self.resolve_path(rendered)

    @property
    def tflite_path(self) -> Path:
        return self.resolve_path(self.model.tflite)

    @property
    def subset_npz_path(self) -> Path:
        return self.resolve_path(self.model.subset_npz)

    @property
    def firmware_src_path(self) -> Path:
        return self.resolve_path(self.firmware.src_dir)


# ---------------------------------------------------------------------------
# YAML loader
# ---------------------------------------------------------------------------

def _get(d: Dict[str, Any], key: str, default: Any = None) -> Any:
    return d.get(key, default)


def _parse_model(raw: Dict[str, Any]) -> ModelConfig:
    return ModelConfig(
        tflite=raw["tflite"],
        subset_npz=raw["subset_npz"],
    )


def _parse_campaign(raw: Dict[str, Any]) -> CampaignConfig:
    ctype = raw["type"]
    fault_duration = raw.get("fault_duration", "permanent")
    if fault_duration not in ("transient", "permanent"):
        raise ValueError(f"campaign.fault_duration must be 'transient' or 'permanent', got '{fault_duration}'")

    memory = None
    register = None

    if ctype in ("memory", "hybrid"):
        mem_raw = raw.get("memory", {})
        memory = MemoryCampaignConfig(
            target_ops=mem_raw.get("target_ops", MemoryCampaignConfig().target_ops),
        )

    if ctype in ("register", "hybrid"):
        reg_raw = raw.get("register", {})
        raw_regs = reg_raw.get("registers", "all")
        if isinstance(raw_regs, list):
            unknown = set(raw_regs) - VALID_REGISTER_NAMES
            if unknown:
                raise ValueError(
                    f"campaign.register.registers contains unknown register name(s): {sorted(unknown)}. "
                    f"Valid names: {sorted(VALID_REGISTER_NAMES)}"
                )
            registers: Union[str, List[str]] = raw_regs
        else:
            if raw_regs != "all":
                raise ValueError(
                    f"campaign.register.registers must be 'all' or a list of register names, got '{raw_regs}'"
                )
            registers = "all"
        raw_bits = reg_raw.get("bits", "all")
        if isinstance(raw_bits, list):
            for b in raw_bits:
                if not isinstance(b, int) or b < 0 or b > 31:
                    raise ValueError(
                        f"campaign.register.bits entries must be integers in 0..31, got {b!r}"
                    )
            bits: Union[str, List[int]] = sorted(set(raw_bits))
        else:
            if raw_bits != "all":
                raise ValueError(
                    f"campaign.register.bits must be 'all' or a list of bit indices (0-31), got '{raw_bits}'"
                )
            bits = "all"
        register = RegisterCampaignConfig(
            target_ops=reg_raw.get("target_ops", RegisterCampaignConfig().target_ops),
            slot_count=reg_raw.get("slot_count", 3),
            registers=registers,
            bits=bits,
        )

    mi_raw = raw.get("multi_injection", {})
    multi_injection = None
    if mi_raw and mi_raw.get("enabled", False):
        multi_injection = MultiInjectionConfig(
            enabled=True,
            count=mi_raw.get("count", 2),
            num_groups=mi_raw.get("num_groups", 500),
            seed=mi_raw.get("seed", 42),
        )

    return CampaignConfig(
        type=ctype, fault_duration=fault_duration,
        memory=memory, register=register, multi_injection=multi_injection,
    )


def _parse_sampling(raw: Optional[Dict[str, Any]]) -> SamplingConfig:
    if raw is None:
        return SamplingConfig()
    return SamplingConfig(
        method=raw.get("method", "stratified"),
        confidence=raw.get("confidence", 0.95),
        margin=raw.get("margin", 0.05),
        p_prior=raw.get("p_prior", 0.5),
        seed=raw.get("seed", 1337),
        group_by=raw.get("group_by", ["op_index", "op_name"]),
    )


def _parse_firmware(raw: Optional[Dict[str, Any]]) -> FirmwareConfig:
    if raw is None:
        return FirmwareConfig()
    sdk_defaults = raw.get("sdkconfig_defaults", [])
    if isinstance(sdk_defaults, str):
        sdk_defaults = [sdk_defaults]
    return FirmwareConfig(
        src_dir=raw.get("src_dir", FirmwareConfig.src_dir),
        platform=raw.get("platform", FirmwareConfig.platform),
        board=raw.get("board", FirmwareConfig.board),
        framework=raw.get("framework", FirmwareConfig.framework),
        monitor_speed=raw.get("monitor_speed", FirmwareConfig.monitor_speed),
        extra_build_flags=raw.get("extra_build_flags", []),
        flash_size=raw.get("flash_size", None),
        idf_target=raw.get("idf_target", None),
        sdkconfig_defaults=sdk_defaults,
        tensor_arena_size_kb=raw.get("tensor_arena_size_kb", None),
        partitions=raw.get("partitions", None),
    )


def _parse_serial(raw: Optional[Dict[str, Any]]) -> SerialConfig:
    if raw is None:
        return SerialConfig()
    transport = raw.get("transport", "uart0")
    if transport not in VALID_TRANSPORTS:
        raise ValueError(
            f"serial.transport must be one of {VALID_TRANSPORTS}, got '{transport}'"
        )
    reset_val = raw.get("reset_before_capture", None)
    safety_raw = raw.get("job_timeout_safety_factor", 20.0)
    safety = None if safety_raw is None else float(safety_raw)
    return SerialConfig(
        port=raw.get("port", "COM3"),
        baud=raw.get("baud", 460800),
        boot_timeout_s=raw.get("boot_timeout_s", 30),
        transport=transport,
        run_port=raw.get("run_port", None),
        reset_before_capture=reset_val,
        supervisor_port=raw.get("supervisor_port", None),
        max_hang_recoveries=raw.get("max_hang_recoveries", 3),
        hang_recovery_delay_s=float(raw.get("hang_recovery_delay_s", 2.0)),
        crash_inference_threshold=int(
            raw.get(
                "crash_inference_threshold",
                # Backward-compat alias from the short-lived previous name.
                raw.get("crash_verification_batch", 0),
            )
        ),
        job_timeout_safety_factor=safety,
        job_timeout_min_s=float(raw.get("job_timeout_min_s", 1.0)),
        job_timeout_max_s=float(raw.get("job_timeout_max_s", 60.0)),
        adaptive_golden_max_attempts=raw.get("adaptive_golden_max_attempts", 1),
    )


def _parse_output(raw: Optional[Dict[str, Any]]) -> OutputConfig:
    if raw is None:
        return OutputConfig()
    return OutputConfig(
        dir=raw.get("dir", OutputConfig().dir),
        formats=raw.get("formats", ["csv", "jsonl"]),
    )


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment YAML configuration file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError("Config file must be a YAML mapping at the top level.")

    legacy = sorted(set(raw.get("adaptive") or {}) & {"holdout_fraction", "holdout_image_ids"})
    if "search_per_class" in (raw.get("balanced_dataset") or {}):
        legacy.append("balanced_dataset.search_per_class")
    if legacy:
        raise ValueError("Legacy search/holdout options are unsupported: " + ", ".join(legacy)
                         + ". Migration: remove these options, use all discovery images, prepare an "
                         "independent validation dataset and choose NEW dataset/run paths. "
                         "Historical checkpoints require their original code/config; never overwrite them.")

    exp_raw = raw.get("experiment", raw)

    name = exp_raw.get("name", path.stem)
    description = exp_raw.get("description", "")

    if "model" not in raw:
        raise ValueError("Config must include a 'model' section with 'tflite' and 'subset_npz'.")
    if "campaign" not in raw:
        raise ValueError("Config must include a 'campaign' section with at least 'type'.")

    cfg = ExperimentConfig(
        name=name,
        description=description,
        model=_parse_model(raw["model"]),
        campaign=_parse_campaign(raw["campaign"]),
        sampling=_parse_sampling(raw.get("sampling")),
        firmware=_parse_firmware(raw.get("firmware")),
        serial=_parse_serial(raw.get("serial")),
        output=_parse_output(raw.get("output")),
        _root=path.parent.resolve(),
        adaptive=AdaptiveConfig(**(raw.get("adaptive") or {})),
        adaptive_progress=AdaptiveProgressConfig(**(raw.get("adaptive_progress") or {})),
        _config_path=path.resolve(),
        balanced_dataset=BalancedDatasetConfig(**(raw.get("balanced_dataset") or {})),
        transition_discovery=TransitionDiscoveryConfig(**(raw.get("transition_discovery") or {})),
    )

    # Validate campaign type
    valid_types = ("memory", "register", "hybrid")
    if cfg.campaign.type not in valid_types:
        raise ValueError(f"campaign.type must be one of {valid_types}, got '{cfg.campaign.type}'")

    cfg.adaptive.validate(cfg.campaign)
    return cfg
