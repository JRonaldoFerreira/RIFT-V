"""RIFT-V — Runtime-aware Injection of Faults in TinyML on RISC-V.

A statistical fault injection framework for evaluating TinyML inference
reliability on RISC-V microcontrollers.
"""

__version__ = "0.2.0"

# Keep python -m riftv.cli light enough to report startup before NumPy/pandas.
from importlib import import_module
# This small stdlib-only module shares its name with the public function.
# Bind the function now so later submodule imports cannot shadow the export.
from riftv.targeted_metrics import targeted_metrics

_EXPORTS = {'AdaptiveConfig': ('riftv.config', 'AdaptiveConfig'),
 'ExperimentConfig': ('riftv.config', 'ExperimentConfig'),
 'load_config': ('riftv.config', 'load_config'),
 'Experiment': ('riftv.experiment', 'Experiment'),
 'AdaptiveCampaign': ('riftv.adaptive_campaign', 'AdaptiveCampaign'),
 'RegisterFault': ('riftv.adaptive_search', 'RegisterFault'),
 'targeted_metrics': ('riftv.targeted_metrics', 'targeted_metrics'),
 'quantize_model': ('riftv.model_utils', 'quantize_model'),
 'prepare_test_subset': ('riftv.model_utils', 'prepare_test_subset'),
 'CampaignData': ('riftv.analysis', 'CampaignData'),
 'PhysicalAnalysisReport': ('riftv.analysis', 'PhysicalAnalysisReport'),
 'generate_physical_report': ('riftv.analysis', 'generate_physical_report'),
 'load_campaign_data': ('riftv.analysis', 'load_campaign_data'),
 'enrich_results': ('riftv.analysis', 'enrich_results'),
 'bin_by_physical_offset': ('riftv.analysis', 'bin_by_physical_offset'),
 'criticality_by_tensor': ('riftv.analysis', 'criticality_by_tensor'),
 'criticality_by_operator': ('riftv.analysis', 'criticality_by_operator'),
 'physical_heatmap_data': ('riftv.analysis', 'physical_heatmap_data'),
 'contiguity_analysis': ('riftv.analysis', 'contiguity_analysis'),
 'semantic_vs_physical': ('riftv.analysis', 'semantic_vs_physical'),
 'find_critical_regions': ('riftv.analysis', 'find_critical_regions'),
 'byte_level_vulnerability': ('riftv.analysis', 'byte_level_vulnerability'),
 'OverheadCalibration': ('riftv.overhead', 'OverheadCalibration'),
 'OverheadReport': ('riftv.overhead', 'OverheadReport'),
 'OverheadSummary': ('riftv.overhead', 'OverheadSummary'),
 'load_overhead_report': ('riftv.overhead', 'load_overhead_report'),
 'MICROFI_CYCLES_PER_INJECTION': ('riftv.overhead', 'MICROFI_CYCLES_PER_INJECTION'),
 'MICROFI_US_PER_INJECTION': ('riftv.overhead', 'MICROFI_US_PER_INJECTION')}

def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))


__all__ = [
    "ExperimentConfig",
    "Experiment",
    "load_config",
    "AdaptiveConfig",
    "AdaptiveCampaign",
    "RegisterFault",
    "targeted_metrics",
    # Model utilities
    "quantize_model",
    "prepare_test_subset",
    # Analysis
    "CampaignData",
    "PhysicalAnalysisReport",
    "generate_physical_report",
    "load_campaign_data",
    "enrich_results",
    "bin_by_physical_offset",
    "criticality_by_tensor",
    "criticality_by_operator",
    "physical_heatmap_data",
    "contiguity_analysis",
    "semantic_vs_physical",
    "find_critical_regions",
    "byte_level_vulnerability",
    # Overhead accounting (microFI-comparable)
    "OverheadCalibration",
    "OverheadReport",
    "OverheadSummary",
    "load_overhead_report",
    "MICROFI_CYCLES_PER_INJECTION",
    "MICROFI_US_PER_INJECTION",
]
