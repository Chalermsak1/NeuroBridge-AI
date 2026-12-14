"""Stage 4: SRRR 3D Drinking Task, Bimanual Towel Fold & Flexor Synergy ADL Engine."""
from .bimanual_towel import BimanualTowelAnalysis, analyze_bimanual_towel_fold
from .flexor_synergy import (
    ADLFlexorSynergyModel,
    SynergyCouplingSummary,
    analyze_proximal_distal_synergy,
    train_and_evaluate_stage4_adl_synergy,
)
from .srrr_drinking import (
    DRINKING_PHASE_NAMES,
    SRRRDrinkingAnalysis,
    analyze_srrr_drinking_task,
    collapse_phase_sequence,
    compute_primseq_metrics,
)

__all__ = [
    "DRINKING_PHASE_NAMES",
    "SRRRDrinkingAnalysis",
    "analyze_srrr_drinking_task",
    "collapse_phase_sequence",
    "compute_primseq_metrics",
    "BimanualTowelAnalysis",
    "analyze_bimanual_towel_fold",
    "SynergyCouplingSummary",
    "ADLFlexorSynergyModel",
    "analyze_proximal_distal_synergy",
    "train_and_evaluate_stage4_adl_synergy",
]
