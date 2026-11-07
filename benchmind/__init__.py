"""BenchMind: Autonomous Multimodal Hardware & Signal Diagnostics Agent."""
from __future__ import annotations

__version__ = "0.2.0"

from .agent_loop import BenchMindReport, run_autonomous_loop
from .copilot import (
    HACKATHON_TEAM_ID,
    CopilotDiagnosis,
    HardwareCopilot,
    ProbeActionItem,
    RootCauseHypothesis,
    analyze_dsp_spectrum,
    analyze_uart_telemetry,
    run_hardware_copilot,
    validate_copilot_diagnosis,
)
from .dashboard import (
    build_dashboard_dataset,
    generate_dashboard_html,
    write_dashboard,
)
from .dsp_repair import (
    BiquadDF2T,
    check_biquad_impulse_stability,
    validate_biquad_stability,
)
from .triage import (
    ALLOWED_EVIDENCE_IDS,
    ALLOWED_FINDING_IDS,
    BASETEN_API_URL,
    BASETEN_MODEL_ID,
    BasetenMuseSparkClient,
    MuseSparkOpenTriageAdapter,
    TriageAdapter,
    call_baseten_muse_spark,
    deterministic_offline_triage,
    validate_evidence_ids,
    validate_finding_ids,
    validate_hardware_evaluated,
    validate_triage_response,
)

__all__ = [
    "ALLOWED_EVIDENCE_IDS",
    "ALLOWED_FINDING_IDS",
    "BASETEN_API_URL",
    "BASETEN_MODEL_ID",
    "HACKATHON_TEAM_ID",
    "BasetenMuseSparkClient",
    "BenchMindReport",
    "BiquadDF2T",
    "CopilotDiagnosis",
    "HardwareCopilot",
    "MuseSparkOpenTriageAdapter",
    "ProbeActionItem",
    "RootCauseHypothesis",
    "TriageAdapter",
    "__version__",
    "analyze_dsp_spectrum",
    "analyze_uart_telemetry",
    "build_dashboard_dataset",
    "call_baseten_muse_spark",
    "check_biquad_impulse_stability",
    "deterministic_offline_triage",
    "generate_dashboard_html",
    "run_autonomous_loop",
    "run_hardware_copilot",
    "validate_biquad_stability",
    "validate_copilot_diagnosis",
    "validate_evidence_ids",
    "validate_finding_ids",
    "validate_hardware_evaluated",
    "validate_triage_response",
    "write_dashboard",
]
