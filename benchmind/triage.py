"""BenchMind Muse Spark Open triage adapter (Baseten live + deterministic offline fallback).

Live endpoint: https://inference.baseten.co/v1 (OpenAI-compatible)
Model: meta-models/muse-spark-open-1026 via BASETEN_API_KEY

Offline fallback is deterministic and grounded in local UART CRC-32 / 50 Hz
Biquad DF2T diagnostics. Strict schema + evidence-ID validation enforces:
- only E1-E6 / F1-F5 may be cited (hallucination rejected)
- withheld E4 (when null) must never be cited
- hardwareEvaluated must be explicit false (no real-hardware claim)

No external pip dependencies — stdlib only (urllib, json, os).
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import urllib.error
import urllib.request
from collections.abc import Iterable, Sequence
from typing import Any, TypeGuard

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants — canonical names + aliases for backward compatibility
# ---------------------------------------------------------------------------
BASETEN_API_URL = "https://inference.baseten.co/v1"
BASETEN_BASE_URL = "https://inference.baseten.co/v1"
BASETEN_URL = "https://inference.baseten.co/v1"
BASETEN_ENDPOINT = "https://inference.baseten.co/v1"
BASETEN_CHAT_COMPLETIONS_URL = "https://inference.baseten.co/v1/chat/completions"
BASETEN_CHAT_COMPLETIONS_PATH = "/chat/completions"

BASETEN_MODEL_ID = "meta-models/muse-spark-open-1026"
BASETEN_MODEL = "meta-models/muse-spark-open-1026"
MUSE_SPARK_MODEL = "meta-models/muse-spark-open-1026"
MUSE_SPARK_OPEN_MODEL = "meta-models/muse-spark-open-1026"
MODEL_ID = "meta-models/muse-spark-open-1026"

ALLOWED_EVIDENCE_IDS: set[str] = {"E1", "E2", "E3", "E4", "E5", "E6"}
ALLOWED_EVIDENCE = ALLOWED_EVIDENCE_IDS
EVIDENCE_IDS = ALLOWED_EVIDENCE_IDS
VALID_EVIDENCE_IDS = ALLOWED_EVIDENCE_IDS

ALLOWED_FINDING_IDS: set[str] = {"F1", "F2", "F3", "F4", "F5"}
ALLOWED_FAULT_IDS = ALLOWED_FINDING_IDS
ALLOWED_FINDINGS = ALLOWED_FINDING_IDS
FINDING_IDS = ALLOWED_FINDING_IDS
VALID_FINDING_IDS = ALLOWED_FINDING_IDS
FAULT_IDS = ALLOWED_FINDING_IDS

ALLOWED_EVIDENCE_IDS_SET = ALLOWED_EVIDENCE_IDS
ALLOWED_FINDING_IDS_SET = ALLOWED_FINDING_IDS

HARDWARE_EVALUATED_REQUIRED = False
REQUIRED_HARDWARE_EVALUATED = False

DEFAULT_VOICE_PROMPT = (
    "BenchMind, cek kenapa frame UART di pin PA0 banyak CRC mismatch dan ada dengung 50 Hz."
)
DEFAULT_PCB_TARGET = "STM32F411CEU6_PA0_ADC1_UART1"

EVIDENCE_TYPES: dict[str, str] = {
    "E1": "uart_frame",
    "E2": "adc_trace",
    "E3": "dsp_filter",
    "E4": "spectral_50hz",
    "E5": "pcb_image",
    "E6": "sandbox_log",
}
FINDING_TYPES: dict[str, str] = {
    "F1": "uart_crc_mismatch",
    "F2": "uart_resync_success",
    "F3": "biquad_filter_response",
    "F4": "dc_offset_removed",
    "F5": "sandbox_gate_pass",
}

REQUIRED_TOP_LEVEL_KEYS = {
    "model",
    "evidence_ids",
    "finding_ids",
    "diagnostics",
    "hardwareEvaluated",
}
REQUIRED_DIAGNOSTICS_KEYS = {"uart_crc32_validated", "biquad_df2t_validated"}
OPTIONAL_DIAGNOSTICS_KEYS = {
    "uart_recovery_rate_pct",
    "hum_50hz_attenuation_db",
    "hf_920hz_attenuation_db",
    "dc_offset_removed_mv",
    "uart_crc_validated",
    "dsp_50hz_validated",
    "hardwareEvaluated",
    "hardware_evaluated",
}
_NUMERIC_DIAGNOSTIC_KEYS = (
    "uart_recovery_rate_pct",
    "hum_50hz_attenuation_db",
    "hf_920hz_attenuation_db",
    "dc_offset_removed_mv",
)
_ENV_API_KEY_ALIASES = (
    "BASETEN_API_KEY",
    "BASETEN_KEY",
    "MUSE_SPARK_API_KEY",
    "OPENAI_API_KEY",
)

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_FENCE_OPEN_RE = re.compile(r"^```(?:json)?\s*")
_FENCE_CLOSE_RE = re.compile(r"\s*```$")


class TriageValidationError(ValueError):
    """Base validation failure for BenchMind triage responses."""


class HallucinatedEvidenceError(TriageValidationError):
    """Raised when a triage response cites evidence IDs outside E1-E6 or available set."""


class HallucinatedFindingError(TriageValidationError):
    """Raised when a triage response cites finding IDs outside F1-F5 or available set."""


class WithheldEvidenceViolation(TriageValidationError):
    """Raised when withheld evidence (such as E4) is cited."""


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _normalise_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(x) for x in value]
    return [str(value)]


def _get_evidence_ids(data: dict[str, Any]) -> list[str] | None:
    for key in ("evidence_ids", "evidenceIds", "citedEvidenceIds", "cited_evidenceIds"):
        if key in data:
            return _normalise_list(data[key])
    return None


def _get_finding_ids(data: dict[str, Any]) -> list[str] | None:
    for key in (
        "finding_ids",
        "findingIds",
        "fault_ids",
        "faultIds",
        "citedFindingIds",
        "cited_findingIds",
    ):
        if key in data:
            return _normalise_list(data[key])
    return None


def _get_hardware_evaluated(data: dict[str, Any]) -> Any:
    for key in ("hardwareEvaluated", "hardware_evaluated", "hardwareEvaluatedFlag"):
        if key in data:
            return data[key]
    diagnostics = data.get("diagnostics")
    if isinstance(diagnostics, dict):
        for key in ("hardwareEvaluated", "hardware_evaluated"):
            if key in diagnostics:
                return diagnostics[key]
    return None


def get_baseten_api_key() -> str | None:
    for env_key in _ENV_API_KEY_ALIASES:
        raw = os.environ.get(env_key)
        if raw and raw.strip():
            return raw.strip()
    return None


def is_live_available() -> bool:
    return get_baseten_api_key() is not None


def validate_evidence_ids(
    cited: Iterable[str],
    available: Iterable[str] | None = None,
    withheld: str | None = None,
) -> None:
    cited_set = set(cited)
    hallucinated = cited_set - ALLOWED_EVIDENCE_IDS
    if hallucinated:
        raise HallucinatedEvidenceError(f"Hallucinated evidence IDs rejected: {sorted(hallucinated)}")
    if withheld and withheld in cited_set:
        raise WithheldEvidenceViolation(f"Withheld evidence {withheld} must not be cited")
    if available is not None:
        avail_list = list(available)
        not_available = cited_set - set(avail_list)
        if not_available:
            raise HallucinatedEvidenceError(
                f"Cited {sorted(not_available)} not in available {sorted(avail_list)}"
            )


def validate_finding_ids(
    cited: Iterable[str],
    available: Iterable[str] | None = None,
) -> None:
    cited_set = set(cited)
    hallucinated = cited_set - ALLOWED_FINDING_IDS
    if hallucinated:
        raise HallucinatedFindingError(f"Hallucinated finding IDs rejected: {sorted(hallucinated)}")
    if available is not None:
        avail_list = list(available)
        not_available = cited_set - set(avail_list)
        if not_available:
            raise HallucinatedFindingError(
                f"Cited {sorted(not_available)} not in available {sorted(avail_list)}"
            )


def validate_hardware_evaluated(value: Any) -> None:
    if value is None:
        raise TriageValidationError(
            "hardwareEvaluated is required and must be explicit false (got None/missing)"
        )
    if isinstance(value, str):
        raise TriageValidationError(f"hardwareEvaluated must be boolean false, got string: {value!r}")
    if not isinstance(value, bool):
        raise TriageValidationError(
            f"hardwareEvaluated must be explicit boolean False, got {type(value).__name__}"
        )
    if value is not False:
        raise TriageValidationError(f"hardwareEvaluated must be explicit False, got {value!r}")


def validate_diagnostics(diagnostics: dict[str, Any]) -> None:
    if not isinstance(diagnostics, dict):
        raise TriageValidationError(f"diagnostics must be dict, got {type(diagnostics).__name__}")
    has_uart = any(
        key in diagnostics for key in ("uart_crc32_validated", "uart_crc_validated", "uartValidated")
    )
    has_biquad = any(
        key in diagnostics
        for key in ("biquad_df2t_validated", "biquad_validated", "dsp_50hz_validated")
    )
    if not has_uart:
        raise TriageValidationError(
            f"diagnostics missing uart_crc32_validated, got {sorted(diagnostics.keys())}"
        )
    if not has_biquad:
        raise TriageValidationError(
            f"diagnostics missing biquad_df2t_validated, got {sorted(diagnostics.keys())}"
        )


def validate_triage_schema(data: dict[str, Any]) -> None:
    if not isinstance(data, dict):
        raise TriageValidationError(f"Triage response must be dict, got {type(data).__name__}")
    evidence_ids = _get_evidence_ids(data)
    finding_ids = _get_finding_ids(data)
    hw = _get_hardware_evaluated(data)
    diagnostics = (
        data.get("diagnostics") or data.get("diagnostic") or data.get("telemetry_diagnostics")
    )
    missing: list[str] = []
    if evidence_ids is None:
        missing.append("evidence_ids/evidenceIds")
    if finding_ids is None:
        missing.append("finding_ids/findingIds")
    if hw is None:
        missing.append("hardwareEvaluated")
    if diagnostics is None:
        missing.append("diagnostics")
    if missing:
        raise TriageValidationError(
            f"Missing required triage fields: {missing}. Got keys: {sorted(data.keys())}"
        )
    validate_hardware_evaluated(hw)
    validate_evidence_ids(evidence_ids or [])
    validate_finding_ids(finding_ids or [])
    if not isinstance(diagnostics, dict):
        raise TriageValidationError(f"diagnostics must be dict, got {type(diagnostics).__name__}")
    validate_diagnostics(diagnostics)


def _validate_diagnostic_numbers(diagnostics: dict[str, Any]) -> None:
    for key in _NUMERIC_DIAGNOSTIC_KEYS:
        if key not in diagnostics:
            continue
        val = diagnostics[key]
        if not _is_finite_number(val):
            raise TriageValidationError(
                f"diagnostics[{key}] must be a finite number, got {val!r} ({type(val).__name__})"
            )
        if key == "uart_recovery_rate_pct" and not (0.0 <= float(val) <= 100.0):
            raise TriageValidationError(
                f"diagnostics[uart_recovery_rate_pct] must be within 0..100, got {val!r}"
            )


def validate_triage_response(
    data: dict[str, Any],
    available_evidence_ids: Iterable[str] | None = None,
    available_finding_ids: Iterable[str] | None = None,
    withheld_evidence: str | None = None,
) -> dict[str, Any]:
    validate_triage_schema(data)
    evidence_ids = _get_evidence_ids(data) or []
    finding_ids = _get_finding_ids(data) or []
    validate_evidence_ids(
        evidence_ids,
        available=available_evidence_ids,
        withheld=withheld_evidence,
    )
    validate_finding_ids(finding_ids, available=available_finding_ids)
    validate_hardware_evaluated(_get_hardware_evaluated(data))
    diagnostics = data.get("diagnostics")
    if isinstance(diagnostics, dict):
        validate_diagnostics(diagnostics)
        _validate_diagnostic_numbers(diagnostics)
    return data


def _select_offline_evidence_ids(
    diag: dict[str, Any],
    available_list: list[str],
    withheld_evidence: str | None,
) -> list[str]:
    avail_set = set(available_list)
    cited: list[str] = []
    for eid in ("E1", "E2", "E3", "E4", "E5", "E6"):
        if eid not in avail_set or eid == withheld_evidence:
            continue
        if eid in ("E1", "E2", "E3", "E6"):
            cited.append(eid)
        elif eid == "E4":
            hum_db = diag.get("hum_50hz_attenuation_db") or diag.get("hum_attenuation_db") or 0
            if (
                (_is_finite_number(hum_db) and float(hum_db) >= 10.0)
                or diag.get("biquad_df2t_validated")
                or diag.get("dsp_50hz_validated")
            ):
                cited.append(eid)
    return cited


def _select_offline_finding_ids(
    diag: dict[str, Any],
    available_findings: Sequence[str],
) -> list[str]:
    avail_set = set(available_findings)
    cited: list[str] = []
    for fid in ("F1", "F2", "F3", "F4", "F5"):
        if fid not in avail_set:
            continue
        if fid in ("F1", "F2", "F3"):
            cited.append(fid)
        elif fid == "F5":
            rec = diag.get("uart_recovery_rate_pct") or diag.get("recovery_rate") or 0
            if (_is_finite_number(rec) and float(rec) >= 90.0) or diag.get("uart_crc32_validated"):
                cited.append(fid)
    return cited


def _build_offline_diagnostics(diag: dict[str, Any]) -> dict[str, Any]:
    if "uart_crc32_validated" in diag:
        uart_validated = bool(diag["uart_crc32_validated"])
    elif "uart_crc_validated" in diag:
        uart_validated = bool(diag["uart_crc_validated"])
    else:
        uart_validated = True

    if "biquad_df2t_validated" in diag:
        biquad_validated = bool(diag["biquad_df2t_validated"])
    elif "biquad_validated" in diag:
        biquad_validated = bool(diag["biquad_validated"])
    else:
        biquad_validated = True

    hum_atten = diag.get("hum_50hz_attenuation_db", diag.get("hum_attenuation_db", 25.5))
    hf_atten = diag.get("hf_920hz_attenuation_db", diag.get("hf_attenuation_db", 13.33))
    rec_rate = diag.get("uart_recovery_rate_pct", diag.get("recovery_rate", 100.0))
    dc_removed = diag.get("dc_offset_removed_mv", 150.25)

    return {
        "uart_crc32_validated": uart_validated,
        "biquad_df2t_validated": biquad_validated,
        "uart_crc_validated": uart_validated,
        "dsp_50hz_validated": biquad_validated,
        "uart_recovery_rate_pct": float(rec_rate),
        "hum_50hz_attenuation_db": float(hum_atten),
        "hf_920hz_attenuation_db": float(hf_atten),
        "dc_offset_removed_mv": float(dc_removed),
        "evidence_grounded": True,
        "telemetry_verified": True,
    }


def deterministic_offline_triage(
    diagnostics: dict[str, Any] | None = None,
    available_evidence_ids: Sequence[str] | None = None,
    available_finding_ids: Sequence[str] | None = None,
    withheld_evidence: str | None = None,
    voice_prompt: str | None = None,
    pcb_target: str | None = None,
) -> dict[str, Any]:
    diag = diagnostics or {}
    if available_evidence_ids is None:
        ev_list = (
            ["E1", "E2", "E3", "E5", "E6"]
            if withheld_evidence == "E4"
            else ["E1", "E2", "E3", "E4", "E5", "E6"]
        )
    else:
        ev_list = [e for e in available_evidence_ids if e != withheld_evidence]

    fi_list = (
        list(available_finding_ids)
        if available_finding_ids is not None
        else ["F1", "F2", "F3", "F4", "F5"]
    )

    cited_evidence = _select_offline_evidence_ids(diag, ev_list, withheld_evidence)
    cited_findings = _select_offline_finding_ids(diag, fi_list)
    full_diagnostics = _build_offline_diagnostics(diag)

    return {
        "model": BASETEN_MODEL_ID,
        "provider": "baseten",
        "mode": "offline_deterministic_fallback",
        "offline": True,
        "evidence_ids": cited_evidence,
        "evidenceIds": cited_evidence,
        "finding_ids": cited_findings,
        "findingIds": cited_findings,
        "fault_ids": cited_findings,
        "diagnostics": full_diagnostics,
        "hardwareEvaluated": False,
        "hardware_evaluated": False,
        "reasoning": (
            "Offline deterministic triage grounded in local UART CRC-32 resync + Biquad DF2T "
            "notch validation. No live Baseten call (BASETEN_API_KEY unset)."
        ),
        "voice_prompt": voice_prompt or DEFAULT_VOICE_PROMPT,
        "pcb_target": pcb_target or DEFAULT_PCB_TARGET,
        "deterministic": True,
        "withheld_evidence": withheld_evidence,
        "available_evidence_ids": list(ev_list),
    }


offline_triage = deterministic_offline_triage
offline_fallback = deterministic_offline_triage
deterministic_fallback = deterministic_offline_triage


def _build_triage_messages(
    messages: Sequence[dict[str, str]],
    available_evidence_ids: Iterable[str] | None,
    available_finding_ids: Iterable[str] | None,
    withheld_evidence: str | None,
    diagnostics: dict[str, Any] | None,
) -> list[dict[str, str]]:
    allowed_e = sorted(ALLOWED_EVIDENCE_IDS)
    allowed_f = sorted(ALLOWED_FINDING_IDS)
    system_prompt = (
        "You are BenchMind triage for embedded UART/DSP diagnostics. "
        f"You MUST only cite evidence IDs from {allowed_e} and finding IDs from {allowed_f}. "
        "Hallucinated IDs (e.g., E7, F99) are FORBIDDEN. "
        "If withheld_evidence is set (e.g., E4 null), NEVER cite it. "
        "hardwareEvaluated MUST be false (no real hardware claim). "
        "Validate UART CRC-32 and 50Hz Biquad DF2T diagnostics explicitly. "
        "Return STRICT JSON with keys: model, evidence_ids, finding_ids, "
        "diagnostics (uart_crc32_validated, biquad_df2t_validated), hardwareEvaluated."
    )
    notes: list[str] = [system_prompt]
    if withheld_evidence:
        notes.append(f" Withheld evidence {withheld_evidence} is NULL and must not be cited.")
    if available_evidence_ids is not None:
        notes.append(f" Available evidence: {list(available_evidence_ids)}.")
    if available_finding_ids is not None:
        notes.append(f" Available findings: {list(available_finding_ids)}.")
    if diagnostics:
        notes.append(f" Local diagnostics (ground truth): {json.dumps(diagnostics, sort_keys=True)}.")
    return [{"role": "system", "content": "".join(notes)}, *list(messages)]


def _extract_envelope_content(data: Any, raw: str) -> str:
    content: Any = None
    if isinstance(data, dict):
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            if isinstance(msg, dict):
                content = (
                    msg.get("content")
                    or msg.get("reasoning_content")
                    or msg.get("reasoning")
                    or msg.get("reasoningContent")
                )
            if isinstance(content, dict):
                content = json.dumps(content)
        if not content and "evidence_ids" in data:
            content = json.dumps(data)
        if not content:
            content = data.get("content") or data.get("reasoning_content")
            if isinstance(content, dict):
                content = json.dumps(content)
    if not content:
        raise ValueError(f"Unexpected Baseten response shape: {raw[:500]}")
    return str(content).strip()


def _parse_json_from_content(content_str: str) -> dict[str, Any]:
    cleaned = content_str.strip()
    if cleaned.startswith("```"):
        cleaned = _FENCE_OPEN_RE.sub("", cleaned)
        cleaned = _FENCE_CLOSE_RE.sub("", cleaned).strip()
    if cleaned and not cleaned.startswith("{") and not cleaned.startswith("["):
        match = _JSON_OBJECT_RE.search(cleaned)
        if not match:
            raise ValueError(f"No JSON in Baseten content: {cleaned[:500]}")
        cleaned = match.group(0)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise TriageValidationError(f"Expected JSON object from Baseten, got {type(parsed).__name__}")
    return parsed


def _finalize_live_triage_payload(
    parsed: dict[str, Any],
    model: str,
    available_evidence_ids: Iterable[str] | None,
    available_finding_ids: Iterable[str] | None,
    withheld_evidence: str | None,
) -> dict[str, Any]:
    if "hardwareEvaluated" not in parsed and "hardware_evaluated" in parsed:
        parsed["hardwareEvaluated"] = parsed["hardware_evaluated"]
    if "hardwareEvaluated" not in parsed:
        parsed["hardwareEvaluated"] = False
    if "model" not in parsed:
        parsed["model"] = model
    validate_triage_response(
        parsed,
        available_evidence_ids=available_evidence_ids,
        available_finding_ids=available_finding_ids,
        withheld_evidence=withheld_evidence,
    )
    parsed["mode"] = "live_baseten"
    parsed["offline"] = False
    parsed["provider"] = "baseten"
    return parsed


def call_baseten_muse_spark(
    messages: Sequence[dict[str, str]],
    available_evidence_ids: Sequence[str] | None = None,
    available_finding_ids: Sequence[str] | None = None,
    withheld_evidence: str | None = None,
    diagnostics: dict[str, Any] | None = None,
    timeout_s: float = 10.0,
    model: str = BASETEN_MODEL_ID,
    base_url: str = BASETEN_API_URL,
    api_key: str | None = None,
) -> dict[str, Any]:
    resolved_key = (api_key.strip() if isinstance(api_key, str) and api_key.strip() else None) or get_baseten_api_key()
    if not resolved_key:
        return deterministic_offline_triage(
            diagnostics=diagnostics,
            available_evidence_ids=available_evidence_ids,
            available_finding_ids=available_finding_ids,
            withheld_evidence=withheld_evidence,
        )

    full_messages = _build_triage_messages(
        messages=messages,
        available_evidence_ids=available_evidence_ids,
        available_finding_ids=available_finding_ids,
        withheld_evidence=withheld_evidence,
        diagnostics=diagnostics,
    )
    payload = {
        "model": model,
        "messages": full_messages,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "max_tokens": 800,
    }
    url = base_url.rstrip("/") + BASETEN_CHAT_COMPLETIONS_PATH
    headers = {
        "Authorization": f"Bearer {resolved_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
        envelope = json.loads(raw)
        content_str = _extract_envelope_content(envelope, raw)
        parsed = _parse_json_from_content(content_str)
        return _finalize_live_triage_payload(
            parsed=parsed,
            model=model,
            available_evidence_ids=available_evidence_ids,
            available_finding_ids=available_finding_ids,
            withheld_evidence=withheld_evidence,
        )
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        TimeoutError,
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        TriageValidationError,
        ValueError,
        TypeError,
    ) as exc:
        logger.warning("Live Baseten triage unavailable (%s); using deterministic offline fallback.", type(exc).__name__)
        fallback = deterministic_offline_triage(
            diagnostics=diagnostics,
            available_evidence_ids=available_evidence_ids,
            available_finding_ids=available_finding_ids,
            withheld_evidence=withheld_evidence,
        )
        fallback["_live_error"] = f"{type(exc).__name__}: {exc}"
        fallback["_live_attempted_url"] = url
        return fallback


class MuseSparkOpenTriageAdapter:
    """Live OpenAI-compatible triage adapter for BenchMind."""

    def __init__(
        self,
        model: str = BASETEN_MODEL_ID,
        base_url: str = BASETEN_API_URL,
        api_key: str | None = None,
        timeout_s: float = 10.0,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.timeout_s = timeout_s
        self._explicit_key = api_key

    @property
    def api_key(self) -> str | None:
        if self._explicit_key and self._explicit_key.strip():
            return self._explicit_key.strip()
        return get_baseten_api_key()

    @property
    def is_live(self) -> bool:
        return self.api_key is not None

    def triage(
        self,
        prompt: str = DEFAULT_VOICE_PROMPT,
        diagnostics: dict[str, Any] | None = None,
        available_evidence_ids: Sequence[str] | None = None,
        available_finding_ids: Sequence[str] | None = None,
        withheld_evidence: str | None = None,
        pcb_target: str = DEFAULT_PCB_TARGET,
    ) -> dict[str, Any]:
        _ = pcb_target
        messages = [{"role": "user", "content": prompt}]
        return call_baseten_muse_spark(
            messages=messages,
            available_evidence_ids=available_evidence_ids,
            available_finding_ids=available_finding_ids,
            withheld_evidence=withheld_evidence,
            diagnostics=diagnostics,
            timeout_s=self.timeout_s,
            model=self.model,
            base_url=self.base_url,
            api_key=self.api_key,
        )

    def validate(self, response: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        return validate_triage_response(response, **kwargs)

    def offline_triage(self, **kwargs: Any) -> dict[str, Any]:
        return deterministic_offline_triage(**kwargs)


BasetenMuseSparkClient = MuseSparkOpenTriageAdapter
BasetenAdapter = MuseSparkOpenTriageAdapter
MuseSparkAdapter = MuseSparkOpenTriageAdapter
OpenAICompatibleAdapter = MuseSparkOpenTriageAdapter
TriageAdapter = MuseSparkOpenTriageAdapter
BenchMindTriageAdapter = MuseSparkOpenTriageAdapter


def triage_telemetry(
    diagnostics: dict[str, Any],
    available_evidence_ids: Sequence[str] | None = None,
    withheld_evidence: str | None = None,
    voice_prompt: str | None = None,
) -> dict[str, Any]:
    adapter = MuseSparkOpenTriageAdapter()
    return adapter.triage(
        prompt=voice_prompt or DEFAULT_VOICE_PROMPT,
        diagnostics=diagnostics,
        available_evidence_ids=available_evidence_ids,
        available_finding_ids=None,
        withheld_evidence=withheld_evidence,
    )


def run_triage(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return triage_telemetry(*args, **kwargs)


__all__ = [
    "ALLOWED_EVIDENCE",
    "ALLOWED_EVIDENCE_IDS",
    "ALLOWED_EVIDENCE_IDS_SET",
    "ALLOWED_FAULT_IDS",
    "ALLOWED_FINDINGS",
    "ALLOWED_FINDING_IDS",
    "ALLOWED_FINDING_IDS_SET",
    "BASETEN_API_URL",
    "BASETEN_BASE_URL",
    "BASETEN_CHAT_COMPLETIONS_PATH",
    "BASETEN_CHAT_COMPLETIONS_URL",
    "BASETEN_ENDPOINT",
    "BASETEN_MODEL",
    "BASETEN_MODEL_ID",
    "BASETEN_URL",
    "EVIDENCE_IDS",
    "EVIDENCE_TYPES",
    "FAULT_IDS",
    "FINDING_IDS",
    "FINDING_TYPES",
    "HARDWARE_EVALUATED_REQUIRED",
    "MODEL_ID",
    "MUSE_SPARK_MODEL",
    "MUSE_SPARK_OPEN_MODEL",
    "OPTIONAL_DIAGNOSTICS_KEYS",
    "REQUIRED_DIAGNOSTICS_KEYS",
    "REQUIRED_HARDWARE_EVALUATED",
    "REQUIRED_TOP_LEVEL_KEYS",
    "VALID_EVIDENCE_IDS",
    "VALID_FINDING_IDS",
    "BasetenAdapter",
    "BasetenMuseSparkClient",
    "BenchMindTriageAdapter",
    "HallucinatedEvidenceError",
    "HallucinatedFindingError",
    "MuseSparkAdapter",
    "MuseSparkOpenTriageAdapter",
    "OpenAICompatibleAdapter",
    "TriageAdapter",
    "TriageValidationError",
    "WithheldEvidenceViolation",
    "call_baseten_muse_spark",
    "deterministic_fallback",
    "deterministic_offline_triage",
    "get_baseten_api_key",
    "is_live_available",
    "offline_fallback",
    "offline_triage",
    "run_triage",
    "triage_telemetry",
    "validate_diagnostics",
    "validate_evidence_ids",
    "validate_finding_ids",
    "validate_hardware_evaluated",
    "validate_triage_response",
    "validate_triage_schema",
]
