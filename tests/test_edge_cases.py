"""Focused edge-case, validation, fallback, export, and CLI subprocess tests."""
from __future__ import annotations

import copy
import io
import json
import os
import runpy
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pytest

import benchmind
from benchmind import baseten_adapter, muse_spark, triage
from benchmind.copilot import (
    CopilotValidationError,
    HardwareCopilot,
    _resolve_sponsor_ping_target,
    analyze_dsp_spectrum,
    analyze_uart_telemetry,
    run_hardware_copilot,
    validate_copilot_diagnosis,
)
from benchmind.dsp_repair import (
    BiquadDF2T,
    DSPValidationError,
    check_biquad_impulse_stability,
    design_butterworth_hpf,
    design_butterworth_lpf,
    design_notch_50hz,
)
from benchmind.telemetry import (
    TelemetryStream,
    TelemetryValidationError,
    generate_stream,
)
from benchmind.triage import (
    BASETEN_MODEL_ID,
    HallucinatedEvidenceError,
    HallucinatedFindingError,
    TriageValidationError,
    call_baseten_muse_spark,
    deterministic_offline_triage,
    is_live_available,
    validate_triage_response,
    validate_triage_schema,
)


def _base_valid_triage_doc() -> dict[str, Any]:
    return {
        "model": BASETEN_MODEL_ID,
        "evidence_ids": ["E1", "E2", "E3"],
        "finding_ids": ["F1", "F2"],
        "diagnostics": {
            "uart_crc32_validated": True,
            "biquad_df2t_validated": True,
            "uart_recovery_rate_pct": 100.0,
            "hum_50hz_attenuation_db": 25.5,
        },
        "hardwareEvaluated": False,
    }


def test_package_and_alias_exports_are_complete_and_identical() -> None:
    """Public re-export modules must stay in exact lockstep with benchmind.triage.__all__."""
    assert benchmind.__version__ == "0.2.0"
    for name in benchmind.__all__:
        assert hasattr(benchmind, name)
    assert set(baseten_adapter.__all__) == set(triage.__all__)
    assert set(muse_spark.__all__) == set(triage.__all__)
    for symbol in triage.__all__:
        assert getattr(baseten_adapter, symbol) is getattr(triage, symbol)
        assert getattr(muse_spark, symbol) is getattr(triage, symbol)


def test_generate_stream_rejects_sub_sample_duration() -> None:
    """Positive duration_s that truncates to zero 4 kHz samples must fail validation."""
    with pytest.raises(TelemetryValidationError, match="at least one sample"):
        generate_stream(duration_s=1e-6)


@pytest.mark.parametrize("bad_fs", [0.0, -4000.0, float("nan"), float("inf"), True])
def test_dsp_design_and_frequency_response_reject_invalid_sample_rate(bad_fs: Any) -> None:
    """Filter designers and frequency_response_db must reject non-positive or non-finite fs."""
    with pytest.raises(DSPValidationError):
        design_butterworth_hpf(fc=20.0, fs=bad_fs)
    with pytest.raises(DSPValidationError):
        design_butterworth_lpf(fc=500.0, fs=bad_fs)
    with pytest.raises(DSPValidationError):
        design_notch_50hz(f0=50.0, q=12.0, fs=bad_fs)

    filt = design_butterworth_hpf()
    with pytest.raises(DSPValidationError):
        filt.frequency_response_db(50.0, fs=bad_fs)


def test_biquad_frequency_response_and_impulse_stability_extreme_cases() -> None:
    """Non-finite coefficients fail frequency response; huge initial impulse fails stability."""
    nan_bq = BiquadDF2T(b0=float("nan"), b1=0.0, b2=0.0, a1=0.0, a2=0.0)
    with pytest.raises(DSPValidationError, match="coefficients must be finite"):
        nan_bq.frequency_response_db(50.0)

    valid_bq = design_butterworth_lpf()
    with pytest.raises(DSPValidationError, match="non-negative"):
        valid_bq.frequency_response_db(-1.0)
    with pytest.raises(DSPValidationError, match="positive integer"):
        check_biquad_impulse_stability(valid_bq, n=0)
    with pytest.raises(DSPValidationError, match="positive integer"):
        check_biquad_impulse_stability(valid_bq, n=True)

    # First impulse output exceeds 1e6 immediately (y = b0 * 1.0)
    exploding_bq = BiquadDF2T(b0=2e6, b1=0.0, b2=0.0, a1=0.0, a2=0.0)
    assert check_biquad_impulse_stability(exploding_bq, n=10) is False


def test_triage_schema_validation_edge_inputs() -> None:
    """Schema validation handles non-dicts, nested hardwareEvaluated, scalar/None IDs, and bad diagnostics."""
    with pytest.raises(TriageValidationError, match="must be dict"):
        validate_triage_schema("not-a-dict")  # type: ignore[arg-type]

    bad_diag_type = _base_valid_triage_doc()
    bad_diag_type["diagnostics"] = ["not-a-dict"]
    with pytest.raises(TriageValidationError, match="diagnostics must be dict"):
        validate_triage_schema(bad_diag_type)

    # Nested hardwareEvaluated inside diagnostics + scalar/None evidence/finding normalization
    nested_hw = {
        "model": BASETEN_MODEL_ID,
        "evidence_ids": "E1",
        "finding_ids": None,
        "diagnostics": {
            "uart_crc32_validated": True,
            "biquad_df2t_validated": True,
            "hardwareEvaluated": False,
        },
    }
    validated = validate_triage_response(nested_hw)
    assert validated is nested_hw

    nested_hw_true = copy.deepcopy(nested_hw)
    nested_hw_true["diagnostics"]["hardwareEvaluated"] = True
    with pytest.raises(TriageValidationError, match="explicit False"):
        validate_triage_response(nested_hw_true)

    bad_scalar_evidence = copy.deepcopy(nested_hw)
    bad_scalar_evidence["evidence_ids"] = "E99"
    with pytest.raises(HallucinatedEvidenceError, match="E99"):
        validate_triage_response(bad_scalar_evidence)

    bad_scalar_finding = copy.deepcopy(nested_hw)
    bad_scalar_finding["finding_ids"] = "F99"
    with pytest.raises(HallucinatedFindingError, match="F99"):
        validate_triage_response(bad_scalar_finding)


def test_triage_is_live_available_and_legacy_offline_diagnostic_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """is_live_available reflects env key state; offline triage accepts legacy diagnostic keys."""
    assert is_live_available() is False
    monkeypatch.setenv("BASETEN_API_KEY", "test-token")
    assert is_live_available() is True

    # Legacy alias keys only (uart_crc_validated / biquad_validated)
    res_alias = deterministic_offline_triage(
        diagnostics={"uart_crc_validated": False, "biquad_validated": False}
    )
    assert res_alias["diagnostics"]["uart_crc32_validated"] is False
    assert res_alias["diagnostics"]["biquad_df2t_validated"] is False

    # Empty diagnostics defaults both flags to True
    res_empty = deterministic_offline_triage(diagnostics={})
    assert res_empty["diagnostics"]["uart_crc32_validated"] is True
    assert res_empty["diagnostics"]["biquad_df2t_validated"] is True


@pytest.mark.parametrize(
    ("wire_obj", "expect_live", "expected_error"),
    [
        # Top-level dict content + snake_case hardware_evaluated + omitted model
        (
            {
                "content": {
                    "evidence_ids": ["E1", "E2"],
                    "finding_ids": ["F1"],
                    "diagnostics": {
                        "uart_crc32_validated": True,
                        "biquad_df2t_validated": True,
                    },
                    "hardware_evaluated": False,
                }
            },
            True,
            None,
        ),
        # Snake-case hardware_evaluated=True must NOT be silently overwritten with False
        (
            {
                "content": {
                    "evidence_ids": ["E1", "E2"],
                    "finding_ids": ["F1"],
                    "diagnostics": {
                        "uart_crc32_validated": True,
                        "biquad_df2t_validated": True,
                    },
                    "hardware_evaluated": True,
                }
            },
            False,
            "TriageValidationError",
        ),
        # Prose with no JSON object -> triggers deterministic offline fallback
        (
            {"choices": [{"message": {"content": "No structured JSON payload here."}}]},
            False,
            "No JSON",
        ),
        # JSON array instead of JSON object -> rejected as TriageValidationError
        (
            {"choices": [{"message": {"content": "[1, 2, 3]"}}]},
            False,
            "Expected JSON object",
        ),
    ],
)
def test_call_baseten_muse_spark_content_extraction_and_normalization(
    monkeypatch: pytest.MonkeyPatch,
    wire_obj: dict[str, Any],
    expect_live: bool,
    expected_error: str | None,
) -> None:
    """Cover top-level dict content, snake_case hardware_evaluated, prose-only, and JSON-array errors."""
    raw_bytes = json.dumps(wire_obj).encode("utf-8")

    class _MockResponse(io.BytesIO):
        status = 200

    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_kw: _MockResponse(raw_bytes))

    result = call_baseten_muse_spark(
        messages=[{"role": "user", "content": "Diagnose PA0"}],
        diagnostics={"uart_crc32_validated": True, "biquad_df2t_validated": True},
        api_key="unit-test-token",
    )
    validate_triage_response(result)
    assert result["hardwareEvaluated"] is False
    if expect_live:
        assert result["mode"] == "live_baseten"
        assert result["offline"] is False
        assert result["model"] == BASETEN_MODEL_ID
    else:
        assert result["mode"] == "offline_deterministic_fallback"
        assert result["offline"] is True
        assert "_live_error" in result
        assert expected_error is not None
        assert expected_error in result["_live_error"]


def test_copilot_baseten_ping_fallback_and_no_key_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When only BASETEN_API_KEY is set, copilot pings Baseten; when no key is set, ping returns False."""
    assert _resolve_sponsor_ping_target() is None
    copilot_no_key = HardwareCopilot(allow_live_network=True)
    assert copilot_no_key._try_live_sponsor_ping(analyze_uart_telemetry(), analyze_dsp_spectrum()) is False

    monkeypatch.setenv("BASETEN_API_KEY", "bt-only-token")
    target = _resolve_sponsor_ping_target()
    assert target is not None
    assert target[0] == "bt-only-token"
    assert "baseten.co" in target[1]

    captured_urls: list[str] = []

    class _OKResp(io.BytesIO):
        status = 200

    def _fake_urlopen(req: Any, **_kw: Any) -> _OKResp:
        captured_urls.append(req.full_url)
        return _OKResp(b'{"status":"ok"}')

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    diag = HardwareCopilot(allow_live_network=True).diagnose()
    assert diag.mode == "live_sponsor_stack"
    assert diag.offline is False
    assert any("baseten.co" in u for u in captured_urls)


def test_copilot_detects_adc_clipping_and_degraded_uart_status() -> None:
    """Clipping rails set adc_clipping_detected=True; dropped valid frames mark UART DEGRADED."""
    clipped_stream = generate_stream(duration_s=0.15, dc_offset_mv=2000.0)
    dsp_metrics = analyze_dsp_spectrum(stream=clipped_stream)
    assert dsp_metrics.adc_clipping_detected is True
    assert dsp_metrics.adc_max_code == 4095

    truncated_stream = TelemetryStream(
        sample_rate_hz=clipped_stream.sample_rate_hz,
        clean_mv=clipped_stream.clean_mv,
        corrupted_mv=clipped_stream.corrupted_mv,
        adc_counts=clipped_stream.adc_counts,
        uart_chunks=clipped_stream.uart_chunks[:10],
        injected_faults=dict(clipped_stream.injected_faults),
    )
    uart_metrics = analyze_uart_telemetry(stream=truncated_stream)
    assert uart_metrics.frame_integrity_status == "DEGRADED"
    assert uart_metrics.valid_frames_recovered < uart_metrics.expected_valid_frames


def test_validate_copilot_diagnosis_rejects_malformed_structures() -> None:
    """validate_copilot_diagnosis enforces type, team_id, score finiteness, hypothesis dict, and pillars."""
    with pytest.raises(CopilotValidationError, match="must be a dict"):
        validate_copilot_diagnosis("bad")  # type: ignore[arg-type]

    base = run_hardware_copilot()

    bad_team = copy.deepcopy(base)
    bad_team["team_id"] = "0000"
    with pytest.raises(CopilotValidationError, match="team_id"):
        validate_copilot_diagnosis(bad_team)

    bad_health = copy.deepcopy(base)
    bad_health["overall_health_score"] = float("nan")
    with pytest.raises(CopilotValidationError, match="overall_health_score"):
        validate_copilot_diagnosis(bad_health)

    bad_max_sev = copy.deepcopy(base)
    bad_max_sev["max_severity_score"] = True
    with pytest.raises(CopilotValidationError, match="max_severity_score"):
        validate_copilot_diagnosis(bad_max_sev)

    bad_hyp_elem = copy.deepcopy(base)
    bad_hyp_elem["root_cause_hypotheses"][0] = "not-a-dict"
    with pytest.raises(CopilotValidationError, match="hypothesis must be a dict"):
        validate_copilot_diagnosis(bad_hyp_elem)

    missing_pillars_obj = copy.deepcopy(base)
    missing_pillars_obj["sponsor_stack_plan"] = {}
    with pytest.raises(CopilotValidationError, match="Missing sponsor_stack_plan pillars"):
        validate_copilot_diagnosis(missing_pillars_obj)

    missing_modal = copy.deepcopy(base)
    del missing_modal["sponsor_stack_plan"]["pillars"]["modal"]
    with pytest.raises(CopilotValidationError, match="Missing sponsor pillar: modal"):
        validate_copilot_diagnosis(missing_modal)


def test_cli_module_execution_end_to_end_and_main_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real `python -m benchmind.cli` execution and __main__ entrypoint guard."""
    repo_root = Path(__file__).resolve().parent.parent
    out_json = tmp_path / "report.json"
    out_html = tmp_path / "index.html"
    monkeypatch.chdir(tmp_path)
    sub_env = os.environ.copy()
    existing_pythonpath = sub_env.get("PYTHONPATH", "")
    sub_env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(repo_root)
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmind.cli",
            "--copilot-only",
            "--output",
            str(out_json),
            "--dashboard",
            str(out_html),
        ],
        cwd=str(repo_root),
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed_stdout = json.loads(proc.stdout)
    parsed_file = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_stdout == parsed_file
    assert parsed_file["hardwareEvaluated"] is False
    assert "BENCHMIND_DATA" in out_html.read_text(encoding="utf-8")

    # Exercise __main__ guard in-process cleanly without double-import RuntimeWarning
    monkeypatch.delitem(sys.modules, "benchmind.cli", raising=False)
    monkeypatch.setattr(sys, "argv", ["benchmind.cli", "--copilot-only"])
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("benchmind.cli", run_name="__main__")
    assert exc_info.value.code == 0
