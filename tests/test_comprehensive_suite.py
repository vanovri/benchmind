"""Comprehensive characterization, boundary, and mocked-HTTP unit tests for BenchMind."""
from __future__ import annotations

import dataclasses
import io
import json
import math
import struct
import threading
import urllib.error
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from benchmind.agent_loop import (
    reconstruct_phase_locked_samples,
    run_autonomous_loop,
)
from benchmind.cli import main as cli_main
from benchmind.copilot import (
    HACKATHON_TEAM_ID,
    HardwareCopilot,
    analyze_dsp_spectrum,
    analyze_uart_telemetry,
    build_root_cause_hypotheses,
    get_fireworks_api_key,
    get_modal_token,
    validate_copilot_diagnosis,
)
from benchmind.dashboard import (
    build_dashboard_dataset,
    generate_dashboard_html,
    write_dashboard,
)
from benchmind.dsp_repair import (
    BiquadDF2T,
    check_biquad_impulse_stability,
    compute_dft_bin_db,
    compute_rms_mav,
    design_butterworth_hpf,
    design_butterworth_lpf,
    design_notch_50hz,
    parse_uart_naive,
    parse_uart_repaired,
)
from benchmind.telemetry import (
    FRAME_MAGIC,
    SAMPLE_RATE_HZ,
    generate_stream,
    pack_frame,
)
from benchmind.triage import (
    BASETEN_MODEL_ID,
    HallucinatedEvidenceError,
    HallucinatedFindingError,
    MuseSparkOpenTriageAdapter,
    TriageValidationError,
    WithheldEvidenceViolation,
    call_baseten_muse_spark,
    get_baseten_api_key,
    is_live_available,
    run_triage,
    triage_telemetry,
    validate_diagnostics,
    validate_evidence_ids,
    validate_finding_ids,
    validate_hardware_evaluated,
    validate_triage_response,
    validate_triage_schema,
)

# ---------------------------------------------------------------------------
# 1. Telemetry & UART Framing Tests
# ---------------------------------------------------------------------------


def test_pack_frame_wraps_sequence_and_computes_crc32() -> None:
    frame = pack_frame(258, 4095)
    assert len(frame) == 9
    assert frame[:2] == FRAME_MAGIC
    seq, adc = struct.unpack("<BH", frame[2:5])
    crc_rx = struct.unpack("<I", frame[5:9])[0]
    assert seq == 2
    assert adc == 4095
    assert crc_rx == (zlib.crc32(frame[2:5]) & 0xFFFFFFFF)


@pytest.mark.parametrize("bad_val", [True, False, 1.5, "10", None])
def test_pack_frame_rejects_non_integer_inputs(bad_val: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        pack_frame(bad_val, 100)
    with pytest.raises((ValueError, TypeError)):
        pack_frame(1, bad_val)


def test_generate_stream_clamps_adc_rails_at_0_and_4095() -> None:
    high_stream = generate_stream(duration_s=0.05, dc_offset_mv=5000.0, inject_bad_crc_at=())
    low_stream = generate_stream(duration_s=0.05, dc_offset_mv=-5000.0, inject_bad_crc_at=())
    assert all(code == 4095 for code in high_stream.adc_counts)
    assert all(code == 0 for code in low_stream.adc_counts)


def test_generate_stream_deduplicates_and_bounds_fault_indices() -> None:
    # Duration 0.05s => n = 200 samples (valid indices 0..199)
    stream = generate_stream(
        duration_s=0.05,
        inject_bad_crc_at=(-5, 10, 10, 42, 200, 9999),
    )
    assert stream.injected_faults["total_frames_sent"] == 200
    assert stream.injected_faults["corrupted_crc_frames"] == 2
    decoded, rejected = parse_uart_repaired(stream.uart_chunks)
    assert rejected == 2
    assert len(decoded) == 198


@pytest.mark.parametrize(
    "bad_pattern",
    [
        (),
        (0,),
        (5, 0, 3),
        (-3,),
        (True, 5),
        (False,),
        (3.5, 7),
        ("4",),
    ],
)
def test_generate_stream_rejects_invalid_chunk_patterns_non_hanging(bad_pattern: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        generate_stream(duration_s=0.01, chunk_pattern=bad_pattern)


@pytest.mark.parametrize("bad_duration", [0.0, -0.5, True, False, float("nan"), float("inf"), -float("inf")])
def test_generate_stream_rejects_invalid_duration(bad_duration: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        generate_stream(duration_s=bad_duration)


@pytest.mark.parametrize("bad_mv", [True, False, float("nan"), float("inf"), -float("inf")])
def test_generate_stream_rejects_non_finite_or_bool_analog_params(bad_mv: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        generate_stream(duration_s=0.01, hum_50hz_mv=bad_mv)
    with pytest.raises((ValueError, TypeError)):
        generate_stream(duration_s=0.01, dc_offset_mv=bad_mv)


@pytest.mark.parametrize("bad_idx", [(True,), (False,), (1.5,), ("17",)])
def test_generate_stream_rejects_non_int_fault_indices(bad_idx: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        generate_stream(duration_s=0.01, inject_bad_crc_at=bad_idx)


# ---------------------------------------------------------------------------
# 2. DSP Biquad DF2T & UART Parser Boundary Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("boundary", range(1, 18))
def test_parse_uart_repaired_every_two_chunk_split_position(boundary: int) -> None:
    raw = pack_frame(255, 0x55AA) + pack_frame(0, 4095)
    decoded, rejected = parse_uart_repaired([b"noise" + raw[:boundary], raw[boundary:] + b"\xaa\x55\x01"])
    assert decoded == [(255, 0x55AA), (0, 4095)]
    assert rejected == 0


def test_parse_uart_repaired_retains_trailing_aa_and_clears_garbage() -> None:
    frame = pack_frame(7, 2048)
    # Chunk 1 >= 9 bytes ending in 0xAA (potential sync start), Chunk 2 completes frame
    chunks_aa = [b"\x01\x02\x03\x04\x05\x06\x07\x08\xAA", frame[1:]]
    decoded_aa, rejected_aa = parse_uart_repaired(chunks_aa)
    assert decoded_aa == [(7, 2048)]
    assert rejected_aa == 0

    # Chunk 1 >= 9 bytes of pure non-0xAA garbage, Chunk 2 has full valid frame
    chunks_garbage = [b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0A", frame]
    decoded_g, rejected_g = parse_uart_repaired(chunks_garbage)
    assert decoded_g == [(7, 2048)]
    assert rejected_g == 0


def test_parse_uart_naive_handles_valid_corrupt_and_short_chunks() -> None:
    good = pack_frame(3, 1024)
    bad_crc = bytearray(good)
    bad_crc[-1] ^= 0xFF
    decoded, rejected = parse_uart_naive([good, bytes(bad_crc), b"\xAA\x55", b""])
    assert decoded == [(3, 1024)]
    assert rejected == 3


def test_biquad_real_and_complex_poles_and_zero_denominator() -> None:
    # Marginally unstable real pole on unit circle: z^2 - 1.2z + 0.2 = (z - 1.0)(z - 0.2)
    unit_circle_pole_bq = BiquadDF2T(b0=1.0, b1=0.0, b2=0.0, a1=-1.2, a2=0.2)
    assert unit_circle_pole_bq.is_stable() is False
    assert unit_circle_pole_bq.pole_radius() == pytest.approx(1.0)

    # Strictly stable real poles: z^2 - 0.9z + 0.18 = (z - 0.6)(z - 0.3) => max pole radius = 0.6
    exact_real_bq = BiquadDF2T(b0=1.0, b1=0.0, b2=0.0, a1=-0.9, a2=0.18)
    assert exact_real_bq.is_stable() is True
    assert exact_real_bq.pole_radius() == pytest.approx(0.6)

    # Zero denominator at DC (freq=0 => z^-1 = 1, 1 + a1 + a2 = 0 for a1=-2, a2=1)
    zero_den_bq = BiquadDF2T(b0=1.0, b1=0.0, b2=0.0, a1=-2.0, a2=1.0)
    assert zero_den_bq.frequency_response_db(0.0, fs=SAMPLE_RATE_HZ) == -120.0
    with pytest.raises(ValueError):
        exact_real_bq.frequency_response_db(-1.0, fs=SAMPLE_RATE_HZ)
    with pytest.raises(ValueError):
        exact_real_bq.frequency_response_db(50.0, fs=0.0)
    with pytest.raises(ValueError):
        check_biquad_impulse_stability(exact_real_bq, n=0)


@pytest.mark.parametrize(
    "bad_bq",
    [
        BiquadDF2T(1.0, 0.0, 0.0, float("nan"), 0.0),
        BiquadDF2T(1.0, 0.0, 0.0, 0.0, float("nan")),
        BiquadDF2T(float("nan"), 0.0, 0.0, 0.0, 0.0),
        BiquadDF2T(1.0, 0.0, 0.0, float("inf"), 0.0),
        BiquadDF2T(float("inf"), 0.0, 0.0, 0.0, 0.0),
    ],
)
def test_biquad_nan_and_inf_coefficients_reported_unstable(bad_bq: BiquadDF2T) -> None:
    assert bad_bq.is_stable() is False
    assert check_biquad_impulse_stability(bad_bq, n=20) is False
    with pytest.raises(ValueError):
        bad_bq.validate_stability()


def test_check_biquad_impulse_stability_diverging_filter() -> None:
    diverging = BiquadDF2T(b0=1.0, b1=0.0, b2=0.0, a1=-2.2, a2=1.2)
    assert check_biquad_impulse_stability(diverging, n=200) is False


@pytest.mark.parametrize("bad_fc", [0.0, -10.0, 2000.0, 2500.0, float("nan"), True])
def test_filter_design_functions_reject_invalid_cutoffs(bad_fc: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        design_butterworth_hpf(fc=bad_fc, fs=4000.0)
    with pytest.raises((ValueError, TypeError)):
        design_butterworth_lpf(fc=bad_fc, fs=4000.0)
    with pytest.raises((ValueError, TypeError)):
        design_notch_50hz(f0=bad_fc, q=12.0, fs=4000.0)


@pytest.mark.parametrize("bad_q", [0.0, -5.0, float("nan"), float("inf"), True])
def test_notch_design_rejects_invalid_q_factor(bad_q: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        design_notch_50hz(f0=50.0, q=bad_q, fs=4000.0)


def test_dft_and_rms_mav_empty_and_known_signals() -> None:
    assert compute_dft_bin_db([], 50.0) == -120.0
    assert compute_rms_mav([]) == (0.0, 0.0)

    # Constant +10.0 mV signal => RMS = 10.0, MAV = 10.0
    assert compute_rms_mav([10.0, -10.0, 10.0, -10.0]) == (10.0, 10.0)

    # Pure 50 Hz 100 mV amplitude sine over 400 samples @ 4 kHz => mag ~ 100 => ~40 dB
    sine_50 = [100.0 * math.sin(2.0 * math.pi * 50.0 * i / SAMPLE_RATE_HZ) for i in range(400)]
    assert compute_dft_bin_db(sine_50, 50.0, SAMPLE_RATE_HZ) == pytest.approx(40.0, abs=0.05)


# ---------------------------------------------------------------------------
# 3. Agent Loop & Phase-Locked Clock Reconstruction Tests
# ---------------------------------------------------------------------------


def test_reconstruct_phase_locked_samples_modulo_wrap_and_long_gap() -> None:
    assert reconstruct_phase_locked_samples([]) == ([], 0)

    # Sequence wrap 254 -> 1 (missing 255, 0 => 2 held samples)
    samples, gaps = reconstruct_phase_locked_samples([(254, 0), (1, 4095)])
    assert samples == [-1650.0, -1650.0, -1650.0, 1650.0]
    assert gaps == 2

    # Boundary delta == 4 holds 3 samples; delta == 5 and duplicate delta == 0 do not hold
    samples2, gaps2 = reconstruct_phase_locked_samples([(10, 2048), (14, 2048), (19, 2048), (19, 2048)])
    assert gaps2 == 3
    assert len(samples2) == 4 + 3


def test_autonomous_loop_recovers_if_triage_adapter_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise TriageValidationError("Simulated live schema violation")

    monkeypatch.setattr(MuseSparkOpenTriageAdapter, "triage", _boom)
    report = run_autonomous_loop()
    assert report.sandbox_gate_passed is True
    assert report.triage is not None
    assert report.triage["offline"] is True
    assert report.triage["hardwareEvaluated"] is False


# ---------------------------------------------------------------------------
# 4. Triage Adapter Validation, Key Precedence & Local HTTP Transport Tests
# ---------------------------------------------------------------------------


def test_env_key_resolution_ignores_whitespace_and_checks_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    assert get_baseten_api_key() is None
    assert is_live_available() is False

    monkeypatch.setenv("BASETEN_API_KEY", "   ")
    monkeypatch.setenv("MUSE_SPARK_API_KEY", "  spark-alias-key  ")
    assert get_baseten_api_key() == "spark-alias-key"
    assert is_live_available() is True


def test_explicit_api_key_honored_over_missing_or_different_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_auth_headers: list[str] = []
    valid_doc = {
        "model": BASETEN_MODEL_ID,
        "evidence_ids": ["E1", "E2"],
        "finding_ids": ["F1"],
        "diagnostics": {
            "uart_crc32_validated": True,
            "biquad_df2t_validated": True,
            "uart_recovery_rate_pct": 100.0,
            "hum_50hz_attenuation_db": 25.5,
        },
        "hardwareEvaluated": False,
    }

    class AuthCaptureHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            seen_auth_headers.append(self.headers.get("Authorization", ""))
            body = json.dumps({"choices": [{"message": {"content": json.dumps(valid_doc)}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), AuthCaptureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # No env key set, only explicit adapter api_key
        adapter = MuseSparkOpenTriageAdapter(
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            api_key="explicit-unit-test-token",
        )
        assert adapter.is_live is True
        res = adapter.triage(diagnostics=valid_doc["diagnostics"])
        assert res["mode"] == "live_baseten"
        assert res["offline"] is False
        assert seen_auth_headers == ["Bearer explicit-unit-test-token"]

        # With env key also set, explicit key takes precedence
        monkeypatch.setenv("BASETEN_API_KEY", "env-fallback-token")
        res2 = adapter.triage(diagnostics=valid_doc["diagnostics"])
        assert res2["mode"] == "live_baseten"
        assert seen_auth_headers[-1] == "Bearer explicit-unit-test-token"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize(
    "envelope_kind",
    [
        "fenced_json",
        "reasoning_prose_plus_json",
        "dict_content",
        "top_level_evidence",
        "malformed_json",
        "empty_choices",
        "hallucinated_id",
        "withheld_violation",
    ],
)
def test_call_baseten_muse_spark_envelope_variants_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
    envelope_kind: str,
) -> None:
    base_doc: dict[str, Any] = {
        "evidence_ids": ["E1", "E3"],
        "finding_ids": ["F1", "F3"],
        "diagnostics": {
            "uart_crc32_validated": True,
            "biquad_df2t_validated": True,
            "uart_recovery_rate_pct": 100.0,
            "hum_50hz_attenuation_db": 25.5,
        },
        "hardware_evaluated": False,
    }
    if envelope_kind == "hallucinated_id":
        base_doc["evidence_ids"] = ["E1", "E99"]
    elif envelope_kind == "withheld_violation":
        base_doc["evidence_ids"] = ["E1", "E4"]

    if envelope_kind == "fenced_json":
        wire_obj: Any = {"choices": [{"message": {"content": f"```json\n{json.dumps(base_doc)}\n```"}}]}
    elif envelope_kind == "reasoning_prose_plus_json":
        wire_obj = {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "reasoning_content": f"Analyzing PA0 trace... {json.dumps(base_doc)} Done.",
                    }
                }
            ]
        }
    elif envelope_kind == "dict_content":
        wire_obj = {"choices": [{"message": {"content": base_doc}}]}
    elif envelope_kind == "top_level_evidence":
        wire_obj = base_doc
    elif envelope_kind == "malformed_json":
        wire_obj = {"choices": [{"message": {"content": "{broken json"}}]}
    else:  # empty_choices
        wire_obj = {"choices": []}

    raw_bytes = json.dumps(wire_obj).encode("utf-8")

    class _FakeHTTPResponse(io.BytesIO):
        status = 200

        def __enter__(self) -> _FakeHTTPResponse:
            return self

        def __exit__(self, *_exc: object) -> None:
            self.close()

    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_kw: _FakeHTTPResponse(raw_bytes))

    result = call_baseten_muse_spark(
        messages=[{"role": "user", "content": "Diagnose PA0"}],
        available_evidence_ids=["E1", "E2", "E3", "E5", "E6"],
        available_finding_ids=["F1", "F2", "F3", "F5"],
        withheld_evidence="E4",
        diagnostics=base_doc["diagnostics"],
        api_key="mock-token",
    )

    expect_live = envelope_kind in {"fenced_json", "reasoning_prose_plus_json", "dict_content", "top_level_evidence"}
    assert result["offline"] is (not expect_live)
    assert result["mode"] == ("live_baseten" if expect_live else "offline_deterministic_fallback")
    assert result["hardwareEvaluated"] is False
    assert "E4" not in result["evidence_ids"]
    assert "E99" not in result["evidence_ids"]


@pytest.mark.parametrize(
    "bad_metric",
    [True, False, float("nan"), float("inf"), -float("inf"), "99.5", None],
)
def test_validate_triage_response_rejects_bool_and_non_finite_numeric_metrics(bad_metric: Any) -> None:
    for metric_key in ("uart_recovery_rate_pct", "hum_50hz_attenuation_db"):
        payload = {
            "model": BASETEN_MODEL_ID,
            "evidence_ids": ["E1"],
            "finding_ids": ["F1"],
            "diagnostics": {
                "uart_crc32_validated": True,
                "biquad_df2t_validated": True,
                metric_key: bad_metric,
            },
            "hardwareEvaluated": False,
        }
        with pytest.raises(TriageValidationError):
            validate_triage_response(payload)


def test_validate_triage_response_recovery_bounds_and_negative_attenuation() -> None:
    # Negative finite attenuation is physically possible (amplification) and valid
    neg_atten_payload = {
        "model": BASETEN_MODEL_ID,
        "evidence_ids": ["E1"],
        "finding_ids": ["F1"],
        "diagnostics": {
            "uart_crc32_validated": True,
            "biquad_df2t_validated": True,
            "uart_recovery_rate_pct": 0,
            "hum_50hz_attenuation_db": -3.5,
        },
        "hardwareEvaluated": False,
    }
    assert validate_triage_response(neg_atten_payload) is neg_atten_payload

    # Recovery percentage outside 0..100 is invalid
    for out_of_bounds_pct in (-0.1, 100.1):
        bad_pct = json.loads(json.dumps(neg_atten_payload))
        bad_pct["diagnostics"]["uart_recovery_rate_pct"] = out_of_bounds_pct
        with pytest.raises(TriageValidationError):
            validate_triage_response(bad_pct)


def test_triage_schema_edge_branches_and_convenience_wrappers() -> None:
    with pytest.raises(TriageValidationError):
        validate_triage_schema("not-a-dict")  # type: ignore[arg-type]
    with pytest.raises(TriageValidationError):
        validate_diagnostics("not-a-dict")  # type: ignore[arg-type]
    with pytest.raises(TriageValidationError):
        validate_diagnostics({"biquad_df2t_validated": True})
    with pytest.raises(TriageValidationError):
        validate_diagnostics({"uart_crc32_validated": True})
    with pytest.raises(TriageValidationError):
        validate_hardware_evaluated(0)
    with pytest.raises(TriageValidationError):
        validate_hardware_evaluated(1)

    with pytest.raises(HallucinatedEvidenceError):
        validate_evidence_ids(["E1", "E5"], available=["E1", "E2"])
    with pytest.raises(HallucinatedFindingError):
        validate_finding_ids(["F1", "F4"], available=["F1", "F2"])
    with pytest.raises(WithheldEvidenceViolation):
        validate_evidence_ids(["E1", "E4"], withheld="E4")

    adapter = MuseSparkOpenTriageAdapter()
    off = adapter.offline_triage(diagnostics={"uart_crc32_validated": True, "biquad_df2t_validated": True})
    assert adapter.validate(off) == off
    res = run_triage({"uart_crc32_validated": True, "biquad_df2t_validated": True}, withheld_evidence="E4")
    assert "E4" not in res["evidence_ids"]
    res2 = triage_telemetry({"uart_crc32_validated": True, "biquad_df2t_validated": True})
    assert res2["hardwareEvaluated"] is False


# ---------------------------------------------------------------------------
# 5. Copilot Live Ping Mocking, Degraded Branches & Validation Tests
# ---------------------------------------------------------------------------


def test_copilot_env_helpers_and_mocked_live_sponsor_ping(monkeypatch: pytest.MonkeyPatch) -> None:
    assert get_fireworks_api_key() is None
    assert get_modal_token() is None

    monkeypatch.setenv("FIREWORKS_KEY", "  fw-test-key  ")
    monkeypatch.setenv("MODAL_TOKEN_ID", "  modal-test-id  ")
    assert get_fireworks_api_key() == "fw-test-key"
    assert get_modal_token() == "modal-test-id"

    captured_urls: list[str] = []

    class _MockOKResponse(io.BytesIO):
        status = 200

        def __enter__(self) -> _MockOKResponse:
            return self

        def __exit__(self, *_exc: object) -> None:
            self.close()

    def _fake_urlopen(req: Any, **_kw: Any) -> _MockOKResponse:
        captured_urls.append(req.full_url)
        return _MockOKResponse(b'{"status":"ok"}')

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    copilot = HardwareCopilot(allow_live_network=True)
    assert copilot.is_live_configured is True
    diag = copilot.diagnose()
    assert diag.mode == "live_sponsor_stack"
    assert diag.offline is False
    assert any("fireworks.ai" in u for u in captured_urls)

    # Now simulate network failure -> deterministic fallback
    def _failing_urlopen(*_a: Any, **_kw: Any) -> Any:
        raise TimeoutError("simulated timeout")

    monkeypatch.setattr(urllib.request, "urlopen", _failing_urlopen)
    diag_fallback = copilot.diagnose()
    assert diag_fallback.mode == "offline_deterministic_fallback"
    assert diag_fallback.offline is True


def test_copilot_low_severity_branches_and_validation_errors() -> None:
    # Unfragmented clean stream (9-byte chunks, 0 hum, 0 DC offset, 0 CRC errors)
    clean_stream = generate_stream(
        duration_s=0.2,
        hum_50hz_mv=0.0,
        dc_offset_mv=0.0,
        inject_bad_crc_at=(),
        chunk_pattern=(9,),
    )
    uart_m = analyze_uart_telemetry(stream=clean_stream)
    dsp_m = analyze_dsp_spectrum(stream=clean_stream)
    hyps = build_root_cause_hypotheses(uart_m, dsp_m)
    by_id = {h.hypothesis_id: h for h in hyps}
    assert by_id["RC-1"].severity == "LOW"
    assert by_id["RC-2"].severity == "LOW"
    assert by_id["RC-3"].severity == "LOW"

    base_diag = HardwareCopilot().diagnose(stream=clean_stream).to_dict()
    assert validate_copilot_diagnosis(base_diag) is base_diag

    with pytest.raises((ValueError, TypeError)):
        validate_copilot_diagnosis("not-a-dict")  # type: ignore[arg-type]

    bad_team = json.loads(json.dumps(base_diag))
    bad_team["team_id"] = "wrong-team"
    with pytest.raises(ValueError):
        validate_copilot_diagnosis(bad_team)

    bad_hyps = json.loads(json.dumps(base_diag))
    bad_hyps["root_cause_hypotheses"] = bad_hyps["root_cause_hypotheses"][:2]
    with pytest.raises(ValueError):
        validate_copilot_diagnosis(bad_hyps)

    for bad_score in (-1.0, 10.5, True, False, float("nan"), float("inf")):
        bad_sc = json.loads(json.dumps(base_diag))
        bad_sc["root_cause_hypotheses"][0]["severity_score"] = bad_score
        with pytest.raises(ValueError):
            validate_copilot_diagnosis(bad_sc)

    bad_chk = json.loads(json.dumps(base_diag))
    bad_chk["probe_checklist"] = bad_chk["probe_checklist"][:2]
    with pytest.raises(ValueError):
        validate_copilot_diagnosis(bad_chk)

    bad_pillar = json.loads(json.dumps(base_diag))
    bad_pillar["sponsor_stack_plan"]["pillars"].pop("modal")
    with pytest.raises(ValueError):
        validate_copilot_diagnosis(bad_pillar)


# ---------------------------------------------------------------------------
# 6. Dashboard HTML Escaping & CLI Exit Status Tests
# ---------------------------------------------------------------------------


def test_dashboard_html_escapes_untrusted_text_and_script_breakout(tmp_path: Path) -> None:
    dataset = build_dashboard_dataset()
    dataset["pcb_target"] = "<img src=x onerror=alert(1)>"
    dataset["copilot"]["executive_summary"] = "Danger </script><script>evil()</script> & <bold>"

    html_doc = generate_dashboard_html(dataset)
    # Raw unescaped tags must never appear in HTML body or break out of <script>
    assert "<img src=x onerror=alert(1)>" not in html_doc
    assert "</script><script>evil()" not in html_doc
    assert "&lt;img src=x onerror=alert(1)&gt;" in html_doc

    out = write_dashboard(tmp_path / "nested" / "bench.html")
    assert out.exists()


def test_cli_stdout_and_nonzero_exit_when_sandbox_gate_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Copilot-only without --output prints valid JSON and returns 0
    rc_cp = cli_main(["--copilot-only"])
    assert rc_cp == 0
    cp_stdout = json.loads(capsys.readouterr().out)
    assert cp_stdout["team_id"] == HACKATHON_TEAM_ID

    # Nested output directory created automatically and failed gate returns exit code 1
    real_report = run_autonomous_loop()
    failed_report = dataclasses.replace(real_report, sandbox_gate_passed=False)
    monkeypatch.setattr("benchmind.cli.run_autonomous_loop", lambda: failed_report)

    nested_out = tmp_path / "sub" / "dir" / "failed_report.json"
    rc_fail = cli_main(["--output", str(nested_out)])
    assert rc_fail == 1
    assert nested_out.exists()
    parsed_fail = json.loads(nested_out.read_text(encoding="utf-8"))
    assert parsed_fail["sandbox_gate_passed"] is False
    _ = capsys.readouterr()
