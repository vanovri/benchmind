# Architecture: benchmind

Reviewed on 2026-11-07 against the local working tree (`C:/Users/ardhy/Projects/benchmind`). `graphify-out/graph.json` provides the local AST symbol graph.

## 1. System Context & Data Flow

Deterministic 4 kHz ADC & framed UART hardware-diagnostics library, autonomous DSP verification loop, evidence-grounded Baseten/offline triage adapter, rule-based lab copilot, and self-contained HTML oscilloscope dashboard.

```mermaid
graph TD
Engineer["Engineer / CI"] --> CLI["benchmind.cli"]
    CLI --> Loop["agent_loop.run_autonomous_loop"]
    Gen["telemetry.generate_stream"] --> Loop
    Loop --> DSP["dsp_repair (CRC-32 Resync, ZOH, DF2T Biquad Cascade, DFT/RMS)"]
    Loop --> Triage["triage.MuseSparkOpenTriageAdapter"]
    Triage -. optional BASETEN_API_KEY .-> Baseten["Baseten OpenAI-Compatible API"]
    Triage --> Offline["deterministic_offline_triage (Strict E1-E6 / F1-F5 Gate)"]
    Loop --> Copilot["copilot.run_hardware_copilot"]
    CLI --> Dash["dashboard.write_dashboard_html -> web/index.html"]
```

## 2. Execution & Pipeline Sequence

```mermaid
sequenceDiagram
actor Eng as Engineer
    participant CLI as benchmind.cli
    participant Loop as agent_loop.py
    participant DSP as dsp_repair.py
    participant Tri as triage.py
    Eng->>CLI: python -m benchmind.cli --output report.json
    CLI->>Loop: run_autonomous_loop()
    Loop->>DSP: parse_uart_naive() vs parse_uart_repaired()
    DSP-->>Loop: Validated frames + isolated CRC-32 faults
    Loop->>DSP: reconstruct_zoh_frames() + run_df2t_filter_cascade()
    DSP-->>Loop: Filtered waveform + 50 Hz / 920 Hz attenuation dB
    Loop->>Tri: adapter.triage() + validate_triage_response()
    Tri-->>Loop: Hallucination-checked diagnosis (hardwareEvaluated=False)
    Loop-->>CLI: BenchMindReport + SHA-256 evidence digest
```

## 3. Module Breakdown

| Path | Responsibility |
| :--- | :--- |
| `benchmind/telemetry.py` | Deterministic 4 kHz waveform synthesizer, 12-bit ADC quantizer, 9-byte `0xAA55` + CRC-32 UART framer, fault injector, and chunk fragmenter. |
| `benchmind/dsp_repair.py` | Sliding-window CRC-32 resynchronizing UART parser, modulo-256 Zero-Order Hold gap reconstructor, Direct-Form II Transposed biquad cascade (HPF + LPF + 50 Hz notch), and single-bin DFT/RMS/MAV metrics. |
| `benchmind/agent_loop.py` | End-to-end baseline vs repaired evaluation gate, SHA-256 evidence digest computation, triage orchestration, and `BenchMindReport` assembly. |
| `benchmind/triage.py` | Strict schema/evidence validator (`E1-E6`, `F1-F5`, withheld-evidence enforcement, `hardwareEvaluated is False`), Baseten HTTP client, and deterministic offline fallback. |
| `benchmind/copilot.py` | Rule-based root-cause hypothesis ranker, benchtop probe checklist generator, and optional loopback/provider ping. |
| `benchmind/dashboard.py` | Standalone XSS-hardened HTML/Canvas oscilloscope & fault-simulator generator (`web/index.html`). |
| `benchmind/cli.py` | Command-line entrypoint for JSON verification reports, copilot output, and dashboard generation. |
| `tests/` | Pytest suites (`test_benchmind.py`, `test_adversarial.py`, `test_triage_adapter.py`, `test_copilot_and_dashboard.py`, `test_comprehensive_suite.py`) with external-network guard in `conftest.py`. |

## 4. State Management & Failure Handling

`TelemetryStream` is a frozen dataclass wrapping per-run sample/chunk lists; `BiquadDF2T` instances hold mutable delay registers (`s1`, `s2`) per filter pass and are instantiated fresh inside `run_df2t_filter_cascade`. `tests/conftest.py` strips live API keys and blocks non-loopback `urllib` requests.

## 5. Verification Commands

```powershell
Set-Location 'C:\Users\ardhy\Projects\benchmind'
& 'C:\Python314\python.exe' -m pytest -q
```

## 6. Integration Boundaries

Operates on synthetic 4 kHz telemetry (`hardwareEvaluated=False`); no physical STM32 board, audio capture, or live LLM call is required for local verification.
