# Architecture: benchmind

Crosscheck: 2026-11-08 WIB. The repository-local offline checks completed with exit code 0 in an interpreter/environment containing the declared dependencies. Hardware, live providers, deployment and unexecuted CI platforms are separate evidence boundaries.

Reviewed on 2026-11-07 against the local working tree (`.`). `graphify-out/graph.json` provides the local AST symbol graph.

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
    CLI --> Dash["dashboard.write_dashboard -> web/index.html"]
```

## 2. Execution & Pipeline Sequence

```mermaid
sequenceDiagram
actor Eng as Engineer
    participant CLI as benchmind.cli
    participant Pipeline as agent_loop.py
    participant DSP as dsp_repair.py
    participant Tri as triage.py
    Eng->>CLI: python -m benchmind.cli --output report.json
    CLI->>Pipeline: run_autonomous_loop()
    Pipeline->>DSP: parse_uart_naive() vs parse_uart_repaired()
    DSP-->>Pipeline: Validated frames + isolated CRC-32 faults
    Pipeline->>DSP: reconstruct_zoh_frames() + run_df2t_filter_cascade()
    DSP-->>Pipeline: Filtered waveform + 50 Hz / 920 Hz attenuation dB
    Pipeline->>Tri: adapter.triage() + validate_triage_response()
    Tri-->>Pipeline: Schema and allowed-evidence checked diagnosis (hardwareEvaluated=False)
    Pipeline-->>CLI: BenchMindReport + SHA-256 evidence digest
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
| `tests/` | Pytest suites (`test_benchmind.py`, `test_adversarial.py`, `test_triage_adapter.py`, `test_copilot_and_dashboard.py`, `test_comprehensive_suite.py`, `test_edge_cases.py`) with external-network guard in `conftest.py`. |

## 4. State Management & Failure Handling

`TelemetryStream` is a frozen dataclass wrapping per-run sample/chunk lists; `BiquadDF2T` instances hold mutable delay registers (`s1`, `s2`) per filter pass and are instantiated fresh inside `run_df2t_filter_cascade`. `tests/conftest.py` strips live API keys and blocks non-loopback `urllib` requests.

## 5. Verification Commands

```sh
python -m pytest -q
```

## 6. Integration Boundaries

Operates on synthetic 4 kHz telemetry (`hardwareEvaluated=False`); no physical STM32 board, audio capture, or live LLM call is required for local verification.

## Metric and checklist interpretation

The actual filter cascade uses a 50 Hz notch with Q=12 (`run_df2t_filter_cascade` and `agent_loop.py` pass `notch_q=12.0`), overriding `design_notch_50hz`'s standalone default `q=30.0`. Copilot root causes come from four predefined templates with fixed confidence values. Checklist verified flags reflect software report conditions, not physical bench measurements. The baud-drift label uses a stray-byte ratio heuristic. The displayed SNR gain is derived from an RMS ratio and does not independently separate signal power from noise power. Sponsor plans contain fixed metrics and configured-key mode flags, including the Modal flag. These fields do not prove provider execution. The browser fault simulator calculates illustrative counts algebraically instead of running the UART byte parser.
