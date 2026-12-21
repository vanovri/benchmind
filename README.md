# BenchMind

A Python signal-diagnostics demonstration with synthetic waveforms, deterministic checks, and optional model-assisted explanations.

## Implementation

- [Telemetry generation and parsing](benchmind/telemetry.py).
- [Signal-processing checks](benchmind/dsp_repair.py) and [fault triage & model adapter](benchmind/triage.py).
- [Candidate-evaluation loop](benchmind/agent_loop.py) and [rule-based hardware copilot](benchmind/copilot.py).
- [CLI entry point](benchmind/cli.py), [local dashboard generator](benchmind/dashboard.py), and [tests](tests/).

## Setup and verification

Use Python 3.10 or later:

```sh
python -m pip install -e .
python -m pip install pytest pytest-cov
python -m pytest -q
```

Run the CLI locally to generate a verification report, copilot diagnosis, or standalone HTML dashboard:

```sh
python -m benchmind.cli --output evidence/benchmind-verification.json
python -m benchmind.cli --dashboard web/index.html
python -m benchmind.cli --copilot-only
```

The [CI workflow](.github/workflows/ci.yml) runs the suite on Windows and Linux. Inspect [current CI results](https://github.com/vanovri/benchmind/actions) for the tested commit and Python versions.

## Recorded demonstration

- [Demo video](https://www.youtube.com/watch?v=-cYkUuA8gCM).
- [Release video](https://github.com/vanovri/benchmind/releases/download/v0.2.0/benchmind-v02-hackathon-demo-1920x1080.mp4).
- [Caption file](docs/benchmind-v02-hackathon-demo-1920x1080.srt).

The previous portfolio dashboard URL is no longer published. Generate a dashboard locally with `python -m benchmind.cli --dashboard web/index.html` rather than relying on that retired route.

## Scope

The included signal and telemetry fixtures are synthetic. Local verification does not establish physical hardware diagnostics, calibrated instrument accuracy, live model availability, or performance on customer data. Candidate execution is for trusted local experiments, not a security boundary for hostile code.

Developed with AI coding assistance. Source and documentation reviewed on 15 November 2026.
