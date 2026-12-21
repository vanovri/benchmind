# Technical Debt & Performance Ledger: benchmind

Crosschecked 2026-11-08 WIB. All code diffs below are proposal-only and have not changed production source. Source references and removed patch lines were checked against this working tree. Runtime speedups remain unmeasured unless evidence is explicitly cited.

Reviewed on 2026-11-08 WIB against the current working tree on disk. All line numbers are 1-based and verified directly against the current production files. Every diff below is a non-destructive engineering proposal, not an applied production edit.

## TD-01 — Guard `_evaluate_repaired` steady-state slice when `duration_s <= 0.1` (`<= 400` samples)

- **Location**: `benchmind/agent_loop.py:134-143`
- **Analysis**: Hardcoding `[:400]` and `[400:]` assumes at least `> 400` reconstructed frames (`> 0.1 s` at 4 kHz). For short streams (`duration_s <= 0.1`), `steady_filtered` becomes `[]`, collapsing `repaired_rms`, `repaired_mav`, and DFT bin power to degenerate defaults (`0.0` / `-120.0 dB`).

```diff
diff --git a/benchmind/agent_loop.py b/benchmind/agent_loop.py
--- a/benchmind/agent_loop.py
+++ b/benchmind/agent_loop.py
@@ -131,7 +131,8 @@
     rep_frames, rep_rejected_crc = parse_uart_repaired(stream.uart_chunks)
     reconstructed_mv, held_gaps = reconstruct_phase_locked_samples(rep_frames)
 
-    settling = reconstructed_mv[:400]
+    settling_count = min(400, max(1, len(reconstructed_mv) // 5))
+    settling = reconstructed_mv[:settling_count]
     dc_est = sum(settling) / max(len(settling), 1)
     filtered_mv, _ = run_df2t_filter_cascade(
         reconstructed_mv,
@@ -140,7 +141,7 @@
         notch_q=12.0,
     )
 
-    steady_filtered = filtered_mv[400:]
+    steady_filtered = filtered_mv[settling_count:] or filtered_mv
     repaired_rms, repaired_mav = compute_rms_mav(steady_filtered)
     repaired_50hz_db = compute_dft_bin_db(steady_filtered, 50.0, SAMPLE_RATE_HZ)
     repaired_920hz_db = compute_dft_bin_db(steady_filtered, 920.0, SAMPLE_RATE_HZ)
```

- **Validation**: Test `_evaluate_repaired` against `generate_stream(duration_s=0.05)` (`run_autonomous_loop` accepts `voice_prompt` and `pcb_target`, not `duration_s`) and verify default `duration_s=0.5` (`2000` samples -> `min(400, 400) == 400`) preserves identical hashes and metrics.

## TD-02 — Reject out-of-range `inject_bad_crc_at` frame indices instead of silently dropping them

- **Location**: `benchmind/telemetry.py:73-74`
- **Analysis**: Caller-supplied negative or `>= sample_count` fault indices are silently discarded, causing `injected_faults['corrupted_crc_frames']` to be smaller than requested (for example when `duration_s=0.02` (`80` samples) is called with default `inject_bad_crc_at=(17, 63, 142)`).

```diff
diff --git a/benchmind/telemetry.py b/benchmind/telemetry.py
--- a/benchmind/telemetry.py
+++ b/benchmind/telemetry.py
@@ -70,6 +70,9 @@
     if sample_count <= 0:
         raise TelemetryValidationError("duration_s is too small to generate at least one sample")
 
-    fault_indices = {int(idx) for idx in inject_bad_crc_at if 0 <= int(idx) < sample_count}
+    out_of_range = [int(idx) for idx in inject_bad_crc_at if not (0 <= int(idx) < sample_count)]
+    if out_of_range:
+        raise TelemetryValidationError(f"inject_bad_crc_at indices out of range 0..{sample_count - 1}: {out_of_range}")
+    fault_indices = {int(idx) for idx in inject_bad_crc_at}
     normalized_pattern = tuple(int(step) for step in chunk_pattern)
     return sample_count, fault_indices, normalized_pattern
```

- **Validation**: Note that `tests/test_comprehensive_suite.py::test_generate_stream_deduplicates_and_bounds_fault_indices` currently asserts bounded filtering of out-of-range indices (`(-5, 10, 10, 42, 200, 9999)`); adopting this proposal requires explicitly updating that contract test, checking callers passing short `duration_s` with default `inject_bad_crc_at`, and running `python -m pytest -q`.

## TD-03 — Bound HTTP response byte read in `call_baseten_muse_spark`

- **Location**: `benchmind/triage.py:606-607`
- **Analysis**: `resp.read()` reads until EOF without a byte cap; a misconfigured `base_url` or runaway upstream stream can buffer unbounded bytes into memory before `json.loads` runs.

```diff
diff --git a/benchmind/triage.py b/benchmind/triage.py
--- a/benchmind/triage.py
+++ b/benchmind/triage.py
@@ -604,7 +604,10 @@
 
     try:
         with urllib.request.urlopen(req, timeout=timeout_s) as resp:
-            raw = resp.read().decode("utf-8")
+            raw_bytes = resp.read(262_145)
+        if len(raw_bytes) > 262_144:
+            raise ValueError("Baseten response exceeded 256 KiB safety limit")
+        raw = raw_bytes.decode("utf-8")
         envelope = json.loads(raw)
         content_str = _extract_envelope_content(envelope, raw)
         parsed = _parse_json_from_content(content_str)
```

- **Validation**: Simulate a >256 KiB loopback response in `tests/test_triage_adapter.py` and confirm deterministic fallback engages cleanly.
