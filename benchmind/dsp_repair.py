"""Baseline vs Autonomous Synthesized Biquad DSP + Buffered CRC-32 UART Parser."""
from __future__ import annotations

import cmath
import math
import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeGuard

from .telemetry import FRAME_MAGIC, SAMPLE_RATE_HZ

_FRAME_LEN = 9
_SYNC_FIRST_BYTE = b"\xAA"


class DSPValidationError(ValueError):
    """Raised when DSP filter parameters or stability checks fail."""


def _is_finite_real(value: object) -> TypeGuard[int | float]:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _validate_cutoff(freq_hz: float, fs: float, label: str = "fc") -> None:
    if not _is_finite_real(fs) or fs <= 0.0:
        raise DSPValidationError(f"Sample rate fs must be a positive finite number, got {fs!r}")
    if not _is_finite_real(freq_hz) or not (0.0 < freq_hz < fs / 2.0):
        raise DSPValidationError(
            f"{label} must be finite and strictly within (0, fs/2={fs / 2.0}), got {freq_hz!r}"
        )


@dataclass
class BiquadDF2T:
    """Direct Form II Transposed 2nd-order IIR Biquad filter with stability checks."""

    b0: float
    b1: float
    b2: float
    a1: float
    a2: float
    s1: float = 0.0
    s2: float = 0.0

    def _coefficients_finite(self) -> bool:
        return all(_is_finite_real(c) for c in (self.b0, self.b1, self.b2, self.a1, self.a2))

    def process(self, x: float) -> float:
        y = self.b0 * x + self.s1
        self.s1 = self.b1 * x - self.a1 * y + self.s2
        self.s2 = self.b2 * x - self.a2 * y
        return y

    def reset(self) -> None:
        self.s1 = 0.0
        self.s2 = 0.0

    def is_stable(self) -> bool:
        """Jury stability criterion for 2nd-order IIR: finite coefficients & poles inside unit circle."""
        if not self._coefficients_finite():
            return False
        return abs(self.a2) < 1.0 and abs(self.a1) < 1.0 + self.a2

    def pole_radius(self) -> float:
        """Maximum pole magnitude in the z-plane."""
        if not self._coefficients_finite():
            return float("inf")
        disc = self.a1 * self.a1 - 4.0 * self.a2
        if disc >= 0.0:
            sqrt_disc = math.sqrt(disc)
            r1 = abs((-self.a1 + sqrt_disc) / 2.0)
            r2 = abs((-self.a1 - sqrt_disc) / 2.0)
            return max(r1, r2)
        return math.sqrt(abs(self.a2))

    def validate_stability(self) -> None:
        if not self.is_stable():
            raise DSPValidationError(
                f"Biquad DF2T unstable: a1={self.a1}, a2={self.a2}, "
                f"|a2|={abs(self.a2)}, pole_radius={self.pole_radius():.3f}"
            )

    def frequency_response_db(self, freq_hz: float, fs: float = SAMPLE_RATE_HZ) -> float:
        """Magnitude response at freq_hz in dB (for diagnostics)."""
        if not _is_finite_real(fs) or fs <= 0.0:
            raise DSPValidationError(f"fs must be positive and finite, got {fs!r}")
        if not _is_finite_real(freq_hz) or freq_hz < 0.0:
            raise DSPValidationError(f"freq_hz must be non-negative and finite, got {freq_hz!r}")
        if not self._coefficients_finite():
            raise DSPValidationError("Biquad coefficients must be finite to compute frequency response")

        w = 2.0 * math.pi * freq_hz / fs
        z_inv = cmath.exp(complex(0.0, -w))
        z_inv2 = z_inv * z_inv
        num = self.b0 + self.b1 * z_inv + self.b2 * z_inv2
        den = 1.0 + self.a1 * z_inv + self.a2 * z_inv2
        if abs(den) < 1e-12:
            return -120.0
        mag = abs(num / den)
        return 20.0 * math.log10(max(mag, 1e-12))


def design_butterworth_hpf(fc: float = 20.0, fs: float = SAMPLE_RATE_HZ) -> BiquadDF2T:
    _validate_cutoff(fc, fs, label="fc")
    w0 = 2.0 * math.pi * fc / fs
    alpha = math.sin(w0) / math.sqrt(2.0)
    cos_w0 = math.cos(w0)
    b0 = (1.0 + cos_w0) / 2.0
    b1 = -(1.0 + cos_w0)
    b2 = (1.0 + cos_w0) / 2.0
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    filt = BiquadDF2T(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)
    filt.validate_stability()
    return filt


def design_butterworth_lpf(fc: float = 500.0, fs: float = SAMPLE_RATE_HZ) -> BiquadDF2T:
    _validate_cutoff(fc, fs, label="fc")
    w0 = 2.0 * math.pi * fc / fs
    alpha = math.sin(w0) / math.sqrt(2.0)
    cos_w0 = math.cos(w0)
    b0 = (1.0 - cos_w0) / 2.0
    b1 = 1.0 - cos_w0
    b2 = (1.0 - cos_w0) / 2.0
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    filt = BiquadDF2T(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)
    filt.validate_stability()
    return filt


def design_notch_50hz(f0: float = 50.0, q: float = 30.0, fs: float = SAMPLE_RATE_HZ) -> BiquadDF2T:
    _validate_cutoff(f0, fs, label="f0")
    if not _is_finite_real(q) or q <= 0.0:
        raise DSPValidationError(f"Notch quality factor q must be positive and finite, got {q!r}")
    w0 = 2.0 * math.pi * f0 / fs
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    b0 = 1.0
    b1 = -2.0 * cos_w0
    b2 = 1.0
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    filt = BiquadDF2T(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)
    filt.validate_stability()
    return filt


def validate_biquad_stability(bq: BiquadDF2T) -> bool:
    """Validate Biquad DF2T stability (Jury criterion)."""
    return bq.is_stable()


def check_biquad_impulse_stability(bq: BiquadDF2T, n: int = 500) -> bool:
    """Impulse response must stay finite and bounded (no divergence)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise DSPValidationError(f"Impulse step count n must be a positive integer, got {n!r}")
    if not bq._coefficients_finite():
        return False
    bq.reset()
    y = bq.process(1.0)
    if not math.isfinite(y) or abs(y) > 1e6:
        return False
    max_abs = abs(y)
    for _ in range(n - 1):
        y = bq.process(0.0)
        if not math.isfinite(y) or abs(y) > 1e6:
            return False
        max_abs = max(max_abs, abs(y))
    return max_abs < 1e3


def parse_uart_naive(chunks: Sequence[bytes]) -> tuple[list[tuple[int, int]], int]:
    """Faulty baseline parser: assumes each read chunk starts on a 9-byte frame boundary."""
    decoded: list[tuple[int, int]] = []
    rejected = 0
    for chunk in chunks:
        if len(chunk) >= _FRAME_LEN and chunk[:2] == FRAME_MAGIC:
            seq, adc = struct.unpack("<BH", chunk[2:5])
            crc_rx = struct.unpack("<I", chunk[5:9])[0]
            if (zlib.crc32(chunk[2:5]) & 0xFFFFFFFF) == crc_rx:
                decoded.append((seq, adc))
            else:
                rejected += 1
        else:
            rejected += 1
    return decoded, rejected


def _drain_repaired_buffer(
    buf: bytearray,
    decoded: list[tuple[int, int]],
) -> int:
    rejected_crc = 0
    while len(buf) >= _FRAME_LEN:
        pos = buf.find(FRAME_MAGIC)
        if pos < 0:
            if buf[-1:] == _SYNC_FIRST_BYTE:
                buf[:] = _SYNC_FIRST_BYTE
            else:
                buf.clear()
            break
        if pos > 0:
            del buf[:pos]
        if len(buf) < _FRAME_LEN:
            break
        payload = bytes(buf[2:5])
        crc_rx = struct.unpack("<I", buf[5:9])[0]
        crc_calc = zlib.crc32(payload) & 0xFFFFFFFF
        if crc_rx == crc_calc:
            seq, adc = struct.unpack("<BH", payload)
            decoded.append((seq, adc))
            del buf[:_FRAME_LEN]
        else:
            rejected_crc += 1
            del buf[:2]
    return rejected_crc


def parse_uart_repaired(chunks: Sequence[bytes]) -> tuple[list[tuple[int, int]], int]:
    """Synthesized buffered state-machine parser: resynchronizes byte-by-byte on AA 55 + CRC-32."""
    buf = bytearray()
    decoded: list[tuple[int, int]] = []
    rejected_crc = 0
    for chunk in chunks:
        buf.extend(chunk)
        rejected_crc += _drain_repaired_buffer(buf, decoded)
    return decoded, rejected_crc


def adc_code_to_mv(adc_code: int) -> float:
    """Convert a 12-bit unsigned ADC code (0..4095) into centered millivolts (-1650..+1650 mV)."""
    return ((adc_code / 4095.0) * 3300.0) - 1650.0


def reconstruct_zoh_frames(frames: Sequence[tuple[int, int]]) -> tuple[list[float], int]:
    """Maintain 4 kHz sample-clock continuity across short sequence drops (1..3 missing) via ZOH."""
    samples_mv: list[float] = []
    interpolated_gaps = 0
    prev_seq: int | None = None
    last_mv = 0.0
    for seq, adc in frames:
        mv = adc_code_to_mv(adc)
        if prev_seq is not None:
            delta = (seq - prev_seq) & 0xFF
            if 1 < delta <= 4:
                for _ in range(delta - 1):
                    samples_mv.append(last_mv)
                    interpolated_gaps += 1
        samples_mv.append(mv)
        prev_seq = seq
        last_mv = mv
    return samples_mv, interpolated_gaps


def run_df2t_filter_cascade(
    samples_mv: Sequence[float],
    dc_offset_mv: float,
    fs: float = SAMPLE_RATE_HZ,
    notch_q: float = 12.0,
) -> tuple[list[float], bool]:
    """Run the 20 Hz Butterworth HPF + 500 Hz LPF + 50 Hz Notch DF2T cascade."""
    hpf = design_butterworth_hpf(20.0, fs)
    lpf = design_butterworth_lpf(500.0, fs)
    notch = design_notch_50hz(50.0, q=notch_q, fs=fs)
    cascade_stable = hpf.is_stable() and lpf.is_stable() and notch.is_stable()

    filtered_mv: list[float] = []
    for sample in samples_mv:
        y = hpf.process(sample - dc_offset_mv)
        y = lpf.process(y)
        y = notch.process(y)
        filtered_mv.append(y)
    return filtered_mv, cascade_stable


def compute_dft_bin_db(
    samples: Sequence[float],
    freq_hz: float,
    fs: float = SAMPLE_RATE_HZ,
) -> float:
    n = len(samples)
    if n == 0:
        return -120.0
    re_sum = 0.0
    im_sum = 0.0
    for i, x in enumerate(samples):
        angle = -2.0 * math.pi * freq_hz * i / fs
        re_sum += x * math.cos(angle)
        im_sum += x * math.sin(angle)
    mag = math.hypot(re_sum, im_sum) * (2.0 / n)
    return 20.0 * math.log10(max(mag, 1e-9))


def compute_rms_mav(samples: Sequence[float]) -> tuple[float, float]:
    n = len(samples)
    if n == 0:
        return 0.0, 0.0
    rms = math.sqrt(sum(x * x for x in samples) / n)
    mav = sum(abs(x) for x in samples) / n
    return round(rms, 4), round(mav, 4)


__all__ = [
    "BiquadDF2T",
    "DSPValidationError",
    "adc_code_to_mv",
    "check_biquad_impulse_stability",
    "compute_dft_bin_db",
    "compute_rms_mav",
    "design_butterworth_hpf",
    "design_butterworth_lpf",
    "design_notch_50hz",
    "parse_uart_naive",
    "parse_uart_repaired",
    "reconstruct_zoh_frames",
    "run_df2t_filter_cascade",
    "validate_biquad_stability",
]
