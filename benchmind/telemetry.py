"""Synthetic 4 kHz 12-bit ADC + framed UART telemetry generator and fault injector."""
from __future__ import annotations

import math
import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, TypeGuard

SAMPLE_RATE_HZ = 4000
FRAME_MAGIC = b"\xAA\x55"
_ADC_MID_MV = 1650.0
_ADC_FULL_SCALE_MV = 3300.0
_ADC_MAX_CODE = 4095


class TelemetryValidationError(ValueError):
    """Raised when synthetic stream or UART frame configuration is invalid."""


@dataclass(frozen=True)
class TelemetryStream:
    sample_rate_hz: int
    clean_mv: list[float]
    corrupted_mv: list[float]
    adc_counts: list[int]
    uart_chunks: list[bytes]
    injected_faults: dict[str, Any]


def _is_strict_int(value: object) -> TypeGuard[int]:
    return not isinstance(value, bool) and isinstance(value, int)


def _is_finite_real(value: object) -> TypeGuard[int | float]:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def pack_frame(seq: int, adc_raw: int) -> bytes:
    """Pack a 9-byte UART telemetry frame (0xAA55 + 8-bit seq + 16-bit ADC + CRC-32)."""
    if not _is_strict_int(seq):
        raise TelemetryValidationError(f"seq must be an integer, got {type(seq).__name__}")
    if not _is_strict_int(adc_raw):
        raise TelemetryValidationError(f"adc_raw must be an integer, got {type(adc_raw).__name__}")
    payload = struct.pack("<BH", seq & 0xFF, adc_raw & 0xFFFF)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return FRAME_MAGIC + payload + struct.pack("<I", crc)


def _validate_stream_params(
    duration_s: float,
    hum_50hz_mv: float,
    dc_offset_mv: float,
    inject_bad_crc_at: Sequence[int],
    chunk_pattern: Sequence[int],
) -> tuple[int, set[int], tuple[int, ...]]:
    if not _is_finite_real(duration_s) or duration_s <= 0.0:
        raise TelemetryValidationError("duration_s must be a positive finite number")
    if not _is_finite_real(hum_50hz_mv):
        raise TelemetryValidationError("hum_50hz_mv must be a finite number")
    if not _is_finite_real(dc_offset_mv):
        raise TelemetryValidationError("dc_offset_mv must be a finite number")
    if not chunk_pattern or any(not _is_strict_int(step) or step <= 0 for step in chunk_pattern):
        raise TelemetryValidationError("chunk_pattern must contain positive integer byte counts")
    if any(not _is_strict_int(idx) for idx in inject_bad_crc_at):
        raise TelemetryValidationError("inject_bad_crc_at must contain integer frame indices")

    sample_count = int(duration_s * SAMPLE_RATE_HZ)
    if sample_count <= 0:
        raise TelemetryValidationError("duration_s is too small to generate at least one sample")

    fault_indices = {int(idx) for idx in inject_bad_crc_at if 0 <= int(idx) < sample_count}
    normalized_pattern = tuple(int(step) for step in chunk_pattern)
    return sample_count, fault_indices, normalized_pattern


def _synthesize_sample(
    sample_idx: int,
    hum_50hz_mv: float,
    dc_offset_mv: float,
) -> tuple[float, float, int]:
    t = sample_idx / SAMPLE_RATE_HZ
    envelope = 1.0 if 0.15 <= (t % 0.5) <= 0.42 else 0.15
    sig = envelope * (
        32.0 * math.sin(2.0 * math.pi * 95.0 * t)
        + 18.0 * math.sin(2.0 * math.pi * 165.0 * t)
    )
    hum = hum_50hz_mv * math.sin(2.0 * math.pi * 50.0 * t)
    high_freq_noise = 9.5 * math.sin(2.0 * math.pi * 920.0 * t)
    noisy = sig + hum + high_freq_noise + dc_offset_mv

    mv_total = _ADC_MID_MV + noisy
    adc = round((mv_total / _ADC_FULL_SCALE_MV) * float(_ADC_MAX_CODE))
    adc_clamped = max(0, min(_ADC_MAX_CODE, adc))
    return sig, noisy, adc_clamped


def _fragment_byte_stream(raw_stream: bytes | bytearray, chunk_pattern: tuple[int, ...]) -> list[bytes]:
    chunks: list[bytes] = []
    idx = 0
    pat_idx = 0
    pattern_len = len(chunk_pattern)
    stream_len = len(raw_stream)
    while idx < stream_len:
        step = chunk_pattern[pat_idx % pattern_len]
        chunks.append(bytes(raw_stream[idx : idx + step]))
        idx += step
        pat_idx += 1
    return chunks


def generate_stream(
    duration_s: float = 0.5,
    hum_50hz_mv: float = 28.0,
    dc_offset_mv: float = 150.0,
    inject_bad_crc_at: Sequence[int] = (17, 63, 142),
    chunk_pattern: Sequence[int] = (3, 7, 11, 5, 19),
) -> TelemetryStream:
    """Generate deterministic 4 kHz ADC waveform and fragmented UART byte chunks."""
    sample_count, fault_indices, pattern = _validate_stream_params(
        duration_s=duration_s,
        hum_50hz_mv=hum_50hz_mv,
        dc_offset_mv=dc_offset_mv,
        inject_bad_crc_at=inject_bad_crc_at,
        chunk_pattern=chunk_pattern,
    )

    clean_mv: list[float] = []
    corrupted_mv: list[float] = []
    adc_counts: list[int] = []
    raw_stream = bytearray()

    for i in range(sample_count):
        sig, noisy, adc_clamped = _synthesize_sample(i, hum_50hz_mv, dc_offset_mv)
        clean_mv.append(sig)
        corrupted_mv.append(noisy)
        adc_counts.append(adc_clamped)

        frame = bytearray(pack_frame(i % 256, adc_clamped))
        if i in fault_indices:
            frame[-1] ^= 0xFF
            raw_stream.extend(b"\xFE")
        raw_stream.extend(frame)

    uart_chunks = _fragment_byte_stream(raw_stream, pattern)

    return TelemetryStream(
        sample_rate_hz=SAMPLE_RATE_HZ,
        clean_mv=clean_mv,
        corrupted_mv=corrupted_mv,
        adc_counts=adc_counts,
        uart_chunks=uart_chunks,
        injected_faults={
            "total_frames_sent": sample_count,
            "hum_50hz_mv": float(hum_50hz_mv),
            "dc_offset_mv": float(dc_offset_mv),
            "corrupted_crc_frames": len(fault_indices),
            "fragmented_uart_chunks": len(uart_chunks),
        },
    )


__all__ = [
    "FRAME_MAGIC",
    "SAMPLE_RATE_HZ",
    "TelemetryStream",
    "TelemetryValidationError",
    "generate_stream",
    "pack_frame",
]
