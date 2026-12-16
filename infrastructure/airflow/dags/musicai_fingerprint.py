"""Recherche locale de passages audio communs, sans service externe."""

import json
import os
import subprocess
from functools import lru_cache

import librosa
import numpy as np
from scipy.signal import correlate


FINGERPRINT_HOP = 1365 / 11025
MIN_FINGERPRINT_FRAMES = 80
MAX_BIT_ERROR = 0.20
MIN_SUSPECT_SECONDS = 14.5
_BIT_COUNTS = np.array([int(value).bit_count() for value in range(256)], dtype=np.uint8)


@lru_cache(maxsize=4)
def fingerprint_version(executable):
    result = subprocess.run(
        [executable, "-version"], capture_output=True, text=True, timeout=30, check=True,
    )
    version = result.stdout.strip()
    if not version:
        raise ValueError("Version fpcalc introuvable")
    return f"chromaprint-algorithm-2: {version}"


def fingerprint_file(path):
    executable = os.getenv("FPCALC_PATH", "fpcalc")
    result = subprocess.run(
        [executable, "-json", "-raw", "-algorithm", "2", "-length", "0", str(path)],
        capture_output=True, text=True, timeout=1800, check=True,
    )
    fingerprint = json.loads(result.stdout)["fingerprint"]
    if not fingerprint:
        raise ValueError(f"Empreinte audio vide : {path}")
    return np.asarray(fingerprint, dtype=np.uint32)


def _candidate_offsets(reference, query):
    candidates = []
    frames = MIN_FINGERPRINT_FRAMES
    for offset in range(-len(query) + frames, len(reference) - frames + 1):
        ref_start = max(0, offset)
        query_start = max(0, -offset)
        length = min(len(reference) - ref_start, len(query) - query_start)
        xor = np.bitwise_xor(reference[ref_start:ref_start + length], query[query_start:query_start + length])
        errors = _BIT_COUNTS[xor.view(np.uint8).reshape(-1, 4)].sum(axis=1)
        sums = np.convolve(errors, np.ones(frames), mode="valid")
        window = int(np.argmin(sums))
        score = float(sums[window] / (32 * frames))
        if score <= MAX_BIT_ERROR:
            candidates.append((score, offset, query_start + window + frames // 2))
    return sorted(candidates)


def _verified_duration(reference_audio, query_audio, offset, query_center, sample_rate=11025):
    if len(query_audio) < sample_rate:
        return 0.0
    center = max(0, min(len(query_audio) - sample_rate, int(query_center * FINGERPRINT_HOP * sample_rate)))
    estimated = center + round(offset * FINGERPRINT_HOP * sample_rate)
    start = max(0, estimated - sample_rate // 2)
    end = min(len(reference_audio), estimated + sample_rate + sample_rate // 2)
    if end - start < sample_rate:
        return 0.0
    clip = query_audio[center:center + sample_rate]
    correlations = correlate(reference_audio[start:end], clip, mode="valid", method="fft")
    energies = np.r_[0.0, np.cumsum(np.square(reference_audio[start:end], dtype=np.float64))]
    reference_norms = np.sqrt(energies[sample_rate:] - energies[:-sample_rate])
    denominator = reference_norms * np.linalg.norm(clip)
    normalized = np.divide(
        np.abs(correlations), denominator,
        out=np.zeros_like(correlations, dtype=float), where=denominator > 1e-12,
    )
    aligned_offset = start + int(np.argmax(normalized)) - center
    left = max(0, -aligned_offset)
    right = min(len(query_audio), len(reference_audio) - aligned_offset)
    window = sample_rate // 2
    hop = sample_rate // 4
    longest = current = 0
    for position in range(left, right - window + 1, hop):
        a = reference_audio[position + aligned_offset:position + aligned_offset + window]
        b = query_audio[position:position + window]
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        similarity = abs(float(np.dot(a, b))) / denominator if denominator > 1e-12 else 0
        current = current + 1 if similarity >= 0.8 else 0
        longest = max(longest, current)
    return (longest - 1) * hop / sample_rate + window / sample_rate if longest else 0.0


def find_common_passage(reference_path, reference_fingerprint, query_path, query_fingerprint):
    candidates = _candidate_offsets(reference_fingerprint, query_fingerprint)
    if not candidates:
        return None
    reference_audio, _ = librosa.load(reference_path, sr=11025, mono=True)
    query_audio, _ = librosa.load(query_path, sr=11025, mono=True)
    for score, offset, query_center in candidates:
        duration = _verified_duration(reference_audio, query_audio, offset, query_center)
        if duration >= MIN_SUSPECT_SECONDS:
            return {"estimated_seconds": round(duration, 2), "fingerprint_error": round(score, 4)}
    return None
