"""Recherche locale de passages audio communs, sans service externe."""

import json
import logging
import math
import os
import re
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


def fingerprint_file(path, *, diagnostics=None):
    executable = os.getenv("FPCALC_PATH", "fpcalc")
    result = subprocess.run(
        [executable, "-json", "-raw", "-algorithm", "2", "-length", "0", str(path)],
        capture_output=True, text=True, timeout=1800,
    )
    eof_error = (
        result.returncode == 3
        and result.stderr.strip() == "ERROR: Error decoding audio frame (End of file)"
    )
    if result.returncode and not eof_error:
        raise RuntimeError(f"fpcalc a échoué pour {path} (code {result.returncode}) : {result.stderr.strip()}")
    output = json.loads(result.stdout)
    fingerprint = output["fingerprint"]
    if not fingerprint:
        raise ValueError(f"Empreinte audio vide : {path}")
    if eof_error:
        duration = output.get("duration")
        # Chromaprint has an analysis delay; duration is also rounded by fpcalc.
        if (
            not isinstance(duration, (int, float))
            or isinstance(duration, bool)
            or not math.isfinite(duration)
            or duration <= 0
            or not max(0, duration - 5) <= len(fingerprint) * FINGERPRINT_HOP <= duration + 1
        ):
            raise ValueError(f"Durée ou empreinte incomplète après erreur fpcalc : {path}")
        decoded = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path),
             "-vn", "-sn", "-dn", "-f", "null", "-"],
            capture_output=True, text=True, timeout=1800,
        )
        if decoded.returncode or decoded.stderr.strip():
            header_error = re.fullmatch(
                r"\[mp3(?:float)? @ 0x[0-9a-fA-F]+\] Header missing",
                decoded.stderr.strip(),
            )
            if not header_error:
                raise RuntimeError(
                    f"Vérification audio FFmpeg échouée pour {path} "
                    f"(code {decoded.returncode}) : {decoded.stderr.strip()}"
                )
            recovered = subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                 "-vn", "-sn", "-dn", "-f", "null", "-"],
                capture_output=True, text=True, timeout=1800,
            )
            lines = recovered.stderr.strip().splitlines()
            known_error = (
                len(lines) >= 2
                and len(lines) % 2 == 0
                and all(
                    re.fullmatch(r"\[mp3(?:float)? @ 0x[0-9a-fA-F]+\] Header missing", lines[i])
                    and re.fullmatch(
                        r"Error while decoding stream #\d+:\d+: Invalid data found when processing input",
                        lines[i + 1],
                    )
                    for i in range(0, len(lines), 2)
                )
            )
            if recovered.returncode or not known_error:
                raise RuntimeError(
                    f"Décodage audio tolérant échoué pour {path} "
                    f"(code {recovered.returncode}) : {recovered.stderr.strip()}"
                )
            if diagnostics is not None:
                diagnostics.append("mp3_header_missing")
            logging.getLogger(__name__).warning(
                "MP3 décodé avec erreurs pour %s : des trames peuvent manquer et des doublons ne pas être détectés",
                path,
            )
        else:
            logging.getLogger(__name__).warning(
                "fpcalc a signalé une fin de fichier pour %s ; décodage FFmpeg et durée vérifiés", path,
            )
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
