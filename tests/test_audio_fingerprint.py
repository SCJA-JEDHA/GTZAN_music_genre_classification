import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "infrastructure" / "airflow" / "dags" / "musicai_fingerprint.py"
spec = importlib.util.spec_from_file_location("musicai_fingerprint_test", PATH)
fingerprints = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fingerprints)


def test_fpcalc_eof_requires_complete_decodable_audio(monkeypatch, caplog):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            return subprocess.CompletedProcess(
                command, 3,
                stdout='{"duration":60,"fingerprint":[' + ",".join(["1"] * 463) + ']}',
                stderr="ERROR: Error decoding audio frame (End of file)\n",
            )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(fingerprints.subprocess, "run", run)
    result = fingerprints.fingerprint_file("song.wav")

    assert len(result) == 463
    assert calls[0][calls[0].index("-length") + 1] == "0"
    assert calls[1][0] == "ffmpeg"
    assert "durée vérifiés" in caplog.text


def test_fpcalc_recovers_mp3_header_errors_with_explicit_warning(monkeypatch, caplog):
    results = iter([
        subprocess.CompletedProcess(
            ["fpcalc"], 3, stdout='{"duration":60,"fingerprint":[' + ",".join(["1"] * 463) + ']}',
            stderr="ERROR: Error decoding audio frame (End of file)\n",
        ),
        subprocess.CompletedProcess(["ffmpeg"], 1, stdout="", stderr="[mp3float @ 0xabc] Header missing\n"),
        subprocess.CompletedProcess(
            ["ffmpeg"], 0, stdout="", stderr="[mp3float @ 0xabc] Header missing\n"
            "Error while decoding stream #0:0: Invalid data found when processing input\n",
        ),
    ])
    monkeypatch.setattr(fingerprints.subprocess, "run", lambda *args, **kwargs: next(results))
    diagnostics = []

    assert len(fingerprints.fingerprint_file("song.mp3", diagnostics=diagnostics)) == 463
    assert diagnostics == ["mp3_header_missing"]
    assert "doublons ne pas être détectés" in caplog.text


@pytest.mark.parametrize(
    ("exit_code", "stderr"),
    [
        (1, "[mp3float @ 0xabc] Header missing\n"),
        (0, "[mp3float @ 0xabc] Header missing\nError while decoding stream #0:0: Invalid data found when processing input\ncorrupt input packet"),
    ],
)
def test_fpcalc_rejects_unsuccessful_or_unknown_recovery(monkeypatch, exit_code, stderr):
    results = iter([
        subprocess.CompletedProcess(
            ["fpcalc"], 3, stdout='{"duration":60,"fingerprint":[' + ",".join(["1"] * 463) + ']}',
            stderr="ERROR: Error decoding audio frame (End of file)\n",
        ),
        subprocess.CompletedProcess(["ffmpeg"], 1, stdout="", stderr="[mp3float @ 0xabc] Header missing\n"),
        subprocess.CompletedProcess(["ffmpeg"], exit_code, stdout="", stderr=stderr),
    ])
    monkeypatch.setattr(fingerprints.subprocess, "run", lambda *args, **kwargs: next(results))
    with pytest.raises(RuntimeError, match="tolérant échoué"):
        fingerprints.fingerprint_file("song.mp3")


@pytest.mark.parametrize(
    ("fpcalc_error", "duration", "frames", "decode_code", "message"),
    [
        ("ERROR: Error decoding audio frame (End of file)", 60, 10, 0, "incomplète"),
        ("ERROR: Error decoding audio frame (End of file)", 0, 463, 0, "incomplète"),
        ("ERROR: Error decoding audio frame (End of file)", 60, 463, 1, "FFmpeg"),
        ("ERROR: Invalid data found when processing input", 60, 463, 0, "fpcalc a échoué"),
        ("ERROR: autre erreur\nERROR: Error decoding audio frame (End of file)", 60, 463, 0, "fpcalc a échoué"),
    ],
)
def test_fpcalc_rejects_incomplete_or_corrupt_audio(monkeypatch, fpcalc_error, duration, frames, decode_code, message):
    def run(command, **kwargs):
        if command[0] == "ffmpeg":
            return subprocess.CompletedProcess(command, decode_code, stdout="", stderr="corrupt" if decode_code else "")
        return subprocess.CompletedProcess(
            command, 3, stdout=f'{{"duration":{duration},"fingerprint":[' + ",".join(["1"] * frames) + "]}",
            stderr=fpcalc_error,
        )

    monkeypatch.setattr(fingerprints.subprocess, "run", run)
    with pytest.raises((ValueError, RuntimeError), match=message):
        fingerprints.fingerprint_file("song.wav")


@pytest.mark.parametrize("stem", ["rock00016", "blues00001"])
@pytest.mark.parametrize(("duration", "is_match"), [(14, False), (15, True)])
def test_common_passage_at_different_offsets_and_encodings(stem, duration, is_match, tmp_path):
    executable = os.getenv("FPCALC_PATH", "fpcalc")
    if not shutil.which(executable):
        pytest.skip("fpcalc non installé")
    data = ROOT / "tests" / "test_data"
    audio, sample_rate = sf.read(data / f"{stem}.wav")
    other, _ = sf.read(data / "disco00012.wav")
    start = int(4.37 * sample_rate)
    common = audio[start:start + duration * sample_rate] * 0.5
    track = np.concatenate((other[:5 * sample_rate], common, other[:5 * sample_rate]))
    query = tmp_path / "query.flac"
    sf.write(query, track, sample_rate)
    reference = data / f"{stem}.mp3"
    result = fingerprints.find_common_passage(
        reference, fingerprints.fingerprint_file(reference),
        query, fingerprints.fingerprint_file(query),
    )
    assert (result is not None) == is_match


def test_unrelated_fingerprints_are_not_candidates():
    rng = np.random.default_rng(42)
    reference = rng.integers(0, 2**32, size=150, dtype=np.uint32)
    query = rng.integers(0, 2**32, size=150, dtype=np.uint32)
    assert fingerprints._candidate_offsets(reference, query) == []


def test_common_passage_late_in_long_recording(tmp_path):
    executable = os.getenv("FPCALC_PATH", "fpcalc")
    if not shutil.which(executable):
        pytest.skip("fpcalc non installé")
    data = ROOT / "tests" / "test_data"
    audio, sample_rate = sf.read(data / "rock00016.wav")
    other, _ = sf.read(data / "disco00012.wav")
    query = tmp_path / "long.flac"
    sf.write(query, np.concatenate((other, other, audio[4 * sample_rate:19 * sample_rate], other)), sample_rate)
    reference = data / "rock00016.mp3"
    result = fingerprints.find_common_passage(
        reference, fingerprints.fingerprint_file(reference),
        query, fingerprints.fingerprint_file(query),
    )
    assert result is not None
