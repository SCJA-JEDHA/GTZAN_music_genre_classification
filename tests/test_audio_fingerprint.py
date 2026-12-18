import importlib.util
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "infrastructure" / "airflow" / "dags" / "musicai_fingerprint.py"
spec = importlib.util.spec_from_file_location("musicai_fingerprint_test", PATH)
fingerprints = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fingerprints)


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
