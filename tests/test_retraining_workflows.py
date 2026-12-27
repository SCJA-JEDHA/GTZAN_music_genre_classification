import subprocess
from pathlib import Path

import pytest
import yaml

from training.select_retraining_models import changed_files, select_models


ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (["training/svm/train_model_features.py"], (True, False)),
        (["training/cnn/train_cnn_lightning.py"], (False, True)),
        (["training/prepare_shared_dataset.py"], (True, True)),
        (["training/svm/requirements.txt"], (True, True)),
        (["training/svm/train_model_features.py", "training/cnn/requirements_cnn.txt"], (True, True)),
        (["README.md"], (False, False)),
    ],
)
def test_select_models_from_changed_files(paths, expected):
    assert select_models(paths) == expected


def test_git_diff_includes_all_changed_paths(monkeypatch):
    def run(command, **kwargs):
        assert command == ["git", "diff", "--name-only", "-z", "a" * 40, "b" * 40, "--"]
        return subprocess.CompletedProcess(command, 0, stdout=b"training/cnn/a.py\0training/svm/train_model_features.py\0")

    monkeypatch.setattr(subprocess, "run", run)
    assert select_models(changed_files("a" * 40, "b" * 40)) == (True, True)


def test_missing_previous_revision_fails_explicitly():
    with pytest.raises(ValueError, match="lancer le workflow manuellement"):
        changed_files("0" * 40, "b" * 40)


def test_called_workflows_receive_the_same_prepared_inputs():
    def load(name):
        return yaml.load((WORKFLOWS / name).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)

    orchestrator = load("orchestrate_retraining.yml")
    jobs = orchestrator["jobs"]
    expected = {
        key: f"${{{{ needs.prepare.outputs.{key} }}}}"
        for key in ("gtzan", "production", "manifest")
    }
    expected["monitoring_plan"] = "${{ needs.selection.outputs.plan }}"
    for family in ("svm", "cnn"):
        call = jobs[f"retrain_{family}"]
        assert set(call["needs"]) == {"selection", "prepare"}
        assert call["with"] == expected
        workflow = load(f"retrain_{family}_at_update.yml")
        assert set(workflow["on"]) == {"workflow_call"}
        assert set(workflow["on"]["workflow_call"]["inputs"]) == set(expected)
