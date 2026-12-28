# Test du lancement de job sur lightning
import sys
from pathlib import Path
import pytest
import yaml

# Récupération du script lightning
launch_lightning = pytest.importorskip("scripts.launch_lightning")

# Lecture des préréglages directement dans le menu de l'orchestrateur
ROOT = Path(__file__).parent.parent
texte = (ROOT / ".github/workflows/orchestrate_retraining.yml").read_text(encoding="utf-8")
workflow = yaml.load(texte, Loader=yaml.BaseLoader)
PRESETS = workflow["on"]["workflow_dispatch"]["inputs"]["preset_cnn"]["options"]


# Faux job Lightning : retient la commande au lieu de la lancer
class FakeJob:
    link = "faux lien"
    status = "Completed"

    @staticmethod
    def run(**reglages):
        FakeJob.commande = reglages["command"]
        return FakeJob()

    def logs(self):
        return "faux logs"


# Test 1 : chaque préréglage donne la bonne commande
@pytest.mark.parametrize("preset", PRESETS)
def test_commande_preset(preset, monkeypatch):
    # Simulation du choix dans le menu
    monkeypatch.setattr(launch_lightning, "Job", FakeJob)
    monkeypatch.setenv("PRESET_CNN", preset)
    monkeypatch.setattr(sys, "argv", ["launch_lightning.py", "--challenger"])
    # Lancement du lightning simulé
    launch_lightning.main()
    # Vérification de la commande effectuée
    commande_attendue = f"cd /app && python -u train_cnn.py {preset}"
    assert FakeJob.commande == commande_attendue, f"Commande incorrecte : {FakeJob.commande}"


# Test 2 : Version du modèle demandé
@pytest.mark.parametrize("preset", PRESETS)
def test_version_existe(preset):
    version = preset.split()[1]
    train_cnn = (ROOT / "training/cnn/train_cnn.py").read_text(encoding="utf-8")
    assert f'"{version}" :' in train_cnn, f"Le modèle n'est pas dans la liste : {version}"