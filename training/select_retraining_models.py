"""Sélectionne les modèles à réentraîner à partir des fichiers modifiés."""

import argparse
import re
import subprocess


SHARED_FILES = {
    "training/legacy_split.py",
    "training/prepare_shared_dataset.py",
    "training/select_retraining_models.py",
    "training/shared_dataset.py",
    "training/svm/requirements.txt",
}


def select_models(paths):
    svm = cnn = False
    for path in paths:
        if path in SHARED_FILES:
            svm = cnn = True
        elif path == "training/svm/train_model_features.py":
            svm = True
        elif path.startswith("training/cnn/"):
            cnn = True
    return svm, cnn


def changed_files(before, after):
    for revision in (before, after):
        if not re.fullmatch(r"[0-9a-f]{40,64}", revision) or not revision.strip("0"):
            raise ValueError("Commit Git précédent ou courant invalide ; lancer le workflow manuellement")
    result = subprocess.run(
        ["git", "diff", "--name-only", "-z", before, after, "--"],
        check=True, stdout=subprocess.PIPE,
    )
    return [path.decode("utf-8") for path in result.stdout.split(b"\0") if path]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual", choices=("svm", "cnn", "both"))
    parser.add_argument("--before")
    parser.add_argument("--after")
    args = parser.parse_args()
    if args.manual:
        if args.before or args.after:
            parser.error("--manual ne peut pas être combiné avec --before ou --after")
        svm, cnn = args.manual in ("svm", "both"), args.manual in ("cnn", "both")
    else:
        if not args.before or not args.after:
            parser.error("--before et --after sont requis pour un push")
        svm, cnn = select_models(changed_files(args.before, args.after))
    if not svm and not cnn:
        raise ValueError("Aucun modèle sélectionné pour les fichiers modifiés")
    print(f"svm={str(svm).lower()}")
    print(f"cnn={str(cnn).lower()}")


if __name__ == "__main__":
    main()
