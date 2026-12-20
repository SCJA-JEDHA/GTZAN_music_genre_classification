"""Rebuild the partitions of the initial SVM and CNN trainings as a starting manifest.

SVM (z_originals/svm): 80/20 stratified split of the raw CSV, no validation set.
CNN (z_originals/cnn): jazz.00054.wav removed, CSV sorted by label, 80/20 split then
20% of the train kept for validation, all stratified.
Both use random_state=42 but select different test tracks, so the test is their union:
no track tested by one model has ever been trained on by the other.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

CORRUPT_FILE = "jazz.00054.wav"


def legacy_splits(reference, *, test_size=0.2, validation_size=0.2, random_state=42):
    """Partitions actually used by the initial SVM and CNN trainings."""
    svm_test = set(reference.loc[train_test_split(
        reference.index, test_size=test_size, random_state=random_state, stratify=reference["label"],
    )[1], "filename"])
    cnn = reference[reference["filename"] != CORRUPT_FILE].sort_values(by="label", ascending=True)
    cnn_train_val, cnn_test = train_test_split(
        cnn, test_size=test_size, random_state=random_state, stratify=cnn["label"],
    )
    cnn_train, cnn_validation = train_test_split(
        cnn_train_val, test_size=validation_size, random_state=random_state, stratify=cnn_train_val["label"],
    )
    return {
        "svm_test": svm_test, "svm_seen": set(reference["filename"]) - svm_test,
        "cnn_test": set(cnn_test["filename"]), "cnn_validation": set(cnn_validation["filename"]),
        "cnn_seen": set(cnn_train["filename"]) | set(cnn_validation["filename"]),
    }


def legacy_manifest(reference, *, test_size=0.2, validation_size=0.2, random_state=42):
    splits = legacy_splits(reference, test_size=test_size, validation_size=validation_size, random_state=random_state)
    test = splits["svm_test"] | splits["cnn_test"]
    validation = splits["cnn_validation"] - test
    rows = []
    for filename in reference["filename"]:
        split = "test" if filename in test else "validation" if filename in validation else "train"
        rows.append({"source": "gtzan", "filename": filename, "split": split})
    return {"schema_version": 2, "origin": "legacy_svm_cnn_union", "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gtzan", required=True, help="features_30_sec.csv")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest = legacy_manifest(pd.read_csv(args.gtzan))
    with Path(args.output).open("x", encoding="utf-8") as output:
        json.dump(manifest, output, ensure_ascii=False, indent=2)
    for split in ("train", "validation", "test"):
        print(f"{split} : {sum(row['split'] == split for row in manifest['rows'])}")


if __name__ == "__main__":
    main()
