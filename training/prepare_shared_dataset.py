"""Create a common, auditable split for the mixed SVM and CNN."""

import argparse
import json
from pathlib import Path

from training.shared_dataset import check_no_leakage, prepare_manifest
from training.svm.train_model_features import _production_from_manifest, _read_csv, _s3_object


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gtzan", required=True)
    production_input = parser.add_mutually_exclusive_group(required=True)
    production_input.add_argument("--production")
    production_input.add_argument("--production-manifest")
    parser.add_argument("--gtzan-images", help="CSV optionnel : filename,label,harmo_path,percu_path")
    parser.add_argument("--production-images", help="CSV images associé à --production")
    parser.add_argument("--gtzan-image-base", required=True)
    parser.add_argument("--production-image-base", help="Racine des clés images associée à --production")
    parser.add_argument("--output", required=True)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--validation-size", type=float, default=0.2, help="Fraction du train initial")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--previous-manifest", help="Manifeste du précédent entraînement : ses partitions sont conservées")
    args = parser.parse_args()
    previous_manifest = None
    if args.previous_manifest:
        previous_manifest = json.loads(Path(args.previous_manifest).read_text(encoding="utf-8"))
    reference = _read_csv(args.gtzan)
    if args.gtzan_images:
        gtzan_images = _read_csv(args.gtzan_images)
    else:
        gtzan_images = reference[["filename", "label"]].copy()
        names = gtzan_images["filename"].str.replace(".wav", ".png", regex=False).str.replace(".0", "0", regex=False)
        gtzan_images["harmo_path"] = "img_harmo/" + gtzan_images["label"] + "/" + names
        gtzan_images["percu_path"] = "img_percu/" + gtzan_images["label"] + "/" + names
    if args.production_manifest:
        if args.production_images or args.production_image_base:
            parser.error("--production-manifest ne peut pas être combiné avec les options images production")
        production, published = _production_from_manifest(args.production_manifest)
        bucket, _ = _s3_object(args.production_manifest)
        image_key = published["images"]
        if not image_key.startswith("MUSIC_PROD/images/catalogs/") or not image_key.endswith(".csv"):
            raise ValueError("Clé de catalogue images invalide dans le manifeste")
        production_images = _read_csv(f"s3://{bucket}/{image_key}")
        production_base = f"s3://{bucket}"
    else:
        if not args.production_images or not args.production_image_base:
            parser.error("--production exige --production-images et --production-image-base")
        production = _read_csv(args.production)
        production_images = _read_csv(args.production_images)
        production_base = args.production_image_base
    manifest = prepare_manifest(
        reference, production, gtzan_images,
        production_images, gtzan_base=args.gtzan_image_base,
        production_base=production_base, test_size=args.test_size,
        validation_size=args.validation_size, random_state=args.random_state,
        previous_manifest=previous_manifest,
    )
    if previous_manifest:
        check_no_leakage(manifest, previous_manifest)
    with Path(args.output).open("x", encoding="utf-8") as output:
        json.dump(manifest, output, ensure_ascii=False, indent=2)
    for split in ("train", "validation", "test", "excluded"):
        print(f"{split} : {sum(row['split'] == split for row in manifest['rows'])}")


if __name__ == "__main__":
    main()
