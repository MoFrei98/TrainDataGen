"""
organize_dataset.py
--------------------
Nimmt das kuratierte Set (nach curate_tiles.py apply, d.h. _rejected-Bilder
sind schon aus den Klassenordnern entfernt) und baut daraus die zwei
Zielstrukturen für deine beiden Modelle:

  GAN-Baseline (cDCGAN):   gan_dataset/<klasse>/*.png        (32x32)
  LoRA-Finetuning (SD1.5): lora_dataset/images/*.png
                           lora_dataset/metadata.jsonl        (128x128 + Captions)

Hinweis zur Auflösung: Diffusionsmodelle lernen auf 32x32 praktisch nichts
Brauchbares (zu wenig räumliche Auflösung für die UNet-Downsampling-Stufen).
Darum nutzt das LoRA-Finetuning hier die 128x128-Zwischenstufe als
Trainingsauflösung - exakt die Auflösung, die laut deinen Scope-Entscheidungen
auch bei der Inferenz erzeugt (und danach auf 32x32 heruntergerechnet) wird.
Die GAN-Baseline bekommt direkt die finalen 32x32-Bilder.

Passe CLASS_DESCRIPTIONS unten an, falls du andere Caption-Formulierungen willst -
die Captions bestimmen, mit welchem Prompt du das fertige LoRA später ansteuerst.
"""

import argparse
import json
import shutil
from pathlib import Path

STYLE_SUFFIX = "pixel art, top-down rpg tile, 32x32 sprite, retro game asset"

CLASS_DESCRIPTIONS = {
    "wald": "forest ground tile, trees",
    "dorf": "village ground tile, path",
    "wasser": "water tile, pond or river",
    "wiese": "grass meadow tile",
    "feld": "farmland field tile",
    "haus": "house rooftop tile",
}


def build_gan_dataset(src_32: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for class_dir in sorted(src_32.iterdir()):
        if not class_dir.is_dir():
            continue
        dest = out_dir / class_dir.name
        dest.mkdir(parents=True, exist_ok=True)
        for img_path in sorted(class_dir.glob("*.png")):
            shutil.copy2(img_path, dest / img_path.name)
            total += 1
    print(f"GAN-Dataset: {total} Bilder -> {out_dir}")


def build_lora_dataset(src_128: Path, out_dir: Path) -> None:
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    metadata_lines = []
    total = 0
    for class_dir in sorted(src_128.iterdir()):
        if not class_dir.is_dir():
            continue
        description = CLASS_DESCRIPTIONS.get(class_dir.name)
        if description is None:
            print(f"WARNUNG: keine Caption-Beschreibung für Klasse '{class_dir.name}' - wird übersprungen")
            continue

        caption = f"{description}, {STYLE_SUFFIX}"
        for img_path in sorted(class_dir.glob("*.png")):
            shutil.copy2(img_path, images_dir / img_path.name)
            metadata_lines.append(json.dumps({
                "file_name": f"images/{img_path.name}",
                "text": caption,
            }, ensure_ascii=False))
            total += 1

    (out_dir / "metadata.jsonl").write_text("\n".join(metadata_lines) + "\n", encoding="utf-8")
    print(f"LoRA-Dataset: {total} Bilder -> {out_dir} (metadata.jsonl geschrieben)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-32", type=Path, default=Path("dataset_32"))
    parser.add_argument("--src-128", type=Path, default=Path("dataset_128"))
    parser.add_argument("--gan-out", type=Path, default=Path("gan_dataset"))
    parser.add_argument("--lora-out", type=Path, default=Path("lora_dataset"))
    args = parser.parse_args()

    build_gan_dataset(args.src_32, args.gan_out)
    build_lora_dataset(args.src_128, args.lora_out)


if __name__ == "__main__":
    main()
