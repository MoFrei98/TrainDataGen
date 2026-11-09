"""
organize_dataset.py
--------------------
Nimmt das kuratierte Set (nach curate_tiles.py apply, d.h. _rejected-Bilder
sind schon aus den Klassenordnern entfernt) und baut daraus:

  hex_dataset/<klasse>/*.png       64x64-Waben (RGBA, außerhalb durchsichtig und in
                                   der Hintergrundfarbe). Genau das Format von
                                   SpriteGenLM data/hex/train, das dort der
                                   cDCGAN- UND der LoRA-Trainer lesen (der
                                   LoRA-Trainer vergrößert selbst x8 auf 512 px).
  lora_dataset/images/*.png        dieselben Sprites, x8 per Nearest auf 512 px,
                                   auf der Hintergrundfarbe (RGB)
  lora_dataset/metadata.jsonl      eine Caption je Bild (Hugging-Face-imagefolder),
                                   für LoRA-Trainer außerhalb von SpriteGenLM

Beide Modelle bekommen damit dieselben Sprites (Fairness-Protokoll im
Forschungsdesign). Die Captions sind wie in SpriteGenLM configs/lora.yaml ein
fester Stil-Token plus Klassenwort, damit das LoRA nur die Klasse als
Information bekommt - genau wie das Label beim GAN.
"""

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image

import postprocess_tiles as pp
from paths import DATA_DIR  # alle Daten auf F:, nicht auf C:

# Wie SpriteGenLM configs/lora.yaml: englische Wörter, weil SD 1.5 sie kennt
CAPTIONS = {
    "wiese": "pixeltile, meadow",
    "wald": "pixeltile, forest",
    "feld": "pixeltile, farmland",
    "haus": "pixeltile, house",
}
LORA_UPSCALE = 8   # 64-px-Sprite -> 512 px, jedes Sprite-Pixel ein 8x8-Block (wie model.upscale in lora.yaml)


def build_hex_dataset(src: Path, out_dir: Path) -> None:
    """Kopiert die fertigen Sprites klassenweise, ohne _rejected/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for class_dir in sorted(src.iterdir()):
        if not class_dir.is_dir():
            continue
        dest = out_dir / class_dir.name
        dest.mkdir(parents=True, exist_ok=True)
        for img_path in sorted(class_dir.glob("*.png")):
            shutil.copy2(img_path, dest / img_path.name)
            total += 1
    print(f"Hex-Dataset (GAN + LoRA in SpriteGenLM): {total} Bilder -> {out_dir}")


def to_lora_image(path: Path, upscale: int) -> Image.Image:
    """Sprite auf die Hintergrundfarbe legen und pixelgenau vergrößern."""
    sprite = Image.open(path).convert("RGBA")
    flat = Image.new("RGB", sprite.size, tuple(pp.BACKGROUND))
    flat.paste(sprite, mask=sprite.split()[3])
    return flat.resize((sprite.width * upscale, sprite.height * upscale), Image.NEAREST)


def build_lora_dataset(src: Path, out_dir: Path, upscale: int = LORA_UPSCALE) -> None:
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    metadata_lines = []
    total = 0
    for class_dir in sorted(src.iterdir()):
        if not class_dir.is_dir():
            continue
        caption = CAPTIONS.get(class_dir.name)
        if caption is None:
            print(f"WARNUNG: keine Caption für Klasse '{class_dir.name}' - wird übersprungen")
            continue

        for img_path in sorted(class_dir.glob("*.png")):
            to_lora_image(img_path, upscale).save(images_dir / img_path.name)
            metadata_lines.append(json.dumps({
                "file_name": f"images/{img_path.name}",
                "text": caption,
            }, ensure_ascii=False))
            total += 1

    (out_dir / "metadata.jsonl").write_text("\n".join(metadata_lines) + "\n", encoding="utf-8")
    print(f"LoRA-Export: {total} Bilder ({upscale}x) -> {out_dir} (metadata.jsonl geschrieben)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DATA_DIR / f"dataset_{pp.FINAL_SIZE}",
                         help="fertige, kuratierte Sprites (Ausgabe von postprocess_tiles.py)")
    parser.add_argument("--hex-out", type=Path, default=DATA_DIR / "hex_dataset")
    parser.add_argument("--lora-out", type=Path, default=DATA_DIR / "lora_dataset")
    parser.add_argument("--lora-upscale", type=int, default=LORA_UPSCALE)
    parser.add_argument("--no-lora", action="store_true", help="nur hex_dataset bauen")
    args = parser.parse_args()

    build_hex_dataset(args.src, args.hex_out)
    if not args.no_lora:
        build_lora_dataset(args.src, args.lora_out, args.lora_upscale)


if __name__ == "__main__":
    main()
