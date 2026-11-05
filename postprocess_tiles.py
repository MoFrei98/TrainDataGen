"""
postprocess_tiles.py
---------------------
Verwandelt die rohen SDXL-Generierungen (1024x1024, "falsches" Pixel-Art-
Aussehen mit weichen Kanten) in echte, stilkonsistente Pixel-Art-Kacheln.

Pipeline pro Bild:
  1024x1024 (roh)
      --BOX-Downsample-->      128x128   (glättet das "Fake-Pixel"-Rauschen
                                           der Diffusion weg, siehe unten)
      --Quantisierung-------->  128x128   (auf EINE gemeinsame Farbpalette
                                           für das ganze Dataset -> Stilkonsistenz)
      --Nearest-Neighbor----->  32x32     (exakt der Schritt, den du laut
                                           design-decisions-and-tools.md auch
                                           bei der Modell-Inferenz einsetzt,
                                           damit Trainingsdaten und spätere
                                           Modell-Ausgaben denselben
                                           Downscale-Pfad durchlaufen)

Warum BOX statt Nearest-Neighbor für den ERSTEN Downscale-Schritt?
SDXL-Generierungen im "Pixel-Art-Stil" haben kein echtes, exakt ausgerichtetes
Pixelraster - die "Pixelblöcke" sind leicht unregelmäßig in Größe und Position.
Ein direkter Nearest-Neighbor-Downscale von 1024 auf 32 würde an zufälligen
Stellen in diese unregelmäßigen Blöcke hineingreifen und ein verrauschtes
Ergebnis liefern. Ein großflächiger BOX-Downsample (Flächenmittelwert) auf eine
Zwischengröße mittelt dieses Rauschen zuerst sauber heraus. Für noch
schärfere/präzisere Ergebnisse (echte Pixelraster-Erkennung) siehe die
Alternativen in README.md (pixelart-cleaner, pixeldetector) - bewusst nicht
in dieses Skript übernommen, u.a. wegen der GPL-3.0-Lizenz von pixelart-cleaner
(für dein eigenes Repo relevant, falls du den Code direkt einbindest statt nur
als externes Tool aufzurufen).

Benötigt: Pillow, numpy
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


INTERMEDIATE_SIZE = 128
FINAL_SIZE = 32
DEFAULT_PALETTE_COLORS = 32
PALETTE_SAMPLE_SIZE = 60  # wie viele Rohbilder zur Palettenberechnung herangezogen werden


def build_shared_palette(raw_dir: Path, num_colors: int, sample_size: int) -> Image.Image:
    """Baut EINE gemeinsame Palette aus einer Stichprobe über alle Klassen,
    damit am Ende alle Kacheln aus demselben Farbraum stammen."""
    all_images = sorted(raw_dir.rglob("*.png"))
    if not all_images:
        raise SystemExit(f"Keine PNGs unter {raw_dir} gefunden.")

    rng = np.random.default_rng(42)
    sample_indices = rng.choice(len(all_images), size=min(sample_size, len(all_images)), replace=False)
    sample = [all_images[i] for i in sample_indices]

    # Alle Stichproben-Bilder nebeneinander in eine große Collage packen und
    # DARAUF die Median-Cut-Quantisierung laufen lassen -> repräsentative,
    # gemeinsame Palette statt einer Palette nur aus einem einzelnen Bild.
    thumb_size = 64
    cols = 10
    rows = (len(sample) + cols - 1) // cols
    collage = Image.new("RGB", (cols * thumb_size, rows * thumb_size))
    for i, path in enumerate(sample):
        img = Image.open(path).convert("RGB").resize((thumb_size, thumb_size), Image.BOX)
        x, y = (i % cols) * thumb_size, (i // cols) * thumb_size
        collage.paste(img, (x, y))

    palette_image = collage.quantize(colors=num_colors, method=Image.Quantize.MEDIANCUT)
    return palette_image


def process_image(path: Path, palette_image: Image.Image) -> tuple[Image.Image, Image.Image]:
    raw = Image.open(path).convert("RGB")

    mid = raw.resize((INTERMEDIATE_SIZE, INTERMEDIATE_SIZE), Image.BOX)
    mid_quantized = mid.quantize(palette=palette_image, dither=Image.Dither.NONE).convert("RGB")

    final = mid_quantized.resize((FINAL_SIZE, FINAL_SIZE), Image.NEAREST)
    return mid_quantized, final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("dataset_raw"))
    parser.add_argument("--out-128", type=Path, default=Path("dataset_128"))
    parser.add_argument("--out-32", type=Path, default=Path("dataset_32"))
    parser.add_argument("--palette-colors", type=int, default=DEFAULT_PALETTE_COLORS)
    parser.add_argument("--palette-sample", type=int, default=PALETTE_SAMPLE_SIZE)
    parser.add_argument("--save-palette-preview", type=Path, default=Path("shared_palette_preview.png"),
                         help="Speichert die ermittelte Palette als Bild zur Kontrolle.")
    args = parser.parse_args()

    print("Berechne gemeinsame Farbpalette ...")
    palette_image = build_shared_palette(args.raw_dir, args.palette_colors, args.palette_sample)
    if args.save_palette_preview:
        preview = palette_image.convert("RGB").resize((512, 64), Image.NEAREST)
        preview.save(args.save_palette_preview)
        print(f"Palette-Vorschau gespeichert: {args.save_palette_preview}")

    class_dirs = [d for d in sorted(args.raw_dir.iterdir()) if d.is_dir()]
    for class_dir in class_dirs:
        out_128_dir = args.out_128 / class_dir.name
        out_32_dir = args.out_32 / class_dir.name
        out_128_dir.mkdir(parents=True, exist_ok=True)
        out_32_dir.mkdir(parents=True, exist_ok=True)

        images = sorted(class_dir.glob("*.png"))
        for i, path in enumerate(images):
            mid, final = process_image(path, palette_image)
            mid.save(out_128_dir / path.name)
            final.save(out_32_dir / path.name)
            print(f"[{class_dir.name}] {i + 1}/{len(images)} -> {path.name}")


if __name__ == "__main__":
    main()
