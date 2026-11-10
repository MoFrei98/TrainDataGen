"""
postprocess_tiles.py
---------------------
Verwandelt die rohen SDXL-Generierungen (1024x1024, "falsches" Pixel-Art-
Aussehen mit weichen Kanten) in echte, stilkonsistente Pixel-Art-Sprites in
Wabenform, wie sie das Spiel DorfGen und die Trainer in SpriteGenLM erwarten.

Eingang sind entweder die Ausschnitte aus crop_cells.py (512x512, beim Haus 512
bis 1024 px; Standard im Notebook, hier per --raw-dir
F:\\ML\\train_data_gen\\dataset_cropped) oder die ganzen Rohbilder (1024x1024,
Standard dieses Skripts). Der erste Schritt rechnet alle per BOX auf 128 px.

Pipeline pro Bild:
  1024x1024 (roh) bzw. 512x512 bis 1024x1024 (Ausschnitt)
      --BOX-Downsample-->      128x128   (glättet das "Fake-Pixel"-Rauschen
                                           der Diffusion weg, siehe unten)
      --Quantisierung-------->  128x128   (auf EINE gemeinsame Farbpalette
                                           für das ganze Dataset -> Stilkonsistenz)
      --Nearest-Neighbor----->  64x64     (Raster-Snap wie im Forschungsdesign,
                                           damit Trainingsdaten und spätere
                                           Modell-Ausgaben denselben
                                           Downscale-Pfad durchlaufen)
      --Wabenmaske----------->  64x64     (Sechseck mit Spitze oben, außerhalb
                                           durchsichtig + Hintergrundfarbe)

Warum BOX statt Nearest-Neighbor für den ERSTEN Downscale-Schritt?
SDXL-Generierungen im "Pixel-Art-Stil" haben kein echtes, exakt ausgerichtetes
Pixelraster - die "Pixelblöcke" sind leicht unregelmäßig in Größe und Position.
Ein direkter Nearest-Neighbor-Downscale von 1024 auf 64 würde an zufälligen
Stellen in diese unregelmäßigen Blöcke hineingreifen und ein verrauschtes
Ergebnis liefern. Ein großflächiger BOX-Downsample (Flächenmittelwert) auf eine
Zwischengröße mittelt dieses Rauschen zuerst sauber heraus.

Warum über 128 px und nicht direkt BOX auf 64 px?
Ein Vergleich am 09.11.2026 hat gezeigt: Direkt auf 64 px wirkt ruhiger, aber
Konturen und Glanzlichter verblassen. Der Weg über 128 px behält mehr Kontrast.

Für noch schärfere/präzisere Ergebnisse (echte Pixelraster-Erkennung) siehe die
Alternativen in README.md (pixelart-cleaner, pixeldetector) - bewusst nicht
in dieses Skript übernommen, u.a. wegen der GPL-3.0-Lizenz von pixelart-cleaner
(für dein eigenes Repo relevant, falls du den Code direkt einbindest statt nur
als externes Tool aufzurufen).

Benötigt: Pillow, numpy
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from paths import DATA_DIR  # alle Daten auf F:, nicht auf C:


INTERMEDIATE_SIZE = 128
FINAL_SIZE = 64
DEFAULT_PALETTE_COLORS = 32
PALETTE_SAMPLE_SIZE = 60  # wie viele Rohbilder zur Palettenberechnung herangezogen werden

HEX_MASK = True                # Sprite in Wabenform bringen
BACKGROUND = (255, 0, 255)     # Farbe außerhalb der Wabe, wie SpriteGenLM configs/data.yaml

# Breite (Kante zu Kante) je Höhe (Spitze zu Spitze), wie HexGeometry.WidthPerHeight in DorfGen
WIDTH_PER_HEIGHT = math.sqrt(3) / 2


def hex_mask(width: int, height: int) -> np.ndarray:
    """Pixel [height, width] (bool), die die größte mittige Wabe mit Spitze oben mit einer Fläche berühren.

    Gleiche Geometrie wie SpriteGenLM (spritegen/data/hexify.py) und das Spiel (HexGeometry.cs):
    Bei 64x64 px ist die Wabe 64 px hoch und 55,4 px breit, 2764 von 4096 Pixeln gehören dazu.
    Wabe und Pixel sind konvex und überlappen genau dann, wenn sich ihre Projektionen auf jede
    Kantennormale beider Formen überlappen (Trennachsensatz).
    """
    hex_height = min(height, width / WIDTH_PER_HEIGHT)
    radius = hex_height / 2
    apothem = radius * WIDTH_PER_HEIGHT
    x0 = np.arange(width)[None, :] - width / 2
    y0 = np.arange(height)[:, None] - height / 2
    x1, y1 = x0 + 1, y0 + 1
    inside = (x1 > -apothem) & (x0 < apothem) & (y1 > -radius) & (y0 < radius)
    for ny in (WIDTH_PER_HEIGHT, -WIDTH_PER_HEIGHT):
        low = 0.5 * x0 + np.minimum(ny * y0, ny * y1)
        high = 0.5 * x1 + np.maximum(ny * y0, ny * y1)
        inside &= (high > -apothem) & (low < apothem)
    return inside


def apply_hex(image: Image.Image, background: tuple[int, int, int]) -> Image.Image:
    """Wabe ausschneiden: außerhalb Alpha 0, und jedes durchsichtige Pixel trägt die Farbe `background`."""
    rgba = np.array(image.convert("RGBA"))
    rgba[..., 3][~hex_mask(image.width, image.height)] = 0
    rgba[rgba[..., 3] == 0, :3] = background
    return Image.fromarray(rgba, "RGBA")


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


def palette_colors(palette_image: Image.Image) -> list[tuple[int, int, int]]:
    """Die tatsächlich benutzten Farben der Palette als RGB-Tupel."""
    flat = palette_image.getpalette()
    used = sorted(index for _, index in palette_image.getcolors())
    return [tuple(flat[3 * i:3 * i + 3]) for i in used]


def palette_swatch(colors: list[tuple[int, int, int]], cell: int = 32, per_row: int = 16) -> Image.Image:
    """Farbfeld zur Kontrolle: ein Quadrat je Palettenfarbe."""
    swatch = Image.new("RGB", (cell * min(len(colors), per_row), cell * ((len(colors) + per_row - 1) // per_row)))
    for k, c in enumerate(colors):
        x, y = (k % per_row) * cell, (k // per_row) * cell
        swatch.paste(c, (x, y, x + cell, y + cell))
    return swatch


def process_image(path: Path, palette_image: Image.Image) -> tuple[Image.Image, Image.Image]:
    raw = Image.open(path).convert("RGB")

    mid = raw.resize((INTERMEDIATE_SIZE, INTERMEDIATE_SIZE), Image.BOX)
    mid_quantized = mid.quantize(palette=palette_image, dither=Image.Dither.NONE).convert("RGB")

    final = mid_quantized.resize((FINAL_SIZE, FINAL_SIZE), Image.NEAREST)
    if HEX_MASK:
        final = apply_hex(final, BACKGROUND)
    return mid_quantized, final


def main() -> None:
    global HEX_MASK
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DATA_DIR / "dataset_raw")
    parser.add_argument("--out-mid", type=Path, default=DATA_DIR / f"dataset_{INTERMEDIATE_SIZE}",
                         help="Zwischenstufe nach BOX-Downsample und Palette")
    parser.add_argument("--out-final", type=Path, default=DATA_DIR / f"dataset_{FINAL_SIZE}",
                         help="fertige Sprites (Wabe)")
    parser.add_argument("--palette-colors", type=int, default=DEFAULT_PALETTE_COLORS)
    parser.add_argument("--palette-sample", type=int, default=PALETTE_SAMPLE_SIZE)
    parser.add_argument("--no-hex", action="store_true", help="quadratische Sprites ohne Wabenmaske")
    parser.add_argument("--save-palette-preview", type=Path, default=DATA_DIR / "shared_palette_preview.png",
                         help="Speichert die ermittelte Palette als Farbfeld zur Kontrolle.")
    parser.add_argument("--save-palette-json", type=Path, default=DATA_DIR / "shared_palette.json",
                         help="Speichert die Palettenfarben als Hex-Liste (z.B. für die Paletten-Treue).")
    args = parser.parse_args()
    HEX_MASK = not args.no_hex

    print("Berechne gemeinsame Farbpalette ...")
    palette_image = build_shared_palette(args.raw_dir, args.palette_colors, args.palette_sample)
    colors = palette_colors(palette_image)
    if args.save_palette_preview:
        palette_swatch(colors).save(args.save_palette_preview)
        print(f"Palette-Vorschau gespeichert: {args.save_palette_preview} ({len(colors)} Farben)")
    if args.save_palette_json:
        args.save_palette_json.write_text(json.dumps(["#%02x%02x%02x" % c for c in colors], indent=1),
                                          encoding="utf-8")

    class_dirs = [d for d in sorted(args.raw_dir.iterdir()) if d.is_dir()]
    for class_dir in class_dirs:
        out_mid_dir = args.out_mid / class_dir.name
        out_final_dir = args.out_final / class_dir.name
        out_mid_dir.mkdir(parents=True, exist_ok=True)
        out_final_dir.mkdir(parents=True, exist_ok=True)

        images = sorted(class_dir.glob("*.png"))
        for i, path in enumerate(images):
            mid, final = process_image(path, palette_image)
            mid.save(out_mid_dir / path.name)
            final.save(out_final_dir / path.name)
            print(f"[{class_dir.name}] {i + 1}/{len(images)} -> {path.name}")


if __name__ == "__main__":
    main()
