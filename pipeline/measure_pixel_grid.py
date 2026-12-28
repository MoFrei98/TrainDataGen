"""
measure_pixel_grid.py
----------------------
Misst, wie viele "echte" Pixel in den SDXL-Rohbildern überhaupt stecken.

Hintergrund: Ein Pixel-Art-LoRA malt in ein 1024x1024-Bild ein simuliertes
Pixelraster - z.B. 128x128 "Fake-Pixel" à 8x8 echte Pixel. Dieses Raster ist
die eigentliche Informationsmenge im Bild. Eine Zielgröße, die FEINER ist als
dieses Raster, erfindet beim Verkleinern Pixel, die es im Bild nicht gibt: jeder Zielpixel liegt dann teils auf dem einen, teils auf
dem nächsten Fake-Pixel, und genau daraus entstehen die ausgefransten,
viereckigen Treppchen-Muster in den fertigen Sprites.

Das Skript bestimmt die Rasterweite über die Autokorrelation des
Kantenprofils (gleiches Prinzip wie pixelart-cleaner, nur minimal) und
berechnet daraus die passende CROP_SIZE.

Als Raster zählt nur ein echter Gipfel der Autokorrelation (siehe
MIN_PROMINENCE). Die Spalte "Treffer" zeigt, in wie vielen Bildern einer
gefunden wurde. Bei weniger als der Hälfte haben die Bilder kein
durchgehendes Raster, dann ist die Empfehlung nicht belastbar.

Aufruf (im Projektordner, venv aktiv):
    python pipeline/measure_pixel_grid.py                       # nimmt dataset_raw/ auf F:
    python pipeline/measure_pixel_grid.py --raw-dir F:\\ML\\train_data_gen\\dataset_raw
    python pipeline/measure_pixel_grid.py --final-size 64 --per-class 15

Benötigt: Pillow, numpy
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from paths import DATA_DIR  # alle Daten auf F:, nicht auf C:

# Plausibler Suchbereich für die Kantenlänge eines Fake-Pixels, in echten Pixeln.
MIN_BLOCK = 2
MAX_BLOCK = 64
# So weit muss ein Gipfel der Autokorrelation über dem Mittel seiner beiden Nachbarn liegen,
# damit er als Raster zählt. Benachbarte Spalten ähneln sich in jedem Bild, deshalb fällt die
# Kurve ohne Raster einfach ab. Ohne diese Bedingung läge der größte Wert immer bei MIN_BLOCK
# (erster Test am 10.11.2026: 2 px bei allen Klassen, also Empfehlung 128 px).
MIN_PROMINENCE = 0.1
# Unter diesem Anteil an Bildern mit erkennbarem Raster ist die Empfehlung nicht belastbar.
MIN_HIT_RATE = 0.5


def edge_profile(gray: np.ndarray, axis: int) -> np.ndarray:
    """Kantenstärke entlang einer Achse: |Differenz benachbarter Spalten/Zeilen|,
    über die jeweils andere Achse gemittelt. An Fake-Pixel-Grenzen ist sie hoch."""
    diff = np.abs(np.diff(gray, axis=axis))
    return diff.mean(axis=1 - axis)


def dominant_block_size(profile: np.ndarray) -> tuple[int, float]:
    """Stärkste Periode im Kantenprofil via Autokorrelation. (0, 0.0) = kein Raster erkennbar.

    Es zählen nur echte Gipfel: höher als beide Nachbarn und mindestens MIN_PROMINENCE über
    deren Mittel. Unter mehreren Gipfeln gewinnt der höchste."""
    x = profile - profile.mean()
    if x.std() < 1e-9:
        return 0, 0.0
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    if ac[0] <= 0:
        return 0, 0.0
    ac = ac / ac[0]
    hi = min(MAX_BLOCK, len(ac) - 2)
    peaks = [b for b in range(MIN_BLOCK, hi + 1)
             if ac[b] > ac[b - 1] and ac[b] >= ac[b + 1]
             and ac[b] - (ac[b - 1] + ac[b + 1]) / 2 >= MIN_PROMINENCE]
    if not peaks:
        return 0, 0.0
    best = max(peaks, key=lambda b: ac[b])
    return best, float(ac[best])


def measure_image(path: Path) -> tuple[int, float, int]:
    """Gibt (Blockgröße in px, Autokorrelation, Bildbreite) zurück."""
    gray = np.asarray(Image.open(path).convert("L"), dtype=np.float64)
    bx, sx = dominant_block_size(edge_profile(gray, axis=1))
    by, sy = dominant_block_size(edge_profile(gray, axis=0))
    # die Achse mit dem klareren Signal gewinnt
    block, score = (bx, sx) if sx >= sy else (by, sy)
    return block, score, gray.shape[1]


def measure(raw_dir: Path, final_size: int = 64, per_class: int = 12) -> dict:
    """Misst je Klasse die ersten `per_class` Bilder, druckt die Auswertung und gibt sie zurück:
    {"per_class": {klasse: (block, raster, güte, treffer, gemessen)}, "hit_rate", "reliable",
    "median_block", "raster", "crop", "snapped"}. Ohne erkennbares Raster sind median_block, raster
    und crop None. "snapped" ist None, wenn es keine Empfehlung gibt oder sie größer als das Bild ist."""
    class_dirs = [d for d in sorted(raw_dir.iterdir()) if d.is_dir()]
    if not class_dirs:
        raise SystemExit(f"Keine Klassenordner unter {raw_dir} gefunden.")

    measured: dict[str, list[tuple[int, float]]] = defaultdict(list)
    counted: dict[str, int] = {}
    width = 1024

    for class_dir in class_dirs:
        images = sorted(p for p in class_dir.glob("*.png"))[:per_class]
        if not images:
            continue
        counted[class_dir.name] = len(images)
        for path in images:
            block, score, width = measure_image(path)
            if block:
                measured[class_dir.name].append((block, score))

    if not counted:
        raise SystemExit(f"Keine Bilder unter {raw_dir} gefunden.")

    print(f"Bildbreite: {width} px, Zielgröße: {final_size} px\n")
    print(f"{'Klasse':<10} {'Treffer':>8} {'Block':>7} {'Raster':>8} {'Güte':>6}   Bewertung")
    print("-" * 72)

    result = {"per_class": {}}
    all_blocks: list[float] = []
    for class_name, n_images in counted.items():
        values = measured.get(class_name, [])
        hits = f"{len(values)}/{n_images}"
        if not values:
            print(f"{class_name:<10} {hits:>8} {'-':>7} {'-':>8} {'-':>6}   kein Raster erkennbar")
            result["per_class"][class_name] = (None, None, None, 0, n_images)
            continue
        blocks = np.array([b for b, _ in values], dtype=float)
        scores = np.array([s for _, s in values], dtype=float)
        block = float(np.median(blocks))
        raster = width / block           # so viele "echte" Pixel hat das Bild
        all_blocks.extend(blocks.tolist())
        if raster >= final_size * 1.5:
            verdict = "viel Reserve, Downscale unkritisch"
        elif raster >= final_size:
            verdict = "passt"
        else:
            verdict = "ZU GROB -> Zielgröße erfindet Pixel"
        print(f"{class_name:<10} {hits:>8} {block:>6.1f}p {raster:>7.0f}px {np.median(scores):>6.2f}   {verdict}")
        result["per_class"][class_name] = (block, raster, float(np.median(scores)), len(values), n_images)

    total = sum(counted.values())
    hit_rate = len(all_blocks) / total
    result.update(hit_rate=hit_rate, reliable=hit_rate >= MIN_HIT_RATE,
                  median_block=None, raster=None, crop=None, snapped=None)
    print("\n" + "-" * 72)
    print(f"Raster erkannt in {len(all_blocks)} von {total} Bildern ({hit_rate:.0%}).")
    if not all_blocks:
        print("Die Bilder haben kein regelmäßiges Pixelraster. CROP_SIZE nach dem Inhalt wählen")
        print("(Standard 512 px: vier Quadranten, 512 -> 128 -> 64 ganzzahlig).")
        return result

    median_block = float(np.median(all_blocks))
    raster = width / median_block
    crop = int(round(final_size * median_block))
    result.update(median_block=median_block, raster=raster, crop=crop)
    print(f"Median der Treffer: Fake-Pixel ca. {median_block:.1f} px -> "
          f"das {width}er Bild enthält effektiv ca. {raster:.0f}x{raster:.0f} echte Pixel.")
    if not result["reliable"]:
        print(f"  ACHTUNG: Raster nur in {hit_rate:.0%} der Bilder erkennbar (unter {MIN_HIT_RATE:.0%}).")
        print("  Die Bilder haben kein durchgehendes Pixelraster, die Empfehlung unten ist nicht")
        print("  belastbar. CROP_SIZE besser nach dem Inhalt wählen (Standard 512 px).")
    print(f"\nEmpfohlene CROP_SIZE für FINAL_SIZE={final_size}:  {crop} px")
    if crop > width:
        print(f"  ACHTUNG: {crop} px > Bildbreite {width} px. Das Rohbild enthält schlicht")
        print(f"  weniger als {final_size} echte Pixel. Dann entweder FINAL_SIZE auf")
        print(f"  ~{int(raster)} senken oder die Generierung so ändern, dass feinere")
        print("  Strukturen entstehen (niedrigere LORA_SCALE, anderes Checkpoint).")
    else:
        snapped = max(1, round(crop / final_size)) * final_size
        result["snapped"] = snapped
        print(f"  Auf ein ganzzahliges Verhältnis gerundet:         {snapped} px "
              f"({snapped // final_size}x Downscale)")
        print("  Ganzzahliges Verhältnis heißt: jeder Zielpixel mittelt exakt gleich viele")
        print("  Quellpixel - keine halben Fake-Pixel, keine Treppchen-Artefakte.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=DATA_DIR / "dataset_raw")
    parser.add_argument("--final-size", type=int, default=64,
                        help="Zielgröße des Sprites (FINAL_SIZE aus der Parameterzelle)")
    parser.add_argument("--per-class", type=int, default=12,
                        help="wie viele Bilder je Klasse gemessen werden")
    args = parser.parse_args()
    measure(args.raw_dir, args.final_size, args.per_class)


if __name__ == "__main__":
    main()
