"""
grade_colors.py
---------------
Farbangleichung der Rohbilder, damit die Karten im Spiel wie eine Landschaft zusammenpassen.

Der Prompt (COLOR_ANCHOR im Notebook) beschreibt für alle Klassen dieselbe Farbwelt, SDXL hält sich
aber nur ungefähr daran: Gemessen am 07.12.2026 schwankte die mittlere Helligkeit der Wiesen um 3,8
L*-Punkte von Bild zu Bild, die Wiese war knallgrün (Chroma 72), und das Gras ums Haus heller und
gelber als die Wiese. Nebeneinander gelegt wird daraus ein Flickenteppich. Dieses Skript zieht jedes
Bild nach, in CIELAB (Abstände dort entsprechen ungefähr dem, was das Auge sieht):

  1. Sättigung: a* und b* mal SATURATION, für alle Klassen gleich (gegen das knallige Grün).
  2. Farbmittel: L* rückt um STRENGTH × (Ziel − Bildmittel) zum Ziel der Klasse, a* und b* um
     COLOR_STRENGTH × (Ziel − Bildmittel). Ziel ist der Median der Bildmittel dieser Klasse nach
     Schritt 1. Jede Klasse behält ihren Charakter, helle, dunkle und farbstichige Ausreißer rücken
     heran. Der Farbton zieht schwächer als die Helligkeit: Klassen mit zwei Gesichtern (Feld grün
     und golden) würden sonst zu einem Mittelding ohne Farbe.
  3. Kontrast: L* wird um das Bildmittel gestreckt oder gestaucht, Richtung Median-Kontrast der
     Klasse, mit CONTRAST_STRENGTH als Exponent (0 = aus, 1 = genau auf den Median).
  4. Gras: Gras hat in allen Klassen dieselbe Farbe wie das Gras der Wiese (seit 08.12.2026, vorher
     nur beim Haus). Klassen in REFERENCE (Haus, Wald, Feld -> Wiese) messen ihre Graspixel und
     ziehen nur sie (mit STRENGTH auch im Farbton) auf das Wiesengras, mit weichem Übergang am Rand.
     Die Wiese selbst misst nur ihr Gras und zieht es auch im Farbton mit STRENGTH auf ihr Ziel.
  Was als Gras zählt, hängt von der Klasse ab:
  - SUBJECT_CLASSES (Haus): nur Schritt 1 und 4. Dach und Wände behalten ihre Farben, Schritt 3
    entfällt, weil das Gebäude den Kontrast bestimmt.
  - GRASS_HUE_MIN (Feld): feste Untergrenze des Farbtons statt der beweglichen aus crop_cells.py,
    sonst zählt goldener Weizen als Gras.
  - GROUND_CLASSES (Wald): gemessen wird nur die hellere Hälfte der Grünpixel, der Boden zwischen
    den Bäumen. Verschoben werden alle Grünpixel um denselben Betrag, die Bäume bleiben also so viel
    dunkler als der Boden wie vorher.

Gemessen wird auf einer 128-px-Verkleinerung, angewandt auf das volle Bild. Dateinamen, Unterordner
(eine Klasse je Ordner, _rejected/ bleibt außen vor) und die Erzeugungsprotokolle
(generation_params_*.json) werden übernommen, so erkennen crop_cells.py und import-images in
SpriteGen auch im angeglichenen Ordner, welche Klassen nahtlos sind und wie sie entstanden.

Aufruf im Projektordner:
    .venv\\Scripts\\python.exe pipeline\\grade_colors.py                  dataset_raw -> dataset_graded
    .venv\\Scripts\\python.exe pipeline\\grade_colors.py --preview 6      nur Vorher-nachher-Bogen (grading_preview.png)
    .venv\\Scripts\\python.exe pipeline\\grade_colors.py --saturation 0.75 --strength 0.9 --color-strength 0.6

Jeder Lauf gleicht alle Bilder neu an (etwa 15 Minuten für 4 × 1000 Bilder): Das Ziel einer Klasse
hängt von allen ihren Bildern ab, und nach einem neuen Rohlauf tragen neue Bilder dieselben Namen wie
alte. Bilder im Ziel ohne Rohbild (aussortiert, gelöscht) fliegen raus, sonst ist dataset_graded ein
Spiegel von dataset_raw. Ziele und Messwerte vorher und nachher stehen in dataset_graded/grading.json.

Benötigt: Pillow, numpy
"""

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from paths import DATA_DIR

SATURATION = 0.8          # Faktor auf a* und b* für alle Klassen
STRENGTH = 0.8            # Helligkeit: 0 = unverändert, 1 = jedes Bild genau auf dem Ziel der Klasse
COLOR_STRENGTH = 0.5      # Farbton (a*, b*): wie STRENGTH, schwächer, damit Klassen ihre Spielarten behalten
CONTRAST_STRENGTH = 0.5   # 0 = Kontrast unverändert, 1 = jedes Bild genau auf dem Median-Kontrast
REFERENCE = {"haus": "wiese", "wald": "wiese", "feld": "wiese"}   # Klasse -> Klasse, deren Gras das Ziel ist
SUBJECT_CLASSES = ("haus",)     # nur das Gras angleichen, das Motiv behält seine Farben
GRASS_HUE_MIN = {"feld": 65}    # Grad; feste Untergrenze für Gras (Weizen liegt bei 40 bis 55)
GROUND_CLASSES = ("wald",)      # nur die hellere Hälfte der Grünpixel messen (Boden statt Baumkronen)
MEASURE_SIZE = 128        # Auflösung, auf der gemessen wird
MIN_GRASS_SHARE = 0.15    # weniger Gras im Bild: dann zählt das ganze Bild (sonst misst man drei Pixel)
GRASS_FEATHER = 0.006     # weicher Rand der Grasmaske, Anteil der Bildbreite (ca. 6 px bei 1024 px)
PREVIEW_MEASURE = 300     # für --preview: so viele Bilder je Klasse bestimmen das Ziel (schneller)

_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
_M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], dtype=np.float32)
_M_INV = np.linalg.inv(_M).astype(np.float32)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (uint8 oder 0-255) [..., 3] -> CIELAB (D65) [..., 3], float32."""
    c = np.asarray(rgb, dtype=np.float32) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = (c @ _M.T) / _WHITE
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """CIELAB [..., 3] -> sRGB uint8 [..., 3]. Farben außerhalb des sRGB-Raums werden abgeschnitten."""
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * _WHITE
    c = np.clip(xyz @ _M_INV.T, 0, 1)
    c = np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, 12.92 * c)
    return np.clip(np.round(c * 255), 0, 255).astype(np.uint8)


def grass_mask(small: Image.Image, hue_min: float | None = None) -> np.ndarray:
    """Graspixel wie in crop_cells.py (dort für die Suche nach dem Gebäude). Mit hue_min eine feste
    Untergrenze des Farbtons statt der beweglichen, die sich nach dem vorherrschenden Farbton richtet."""
    from crop_cells import GRASS_HUE_MAX, GRASS_SAT_MIN, grass_mask as crop_grass_mask
    if hue_min is None:
        return crop_grass_mask(small)
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32)
    hue = hsv[..., 0] * 360 / 255
    return (hue >= hue_min) & (hue <= GRASS_HUE_MAX) & (hsv[..., 1] / 255 >= GRASS_SAT_MIN)


def measure(path: Path, grass: bool, hue_min: float | None = None, ground: bool = False) -> dict:
    """Farbmittel (L*, a*, b*) des ganzen Bilds und, mit grass, seines Grases; Kontrast (Streuung von L*).

    ground: nur die hellere Hälfte der Graspixel (Boden zwischen dunklen Baumkronen). Zu wenig Gras im Bild
    (unter MIN_GRASS_SHARE): grass_mean ist dann das Mittel des ganzen Bilds.
    """
    small = Image.open(path).convert("RGB").resize((MEASURE_SIZE, MEASURE_SIZE), Image.BOX)
    lab = srgb_to_lab(np.asarray(small))
    pixels = lab.reshape(-1, 3)
    out = {"mean": pixels.mean(0).tolist(), "contrast": float(lab[..., 0].std()), "grass_share": 1.0,
           "grass_mean": None}
    if grass:
        mask = grass_mask(small, hue_min).reshape(-1)
        out["grass_share"] = float(mask.mean())
        grass_pixels = pixels[mask] if out["grass_share"] >= MIN_GRASS_SHARE else pixels
        if ground and out["grass_share"] >= MIN_GRASS_SHARE:
            grass_pixels = grass_pixels[grass_pixels[:, 0] >= np.median(grass_pixels[:, 0])]
        out["grass_mean"] = grass_pixels.mean(0).tolist()
    return out


def class_dirs(folder: Path) -> list[Path]:
    return [d for d in sorted(folder.iterdir()) if d.is_dir() and not d.name.startswith("_")]


def saturated(mean: list[float], saturation: float) -> np.ndarray:
    return np.array([mean[0], mean[1] * saturation, mean[2] * saturation])


def class_targets(stats: dict, saturation: float, reference: dict) -> dict:
    """Ziel je Klasse: Median der Bildmittel nach der Sättigung, Median-Kontrast und das Ziel fürs Gras.

    Die Referenzklasse (Wiese) wird selbst über ihr Gras gemessen, ihr Ziel ist also das typische
    Wiesengras, und genau das bekommt das Gras der Klassen, die auf sie verweisen (Haus, Wald, Feld).
    """
    targets = {}
    grass_based = set(reference.values())
    for cls, per_image in stats.items():
        key = "grass_mean" if cls in grass_based else "mean"
        means = np.array([saturated(s[key] or s["mean"], saturation) for s in per_image.values()])
        targets[cls] = {"mean": np.median(means, 0).tolist(),
                        "contrast": float(np.median([s["contrast"] for s in per_image.values()])),
                        "grass": None, "from": "Gras der Klasse" if cls in grass_based else "Klasse"}
    for cls, ref in reference.items():
        if cls in targets and ref in targets:
            targets[cls] = {**targets[cls], "grass": targets[ref]["mean"], "from": f"Klasse, Gras von {ref}"}
        elif cls in targets:
            print(f"Hinweis: Referenz {ref} für {cls} fehlt, das Gras von {cls} bleibt beim Klassenziel")
    return targets


def grass_weight(image: Image.Image, hue_min: float | None = None) -> np.ndarray:
    """Weiche Grasmaske in voller Auflösung: 1 im Gras, 0 auf dem Gebäude, dazwischen ein schmaler Übergang."""
    from PIL import ImageFilter
    small = image.convert("RGB").resize((MEASURE_SIZE * 2, MEASURE_SIZE * 2), Image.BOX)
    mask = Image.fromarray(grass_mask(small, hue_min).astype(np.uint8) * 255).resize(image.size, Image.BILINEAR)
    mask = mask.filter(ImageFilter.GaussianBlur(max(1.0, GRASS_FEATHER * image.width)))
    return np.asarray(mask, dtype=np.float32)[..., None] / 255.0


def grade(image: Image.Image, stat: dict, target: dict, saturation: float, strength: float, color_strength: float,
          contrast_strength: float, subject: bool = False, base_is_grass: bool = False,
          hue_min: float | None = None) -> Image.Image:
    """Ein Bild angleichen (Schritte 1 bis 4 im Kopf der Datei).

    subject: nur Sättigung und Gras (Haus), das Motiv behält Farben und Kontrast.
    base_is_grass: das Bild wird über sein Gras gemessen (Wiese), der Farbton zieht dann mit strength.
    """
    lab = srgb_to_lab(np.asarray(image.convert("RGB")))
    lab[..., 1:] *= saturation
    grass_ok = stat["grass_mean"] is not None and stat["grass_share"] >= MIN_GRASS_SHARE
    if subject:
        if target["grass"] is not None and grass_ok:
            shift = strength * (np.array(target["grass"]) - saturated(stat["grass_mean"], saturation))
            lab += shift.astype(np.float32) * grass_weight(image, hue_min)
        return Image.fromarray(lab_to_srgb(lab))

    base = saturated(stat["grass_mean"] if base_is_grass and stat["grass_mean"] else stat["mean"], saturation)
    factor = 1.0
    if contrast_strength > 0 and stat["contrast"] > 1e-3:
        factor = (target["contrast"] / stat["contrast"]) ** contrast_strength
        lab[..., 0] = base[0] + (lab[..., 0] - base[0]) * factor
    pull = np.array([strength] * 3 if base_is_grass else [strength, color_strength, color_strength])
    shift = pull * (np.array(target["mean"]) - base)
    lab += shift.astype(np.float32)
    if target["grass"] is not None and grass_ok:
        grass = saturated(stat["grass_mean"], saturation)          # wo das Gras nach Kontrast und Klassenschritt liegt
        grass[0] = base[0] + (grass[0] - base[0]) * factor
        grass += shift
        lab += (strength * (np.array(target["grass"]) - grass)).astype(np.float32) * grass_weight(image, hue_min)
    return Image.fromarray(lab_to_srgb(lab))


def grade_options(cls: str, reference: dict) -> dict:
    """Wie eine Klasse angeglichen wird (siehe grade)."""
    return {"subject": cls in SUBJECT_CLASSES and cls in reference, "base_is_grass": cls in set(reference.values()),
            "hue_min": GRASS_HUE_MIN.get(cls)}


def measure_options(cls: str, reference: dict) -> tuple[bool, float | None, bool]:
    """(grass, hue_min, ground) für measure."""
    return cls in set(reference) | set(reference.values()), GRASS_HUE_MIN.get(cls), cls in GROUND_CLASSES


def _grade_file(job) -> str:
    src, dst, stat, target, saturation, strength, color_strength, contrast_strength, options = job
    graded = grade(Image.open(src), stat, target, saturation, strength, color_strength, contrast_strength, **options)
    tmp = dst.with_suffix(".tmp.png")
    graded.save(tmp)
    tmp.replace(dst)            # nie ein halb geschriebenes Bild unter dem richtigen Namen
    return dst.name


def _measure_job(job):
    path, options = job
    return path, measure(path, *options)


def spread(stats: dict) -> dict:
    """Streuung der Bildmittel einer Klasse: wie verschieden sehen die Bilder im Schnitt aus?"""
    means = np.array([s["mean"] for s in stats.values()])
    chroma = np.hypot(means[:, 1], means[:, 2])
    return {"L_mittel": round(float(means[:, 0].mean()), 1), "L_streuung": round(float(means[:, 0].std()), 2),
            "chroma_mittel": round(float(chroma.mean()), 1),
            "farbstreuung": round(float(np.linalg.norm(means - means.mean(0), axis=1).mean()), 2)}


def preview_sheet(rows: list[tuple[str, list[Image.Image], list[Image.Image]]], path: Path, thumb: int = 160) -> None:
    """Je Klasse zwei Zeilen: vorher, nachher (als 64-px-Sprite, wie es im Spiel ankommt)."""
    cols = max(len(before) for _, before, _ in rows)
    label_w, gap = 90, 4
    sheet = Image.new("RGB", (label_w + cols * (thumb + gap), len(rows) * 2 * (thumb + gap)), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    y = 0
    for cls, before, after in rows:
        for label, images in (("vorher", before), ("nachher", after)):
            draw.text((6, y + thumb // 2 - 6), f"{cls}\n{label}", fill=(235, 235, 235))
            for i, img in enumerate(images):
                q = img.crop((0, 0, img.width // 2, img.height // 2)).resize((64, 64), Image.BOX)
                sheet.paste(q.resize((thumb, thumb), Image.NEAREST), (label_w + i * (thumb + gap), y))
            y += thumb + gap
    sheet.save(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DATA_DIR / "dataset_raw")
    ap.add_argument("--output", type=Path, default=DATA_DIR / "dataset_graded")
    ap.add_argument("--saturation", type=float, default=SATURATION)
    ap.add_argument("--strength", type=float, default=STRENGTH, help="Helligkeit zum Ziel der Klasse, 0 bis 1")
    ap.add_argument("--color-strength", type=float, default=COLOR_STRENGTH, help="Farbton zum Ziel der Klasse, 0 bis 1")
    ap.add_argument("--contrast-strength", type=float, default=CONTRAST_STRENGTH)
    ap.add_argument("--reference", default=json.dumps(REFERENCE),
                    help='JSON, Klasse -> Klasse, deren Gras das Ziel ist. Standard {"haus": "wiese", "wald": '
                         '"wiese", "feld": "wiese"}, "{}" = aus')
    ap.add_argument("--preview", type=int, default=0, metavar="N",
                    help="nur einen Vorher-nachher-Bogen mit N Bildern je Klasse schreiben (grading_preview.png)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")
    reference = json.loads(args.reference)

    if args.output.drive.upper() == "C:":
        raise SystemExit("Der Zielordner liegt auf C:, Daten gehören auf F:.")
    dirs = class_dirs(args.input)
    if not dirs:
        raise SystemExit(f"Keine Klassenordner unter {args.input}")

    # 1) messen
    files = {d.name: sorted(d.glob("*.png")) for d in dirs}
    if args.preview:   # das Ziel aus einer Stichprobe, das reicht zum Ansehen
        rng = np.random.default_rng(1)
        files = {cls: sorted(paths[i] for i in rng.choice(len(paths), min(PREVIEW_MEASURE, len(paths)), replace=False))
                 for cls, paths in files.items()}
    jobs = [(p, measure_options(cls, reference)) for cls, paths in files.items() for p in paths]
    print(f"Messe {len(jobs)} Bilder in {len(dirs)} Klassen ...")
    with ProcessPoolExecutor(args.workers) as pool:
        measured = dict(pool.map(_measure_job, jobs, chunksize=16))
    stats = {cls: {p.name: measured[p] for p in paths} for cls, paths in files.items()}

    targets = class_targets(stats, args.saturation, reference)

    def job_for(cls: str, src: Path, dst: Path):
        return (src, dst, stats[cls][src.name], targets[cls], args.saturation, args.strength, args.color_strength,
                args.contrast_strength, grade_options(cls, reference))

    # 2a) nur Vorschau
    if args.preview:
        rows = []
        rng = np.random.default_rng(0)
        for cls, paths in files.items():
            pick = [paths[i] for i in rng.choice(len(paths), size=min(args.preview, len(paths)), replace=False)]
            before = [Image.open(p).convert("RGB") for p in pick]
            after = [grade(b, stats[cls][p.name], targets[cls], args.saturation, args.strength, args.color_strength,
                           args.contrast_strength, **grade_options(cls, reference)) for b, p in zip(before, pick)]
            rows.append((cls, before, after))
        out = args.output.parent / "grading_preview.png"
        preview_sheet(rows, out)
        print(f"Vorschau: {out}")
        return 0

    # 2b) angleichen und schreiben
    args.output.mkdir(parents=True, exist_ok=True)
    for log in sorted(args.input.glob("generation_params_*.json")) + sorted(args.input.glob("params.json")):
        shutil.copy2(log, args.output / log.name)
    todo, stale = [], []
    for cls, paths in files.items():
        (args.output / cls).mkdir(exist_ok=True)
        names = {src.name for src in paths}
        stale += [old for old in (args.output / cls).glob("*.png") if old.name not in names]
        todo += [job_for(cls, src, args.output / cls / src.name) for src in paths]
    for old in stale:
        old.unlink()
    print(f"Gleiche {len(todo)} Bilder an" + (f", {len(stale)} ohne Rohbild entfernt" if stale else "") + " ...")
    done = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for _ in pool.map(_grade_file, todo, chunksize=8):
            done += 1
            if done % 200 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)}")

    # 3) nachher messen und protokollieren
    with ProcessPoolExecutor(args.workers) as pool:
        after_jobs = [(args.output / cls / p.name, measure_options(cls, reference))
                      for cls, paths in files.items() for p in paths]
        after = dict(pool.map(_measure_job, after_jobs, chunksize=16))
    report = {"input": str(args.input), "output": str(args.output), "saturation": args.saturation,
              "strength": args.strength, "color_strength": args.color_strength,
              "contrast_strength": args.contrast_strength, "reference": reference,
              "subject_classes": list(SUBJECT_CLASSES), "grass_hue_min": GRASS_HUE_MIN,
              "ground_classes": list(GROUND_CLASSES), "measure_size": MEASURE_SIZE, "targets": targets, "classes": {}}
    print(f"\n{'Klasse':6s} {'':8s} {'L':>5s} {'L-Streuung':>10s} {'Chroma':>6s} {'Farbstreuung':>12s}")
    for cls, paths in files.items():
        before = spread(stats[cls])
        after_cls = spread({p.name: after[args.output / cls / p.name] for p in paths})
        report["classes"][cls] = {"bilder": len(paths), "vorher": before, "nachher": after_cls}
        for label, s in (("vorher", before), ("nachher", after_cls)):
            print(f"{cls:6s} {label:8s} {s['L_mittel']:5.1f} {s['L_streuung']:10.2f} {s['chroma_mittel']:6.1f} "
                  f"{s['farbstreuung']:12.2f}")
    (args.output / "grading.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nProtokoll: {args.output / 'grading.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
