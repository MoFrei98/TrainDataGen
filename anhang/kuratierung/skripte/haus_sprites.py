"""Alle Haus-Sprites so ausschneiden wie import-images (Motivausschnitt, Raster-Snap auf 64 px, ohne Palette) und als
Bögen zu je 200 ablegen. Schreibt dazu haus_boxen.csv (Datei, Ausschnittgröße, Lage).
Aufruf (SpriteGenLM-venv): python haus_sprites.py <dataset_graded> <out_dir>
"""
import csv
import sys
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont

from spritegen.data.image_import import Crop, make_sprite, subject_box

src, out = Path(sys.argv[1]), Path(sys.argv[2])
cfg = yaml.safe_load(Path("F:/Projects/PycharmProjects/SpriteGenLM/configs/import.yaml").read_text(encoding="utf-8"))["crop"]
args = {"threshold": float(cfg["subject_threshold"]), "margin": float(cfg["subject_margin"]),
        "sizes": tuple(cfg["subject_sizes"])}
files = sorted((src / "haus").glob("*.png"))
rows, sprites = [], []
for p in files:
    with Image.open(p) as im:
        im.load()
        box = subject_box(im, **args)
        sprite = make_sprite(im, Crop("haus", p, 0, box), 64) if box else None
    rows.append({"datei": f"haus/{p.name}", "groesse": (box[2] - box[0]) if box else 0,
                 "links": box[0] if box else -1, "oben": box[1] if box else -1})
    sprites.append((p.stem.split("_")[1], sprite))
with (out / "haus_boxen.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

S, COLS, PER, LABEL = 96, 20, 200, 13
try:
    font = ImageFont.truetype("arial.ttf", 11)
except OSError:
    font = ImageFont.load_default()
for k in range(0, len(sprites), PER):
    chunk = sprites[k:k + PER]
    n_rows = (len(chunk) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * S, n_rows * (S + LABEL)), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for i, (seed, sp) in enumerate(chunk):
        x, y = (i % COLS) * S, (i // COLS) * (S + LABEL)
        d.text((x + 2, y), seed, fill=(235, 235, 235), font=font)
        if sp is None:
            d.text((x + 10, y + 40), "kein Motiv", fill=(255, 120, 120), font=font)
        else:
            sheet.paste(Image.fromarray(sp).resize((S, S), Image.NEAREST), (x, y + LABEL))
    name = out / f"haus_sprites_{chunk[0][0]}-{chunk[-1][0]}.png"
    sheet.save(name)
    print(name)
