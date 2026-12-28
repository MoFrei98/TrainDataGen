"""Bogen mit Bildern einer Klasse, sortiert nach Merkmalen, zum Festlegen der Schwellen.
Aufruf: python top_bogen.py <merkmale.csv> <dataset_graded> <klasse> <out.png> <merkmal>[:asc][@start] ...
Je Merkmal 20 Bilder ab Rang start (Standard 0), absteigend (oder aufsteigend mit :asc).
"""
import csv
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

csv_path, src, cls, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
specs = sys.argv[5:]
rows = [r for r in csv.DictReader(csv_path.open(encoding="utf-8")) if r["datei"].startswith(cls + "/")]
T, COLS, PER, TITLE, LABEL = 128, 10, 20, 22, 16
try:
    font = ImageFont.truetype("arial.ttf", 13)
except OSError:
    font = ImageFont.load_default()

sections = []
for spec in specs:
    start = 0
    if "@" in spec:
        spec, s = spec.split("@")
        start = int(s)
    key, _, order = spec.partition(":")
    ranked = sorted(rows, key=lambda r: float(r[key]), reverse=(order != "asc"))[start:start + PER]
    sections.append((f"{key} {'aufsteigend' if order == 'asc' else 'absteigend'}, Rang {start + 1}-{start + len(ranked)}",
                     key, ranked))

rows_per = (PER + COLS - 1) // COLS
H = len(sections) * (TITLE + rows_per * (T + LABEL))
sheet = Image.new("RGB", (COLS * T, H), (30, 30, 30))
d = ImageDraw.Draw(sheet)
y = 0
for title, key, ranked in sections:
    d.text((4, y + 4), title, fill=(255, 220, 120), font=font)
    y += TITLE
    for i, r in enumerate(ranked):
        x, yy = (i % COLS) * T, y + (i // COLS) * (T + LABEL)
        im = Image.open(src / r["datei"]).convert("RGB").resize((T, T), Image.LANCZOS)
        sheet.paste(im, (x, yy + LABEL))
        seed = Path(r["datei"]).stem.split("_")[1]
        d.text((x + 2, yy + 1), f"{seed} {float(r[key]):.3g}", fill=(235, 235, 235), font=font)
    y += rows_per * (T + LABEL)
sheet.save(out)
print(out)
