"""Haus-Sprites einer Auswahl als Bogen. Aufruf: python haus_auswahl.py <dataset_graded> <haus_merkmale.csv> <out.png> <bedingung>
bedingung: Python-Ausdruck über rand, zweites, flaeche, z. B. "rand or zweites >= 0.5"."""
import csv, sys
from pathlib import Path
import yaml
from PIL import Image, ImageDraw, ImageFont
from spritegen.data.image_import import Crop, make_sprite, subject_box
src, mcsv, out, cond = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
cfg = yaml.safe_load(Path("F:/Projects/PycharmProjects/SpriteGenLM/configs/import.yaml").read_text(encoding="utf-8"))["crop"]
args = {"threshold": float(cfg["subject_threshold"]), "margin": float(cfg["subject_margin"]), "sizes": tuple(cfg["subject_sizes"])}
rows = [r for r in csv.DictReader(mcsv.open(encoding="utf-8"))
        if eval(cond, {}, {"rand": int(r["rand"]), "zweites": float(r["zweites"]), "flaeche": float(r["flaeche"])})]
rows.sort(key=lambda r: (-int(r["rand"]), -float(r["zweites"])))
S, COLS, LABEL = 96, 20, 13
font = ImageFont.truetype("arial.ttf", 11)
n_rows = (len(rows) + COLS - 1) // COLS
sheet = Image.new("RGB", (COLS * S, max(1, n_rows) * (S + LABEL)), (30, 30, 30))
d = ImageDraw.Draw(sheet)
for i, r in enumerate(rows):
    p = src / r["datei"]
    x, y = (i % COLS) * S, (i // COLS) * (S + LABEL)
    with Image.open(p) as im:
        im.load()
        box = subject_box(im, **args)
        if box:
            sheet.paste(Image.fromarray(make_sprite(im, Crop("haus", p, 0, box), 64)).resize((S, S), Image.NEAREST), (x, y + LABEL))
    tag = ("R " if int(r["rand"]) else "") + f"{float(r['zweites']):.2f}"
    d.text((x + 2, y), f"{p.stem.split('_')[1]} {tag}", fill=(255, 150, 150) if int(r["rand"]) else (235, 235, 235), font=font)
sheet.save(out); print(out, len(rows))
