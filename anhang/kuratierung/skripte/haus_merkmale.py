"""Motivmerkmale je Haus-Bild, mit derselben Motivsuche wie subject_box in SpriteGenLM.
rand      das größte Motiv berührt den Bildrand (0/1): das Haus ist abgeschnitten (nahtlose Kachel, Rest gegenüber)
zweites   Fläche des zweitgrößten Motivs relativ zum größten (zweites Haus oder großes Beiwerk)
flaeche   Fläche des größten Motivs, Anteil am Bild
Aufruf (SpriteGenLM-venv): python haus_merkmale.py <dataset_graded> <out.csv>
"""
import csv
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage

from spritegen.data.image_import import srgb_to_lab

src, out = Path(sys.argv[1]), Path(sys.argv[2])
cfg = yaml.safe_load(Path("F:/Projects/PycharmProjects/SpriteGenLM/configs/import.yaml").read_text(encoding="utf-8"))["crop"]
threshold = float(cfg["subject_threshold"])
rows = []
for p in sorted((src / "haus").glob("*.png")):
    with Image.open(p) as im:
        small = np.asarray(im.convert("RGB").resize((128, 128), Image.BOX))
    lab = srgb_to_lab(small)
    e = 12
    border = np.concatenate([lab[:e].reshape(-1, 3), lab[-e:].reshape(-1, 3), lab[:, :e].reshape(-1, 3), lab[:, -e:].reshape(-1, 3)])
    fg = ndimage.binary_opening(np.linalg.norm(lab - np.median(border, axis=0), axis=-1) > threshold, iterations=2)
    labels, count = ndimage.label(fg)
    row = {"datei": f"haus/{p.name}", "rand": 0, "zweites": 0.0, "flaeche": 0.0}
    if count:
        areas = np.sort(ndimage.sum(fg, labels, range(1, count + 1)))[::-1]
        big = int(np.argmax(ndimage.sum(fg, labels, range(1, count + 1)))) + 1
        ys, xs = np.nonzero(labels == big)
        row.update(rand=int(xs.min() == 0 or ys.min() == 0 or xs.max() == 127 or ys.max() == 127),
                   zweites=round(float(areas[1] / areas[0]) if count > 1 else 0.0, 3),
                   flaeche=round(float(areas[0] / fg.size), 4))
    rows.append(row)
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
r = [x for x in rows]
print(out, len(r), "rand:", sum(x["rand"] for x in r), "zweites>=0.3:", sum(x["zweites"] >= 0.3 for x in r),
      "zweites>=0.5:", sum(x["zweites"] >= 0.5 for x in r))
for k in ("07009", "07065", "07131", "07132", "07137", "07123", "07147", "07191", "07000", "07004", "07040"):
    x = next(y for y in r if k in y["datei"])
    print(k, x["rand"], x["zweites"], x["flaeche"])
