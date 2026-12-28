"""Ausschlussregeln je Klasse auf merkmale.csv anwenden. Gibt Zählungen aus und schreibt auf Wunsch eine
Liste <klasse>/<datei>  # Grund.
Aufruf: python regeln.py <merkmale.csv> <haus_merkmale.csv> [<out.txt>]
"""
import csv
import sys
from pathlib import Path

# (Merkmal, Vergleich, Schwelle, Grund); festgelegt an Beispielbögen (preview/20261209_kuratieren_auto/kal_*.png)
REGELN = {
    "wiese": [("streifen_h", ">=", 2.6, "waagrechte Streifen"),
              ("streifen_v", ">=", 3.4, "Raster oder senkrechte Streifen"),
              ("braun", ">=", 0.055, "braune Kästchen"),
              ("vlinie", ">=", 0.085, "Rohr oder Linie senkrecht"),
              ("hlinie", ">=", 0.10, "Rohr oder Linie waagrecht"),
              ("glinie", ">=", 0.09, "graues Rohr oder Mauer")],
    "wald": [("vlinie", ">=", 0.20, "lange Stämme"),
             ("streifen_v", ">=", 6.0, "Bäume in Säulen"),
             ("glinie", ">=", 0.29, "graue Linien oder Mauern"),
             ("grau", ">=", 0.24, "graue Flächen"),
             ("dunkel_min", "<=", 0.06, "Viertel ohne Baum"),
             ("hlinie", ">=", 0.09, "Zaun oder Mauer waagrecht"),
             ("rotstamm", ">=", 0.02, "rote Bäume oder Dächer")],
    "feld": [("ohne_getreide", ">=", 1, "kein Getreide, nur Grün")],
    "haus": [("rand", ">=", 1, "Haus am Bildrand abgeschnitten")],
}
# von Hand auf den Haus-Bögen (haus_sprites_*.png) gefunden: zwei Häuser in einem Sprite
HAUS_HAND = ["07065", "07203", "07230", "07287", "07619", "07680", "07870"]


def check(row: dict, regeln: list) -> list[str]:
    # abgeleitet: grünes Feld ohne Getreide (wenig Gold, Farbton wie Gras)
    row = dict(row, ohne_getreide=float(float(row["gelb"]) < 0.2 and float(row["farbton"]) > 70))
    out = []
    for key, op, thr, why in regeln:
        v = float(row[key])
        if (op == ">=" and v >= thr) or (op == "<=" and v <= thr):
            out.append(f"{why} ({key} {v:g})")
    return out


rows = list(csv.DictReader(Path(sys.argv[1]).open(encoding="utf-8")))
haus = {r["datei"]: r for r in csv.DictReader(Path(sys.argv[2]).open(encoding="utf-8"))}
rows = [dict(r, **haus.get(r["datei"], {})) for r in rows]
lines = []
for cls, regeln in REGELN.items():
    r = [x for x in rows if x["datei"].startswith(cls + "/")]
    hits = {x["datei"]: check(x, regeln) for x in r}
    if cls == "haus":
        for s in HAUS_HAND:
            hits[f"haus/haus_{s}.png"].append("zwei Häuser (von Hand)")
    bad = {k: v for k, v in hits.items() if v}
    whys = [why for *_, why in regeln] + (["zwei Häuser (von Hand)"] if cls == "haus" else [])
    per_rule = {why: sum(any(h.startswith(why) for h in v) for v in bad.values()) for why in whys}
    print(f"{cls}: {len(bad)} von {len(r)} raus, bleiben {len(r) - len(bad)}  {per_rule}")
    lines += [f"{k}  # {'; '.join(v)}" for k, v in sorted(bad.items())]
if len(sys.argv) > 3:
    Path(sys.argv[3]).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(sys.argv[3], len(lines))
