"""Zufällige Stichprobe der behaltenen (oder aussortierten) Bilder einer Klasse als Bogen.
Aufruf: python stichprobe.py <merkmale.csv> <dataset_graded> <klasse> <behalten|raus> <n> <seed> <out.png>
Nutzt die Regeln aus regeln.py.
"""
import csv
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.argv, args = sys.argv[:1], sys.argv[1:]
csv_path, src, cls, which, n, seed, out = Path(args[0]), Path(args[1]), args[2], args[3], int(args[4]), int(args[5]), Path(args[6])
sys.path.insert(0, str(Path(__file__).parent))
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("regeln_mod", Path(__file__).parent / "regeln.py")
src_text = (Path(__file__).parent / "regeln.py").read_text(encoding="utf-8").split("\nrows = ")[0]
ns: dict = {}
exec(src_text, ns)
REGELN, check = ns["REGELN"], ns["check"]

rows = [r for r in csv.DictReader(csv_path.open(encoding="utf-8")) if r["datei"].startswith(cls + "/")]
pool = [r for r in rows if bool(check(r, REGELN[cls])) == (which == "raus")]
pick = sorted(random.Random(seed).sample(pool, min(n, len(pool))), key=lambda r: r["datei"])
T, COLS, LABEL = 128, 10, 16
try:
    font = ImageFont.truetype("arial.ttf", 13)
except OSError:
    font = ImageFont.load_default()
rows_n = (len(pick) + COLS - 1) // COLS
sheet = Image.new("RGB", (COLS * T, rows_n * (T + LABEL)), (30, 30, 30))
d = ImageDraw.Draw(sheet)
for i, r in enumerate(pick):
    x, y = (i % COLS) * T, (i // COLS) * (T + LABEL)
    sheet.paste(Image.open(src / r["datei"]).convert("RGB").resize((T, T), Image.LANCZOS), (x, y + LABEL))
    d.text((x + 2, y + 1), Path(r["datei"]).stem.split("_")[1], fill=(235, 235, 235), font=font)
sheet.save(out)
print(out, f"{len(pick)} von {len(pool)} ({which})")
