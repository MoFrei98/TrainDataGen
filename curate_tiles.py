"""
curate_tiles.py
----------------
Hilft beim schnellen visuellen Aussortieren der generierten Kacheln, bevor sie
ins finale Trainingsset übernommen werden. Kein GUI nötig - Workflow:

Alle Standardpfade liegen im Datenordner auf F: (paths.DATA_DIR, Standard
F:\\ML\\train_data_gen).

1) Contact-Sheets erzeugen (ein großes, durchnummeriertes Rasterbild pro Klasse).
   Standard sind die fertigen 64-px-Waben, damit man sieht, was die Maske abschneidet:
     python curate_tiles.py sheet

   -> erzeugt contact_sheets/<klasse>_contact.png und contact_sheets/<klasse>_index.txt
      (Index-Nummer -> Dateiname)

2) Dir die Contact-Sheets ansehen (z.B. mit SendUserFile an dich selbst schicken
   lassen, oder direkt im Dateibrowser öffnen) und im Datenordner eine
   rejects.txt anlegen, eine Zeile pro auszusortierendem Bild:
     wald 3
     wald 17
     haus 0

   (Klassenname + Index aus dem *_index.txt)

3) Rejects anwenden (verschiebt die Dateien in dataset_64, dataset_128,
   dataset_cropped und dataset_raw nach _rejected/, löscht nichts). Pro Sheet nur
   EINMAL ausführen, danach verschieben sich die Indizes:
     python curate_tiles.py apply

   Verschoben wird nach Dateinamen. Mit Ausschnitten (crop_cells.py) trifft das den
   Ausschnitt in dataset_cropped, das Rohbild in dataset_raw bleibt liegen.
"""

import argparse
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from paths import DATA_DIR  # alle Daten auf F:, nicht auf C:

THUMB = 128   # 2x bei 64-px-Sprites, damit jedes Pixel gleich groß bleibt
COLS = 10
LABEL_HEIGHT = 16


def make_sheet_for_class(class_dir: Path, out_dir: Path) -> None:
    images = sorted(class_dir.glob("*.png"))
    if not images:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    index_lines = [f"{i}\t{p.name}" for i, p in enumerate(images)]
    (out_dir / f"{class_dir.name}_index.txt").write_text("\n".join(index_lines), encoding="utf-8")

    rows = (len(images) + COLS - 1) // COLS
    cell_h = THUMB + LABEL_HEIGHT
    sheet = Image.new("RGB", (COLS * THUMB, rows * cell_h), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for i, path in enumerate(images):
        thumb = Image.open(path).convert("RGB").resize((THUMB, THUMB), Image.NEAREST)
        x, y = (i % COLS) * THUMB, (i // COLS) * cell_h
        sheet.paste(thumb, (x, y))
        draw.text((x + 2, y + THUMB + 1), str(i), fill=(255, 255, 0), font=font)

    sheet.save(out_dir / f"{class_dir.name}_contact.png")
    print(f"{class_dir.name}: {len(images)} Bilder -> {out_dir / f'{class_dir.name}_contact.png'}")


def cmd_sheet(args: argparse.Namespace) -> None:
    base = Path(args.dir)
    class_dirs = [d for d in sorted(base.iterdir()) if d.is_dir()]
    for class_dir in class_dirs:
        make_sheet_for_class(class_dir, Path(args.out))


def cmd_apply(args: argparse.Namespace) -> None:
    rejects_by_class: dict[str, set[int]] = {}
    for line in Path(args.rejects).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        class_name, idx = line.split()
        rejects_by_class.setdefault(class_name, set()).add(int(idx))

    # Index -> Dateiname aus dem ersten Ordner (dem des Contact-Sheets, Standard dataset_64). In allen
    # Ordnern wird dann nach Namen verschoben, nicht nach Position. Mit Ausschnitten heißen die Sprites
    # wiese_01000_c2.png: In dataset_cropped wird der Ausschnitt verschoben, in dataset_raw gibt es keine
    # Datei mit dem Namen, das Rohbild bleibt (es hat noch andere Ausschnitte).
    base_dirs = [Path(d) for d in args.dirs]
    for class_name, indices in rejects_by_class.items():
        ref = sorted((base_dirs[0] / class_name).glob("*.png"))
        names = [ref[i].name for i in sorted(indices) if i < len(ref)]
        for base_dir in base_dirs:
            class_dir = base_dir / class_name
            if not class_dir.exists():
                continue
            reject_dir = class_dir / "_rejected"
            moved = 0
            for name in names:
                src = class_dir / name
                if src.exists():
                    reject_dir.mkdir(exist_ok=True)
                    shutil.move(str(src), str(reject_dir / name))
                    moved += 1
            print(f"{base_dir}/{class_name}: {moved} Bild(er) nach _rejected/ verschoben")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)

    p_sheet = sub.add_parser("sheet", help="Contact-Sheets erzeugen")
    p_sheet.add_argument("--dir", default=str(DATA_DIR / "dataset_64"), help="Quellordner mit Klassen-Unterordnern")
    p_sheet.add_argument("--out", default=str(DATA_DIR / "contact_sheets"))
    p_sheet.set_defaults(func=cmd_sheet)

    p_apply = sub.add_parser("apply", help="Rejects in allen Auflösungen aussortieren")
    p_apply.add_argument("--rejects", default=str(DATA_DIR / "rejects.txt"),
                         help="Textdatei: '<klasse> <index>' pro Zeile")
    p_apply.add_argument("--dirs", nargs="+",
                         default=[str(DATA_DIR / d) for d in ("dataset_64", "dataset_128", "dataset_cropped", "dataset_raw")],
                         help="Alle Ordner, in denen aussortiert werden soll. Der erste muss der des "
                              "Contact-Sheets sein, die Indizes beziehen sich auf ihn.")
    p_apply.set_defaults(func=cmd_apply)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
