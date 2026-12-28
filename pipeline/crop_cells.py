"""
crop_cells.py
--------------
Zwischenschritt zwischen generate_tiles.py und postprocess_tiles.py.

Problem, das dieser Schritt löst
--------------------------------
Das SomeTile-LoRA ist ein *Tile-set*-Generator: trainiert auf Tileset-Blättern
und Top-down-Karten im RPG-Maker-/RimWorld-Stil. Ein 1024er Bild davon ist
deshalb kein einzelnes Terrain, sondern ein kleiner Kartenausschnitt aus vielen
quadratischen Zellen - mit Wegen, Beeten, Parzellen und sichtbaren Zellkanten.
Diese Quadrat-Struktur ist der *Inhalt*, auf den das LoRA trainiert wurde, und
lässt sich deshalb nicht per Negativprompt wegschreiben ("grid, checkerboard,
square plots" hat genau deswegen nicht gewirkt).

Statt gegen das Modell zu arbeiten, nimmt dieser Schritt es beim Wort: er
schneidet aus dem erzeugten Kartenausschnitt einzelne Zellen heraus. Das löst
gleich vier Dinge auf einmal:

  1. Die Rasterstruktur der Karte landet nicht mehr im Sprite - sie wird
     weggeschnitten statt auf 64 px zusammengequetscht.
  2. Der Rahmen am Bildrand (Steinmauer, Baumring, Zaun), gegen den bisher der
     Seamless-Modus nötig war, wird ebenfalls einfach weggeschnitten.
     -> SEAMLESS_CLASSES kann leer bleiben. Beim Haus hilft er trotzdem:
     Bei nahtlos erzeugten Bildern darf der Ausschnitt über den Bildrand
     umbrechen, ein Haus am Rand bekommt dann keinen Riesenausschnitt.
  3. Der Detailmaßstab stimmt wieder: bei 512er Ausschnitt fasst ein
     Sprite-Pixel 8x8 statt 16x16 Quellpixel zusammen. Beim Haus wächst der
     Ausschnitt mit dem Gebäude (512 bis 1024 px), damit es ganz in die Wabe
     passt.
  4. Aus einer Generierung werden mehrere Sprites -> entsprechend weniger
     Generierungen und Rechenzeit für dieselbe Datensatzgröße.

WICHTIG für die Methodik: Mehrere Ausschnitte aus demselben Rohbild sind stark
korreliert. Sie dürfen deshalb NICHT auf Training und Validierung aufgeteilt
werden, sonst entsteht Data Leakage zwischen den Splits. Dieses Skript schreibt
dafür crop_sources.json mit der Zuordnung Ausschnitt -> Quellbild; beim Bauen
der Splits nach Quellbild gruppieren. Das Quellbild steht auch im Dateinamen:
wiese_01000_c2.png stammt aus wiese_01000.png.

Erneut ausführen
----------------
Vor dem Schneiden einer Klasse werden deren alte Ausschnitte gelöscht (nur die
direkt im Klassenordner, nicht _rejected/). So bleiben nach einer Änderung von
--crop-size oder --crops keine alten Ausschnitte liegen. Ausschnitte, die beim
Kuratieren nach _rejected/ verschoben wurden, werden nicht neu geschrieben.
Mit --only bleiben die Einträge der anderen Klassen in crop_sources.json erhalten.

Aufruf
------
    python pipeline/crop_cells.py                       # dataset_raw/ -> dataset_cropped/ (auf F:)
    python pipeline/crop_cells.py --crop-size 512 --crops 4
    python pipeline/crop_cells.py --only feld           # nur eine Klasse (zum Testen)

Danach die Ausschnitte in Pixel-Art umrechnen:

    python pipeline/postprocess_tiles.py --raw-dir F:\\ML\\train_data_gen\\dataset_cropped

Benötigt: Pillow, numpy
"""

import argparse
import json
from collections import Counter, deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from paths import DATA_DIR  # alle Daten auf F:, nicht auf C:
from postprocess_tiles import WIDTH_PER_HEIGHT  # Wabengeometrie wie beim Maskieren

# Kantenlänge des Ausschnitts aus dem 1024er Rohbild.
# 512 ist der sinnvolle Startwert: 512 -> 128 -> 64 sind beides ganzzahlige
# Verhältnisse (4x, dann 2x), und vier 512er Ausschnitte decken das 1024er Bild
# überschneidungsfrei ab. Den zum tatsächlichen Pixelraster passenden Wert
# liefert measure_pixel_grid.py.
DEFAULT_CROP_SIZE = 512

# Wie viele Ausschnitte je Rohbild, pro Klasse.
# Flächige Klassen vertragen vier Quadranten; beim Haus ist nur der Ausschnitt
# brauchbar, in dem das Gebäude steht - daher einer, motiv-gesucht (s.u.).
DEFAULT_CROPS_PER_CLASS = {"wiese": 4, "wald": 4, "feld": 4, "haus": 1}

# Klassen mit einem klaren Einzelmotiv: hier wird nicht stur die Bildmitte
# genommen, sondern das Gebäude gesucht und der Ausschnitt so groß gewählt, dass
# es ganz in die Wabe passt (siehe subject_box). CROP_SIZE ist dabei die
# Mindestgröße.
SUBJECT_CLASSES = ("haus",)

SOURCES_FILE = "crop_sources.json"

# --- Motivsuche für SUBJECT_CLASSES ---------------------------------------------
# Ein fester 512er Ausschnitt hat große Häuser abgeschnitten, und die Suche nach
# der höchsten Kantenenergie landete bei mehreren Häusern oft zwischen zweien
# (Probelauf 10.11.2026). Jetzt: Gebäude = zusammenhängende Fläche, die nicht nach
# Gras aussieht. Der Ausschnitt wächst in Stufen, bis das Gebäude samt Rand in
# die Wabe passt - nicht nur ins Quadrat, denn die Wabe schneidet oben und unten
# die Ecken ab.
SUBJECT_STEP = 128         # Größen 512, 640, 768, 896, 1024: ganzzahlige Verhältnisse zu 128 px
SUBJECT_MARGIN = 0.05      # Rand um das Gebäude je Seite, Anteil seiner Breite bzw. Höhe
SUBJECT_MIN_AREA = 0.012   # kleinste Gebäudefläche als Anteil am Bild; kleiner sind Kisten, Schilder
SEARCH_SIZE = 256          # Arbeitsauflösung der Suche
OPEN_SIZE = 13             # in SEARCH_SIZE-Pixeln, ca. 50 px im 1024er Bild: Wege, Zäune und
                           # Blumen sind schmaler und fallen weg, Häuser bleiben
GRASS_SAT_MIN = 0.18       # darunter gilt eine Farbe als grau oder weiß (Mauer, Stein), nicht als Gras
GRASS_HUE_MAX = 170        # Grad; darüber Blau und Violett


def crop_positions(image_size: int, crop_size: int, count: int) -> list[tuple[int, int]]:
    """Gleichmäßig verteilte, möglichst überschneidungsfreie Ausschnittpositionen."""
    if count <= 1:
        offset = (image_size - crop_size) // 2
        return [(offset, offset)]

    per_axis = int(np.ceil(np.sqrt(count)))
    if per_axis == 1:
        steps = [(image_size - crop_size) // 2]
    else:
        max_offset = image_size - crop_size
        steps = [round(i * max_offset / (per_axis - 1)) for i in range(per_axis)]

    positions = [(x, y) for y in steps for x in steps]
    return positions[:count]


def edge_energy(crop: Image.Image) -> float:
    """Grobes Maß für 'wie viel Motiv steckt drin' - Summe der Helligkeitskanten."""
    gray = np.asarray(crop.convert("L"), dtype=np.float64)
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    return float(gx + gy)


def best_subject_box(img: Image.Image, crop_size: int, candidates: int = 9) -> tuple[int, int, int, int]:
    """Wählt unter mehreren Kandidatenausschnitten den motivreichsten (als Box)."""
    best_box, best_score = None, -1.0
    for x, y in crop_positions(img.size[0], crop_size, candidates):
        box = (x, y, x + crop_size, y + crop_size)
        score = edge_energy(img.crop(box))
        if score > best_score:
            best_box, best_score = box, score
    return best_box


def best_subject_crop(img: Image.Image, crop_size: int, candidates: int = 9) -> Image.Image:
    """Wählt unter mehreren Kandidatenausschnitten den motivreichsten."""
    return img.crop(best_subject_box(img, crop_size, candidates))


def grass_mask(small: Image.Image) -> np.ndarray:
    """Pixel, die nach Gras aussehen: grüner Farbton und kräftig genug gesättigt.

    Die untere Farbtongrenze richtet sich nach dem vorherrschenden Farbton des Bilds (fast immer
    Gras): 20 Grad darunter, aber zwischen 40 und 65 Grad. Gemessen am 10.11.2026: Strohdächer
    25 bis 45 Grad, Gras im aktuellen Stil 75 bis 100 Grad, olivgrünes Gras älterer Läufe ca. 65 Grad.
    Eine feste Grenze hat entweder Strohdächer als Gras gezählt oder Olivgras als Gebäude.
    """
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32)
    hue = hsv[..., 0] * 360 / 255
    colored = hsv[..., 1] / 255 >= GRASS_SAT_MIN
    dominant = float(np.median(hue[colored])) if colored.any() else 85.0
    lowest = min(max(dominant - 20, 40), 65)
    return (hue >= lowest) & (hue <= GRASS_HUE_MAX) & colored


def _filtered(mask: np.ndarray, filter_class, size: int) -> np.ndarray:
    img = Image.fromarray(mask.astype(np.uint8) * 255).filter(filter_class(size))
    return np.asarray(img) > 127


def _opened(mask: np.ndarray, size: int, wrap: bool) -> np.ndarray:
    """Öffnen: erst schrumpfen, dann wachsen. Bei wrap über den Bildrand hinweg."""
    pad = size if wrap else 0
    padded = np.pad(mask, pad, mode="wrap") if wrap else mask
    out = _filtered(_filtered(padded, ImageFilter.MinFilter, size), ImageFilter.MaxFilter, size)
    return out[pad:pad + mask.shape[0], pad:pad + mask.shape[1]] if wrap else out


def _label(mask: np.ndarray, wrap: bool = False) -> tuple[np.ndarray, list[int]]:
    """Zusammenhängende Flächen (4er-Nachbarschaft) nummerieren. Gibt Nummern und Flächen zurück,
    Fläche k gehört zu Nummer k (Nummer 0 ist Hintergrund). Bei wrap hängen gegenüberliegende
    Ränder zusammen, ein Haus, das oben hinaus- und unten hereinragt, ist dann eine Fläche."""
    rows = mask.tolist()
    h, w = mask.shape
    labels = [[0] * w for _ in range(h)]
    areas = [0]
    for y0, x0 in zip(*np.nonzero(mask)):
        if labels[y0][x0]:
            continue
        k = len(areas)
        labels[y0][x0] = k
        queue = deque([(int(y0), int(x0))])
        area = 0
        while queue:
            y, x = queue.popleft()
            area += 1
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if wrap:
                    ny, nx = ny % h, nx % w
                elif not (0 <= ny < h and 0 <= nx < w):
                    continue
                if rows[ny][nx] and not labels[ny][nx]:
                    labels[ny][nx] = k
                    queue.append((ny, nx))
        areas.append(area)
    return np.array(labels, dtype=np.int32), areas


def _circular_center(coords: np.ndarray, period: int) -> float:
    """Mitte von Koordinaten auf einem Ring (Kreismittelwert), wie center_on_subject."""
    angles = 2 * np.pi * coords / period
    return float(np.angle(np.exp(1j * angles).sum()) % (2 * np.pi) * period / (2 * np.pi))


def seamless_classes(folder: Path) -> set[str]:
    """Klassen, die laut Protokoll im Nahtlos-Modus erzeugt wurden.

    Liest params.json (Probelauf) und alle generation_params_*.json (voller Lauf) im Ordner. Eine
    Klasse zählt nur, wenn alle Protokolle sie als nahtlos führen. Ohne Protokoll: keine.
    """
    logs = sorted(folder.glob("generation_params_*.json"))
    if (folder / "params.json").exists():
        logs.append(folder / "params.json")
    found = None
    for log in logs:
        try:
            classes = set(json.loads(log.read_text(encoding="utf-8")).get("seamless_classes") or [])
        except (OSError, ValueError):
            classes = set()
        found = classes if found is None else found & classes
    return found or set()


def wraps(class_dir: Path) -> bool:
    """Darf ein Ausschnitt aus diesem Klassenordner über den Bildrand umbrechen?"""
    return class_dir.name in seamless_classes(class_dir.parent)


def crop_image(img: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    """Ausschnitt wie img.crop. Ragt die Box über den Rand, wird umgebrochen: Was rechts hinausragt,
    kommt von links (nur bei nahtlosen Bildern sinnvoll, siehe wraps)."""
    left, top, right, bottom = box
    w, h = img.size
    if left >= 0 and top >= 0 and right <= w and bottom <= h:
        return img.crop(box)
    a = np.asarray(img)
    return Image.fromarray(a[np.ix_(np.arange(top, bottom) % h, np.arange(left, right) % w)])


def fits_hex(rect: tuple[float, float, float, float], cx: float, cy: float, size: int) -> bool:
    """Liegt das Rechteck ganz in der Wabe (Spitze oben), die ein Ausschnitt der Kantenlänge
    `size` mit Mitte (cx, cy) am Ende ergibt? Gleiche Geometrie wie postprocess_tiles.hex_mask."""
    apothem = size / 2 * WIDTH_PER_HEIGHT
    for x in (rect[0], rect[2]):
        for y in (rect[1], rect[3]):
            dx, dy = abs(x - cx), abs(y - cy)
            if dx > apothem or 0.5 * dx + WIDTH_PER_HEIGHT * dy > apothem:
                return False
    return True


def subject_box(img: Image.Image, min_size: int, wrap: bool = False) -> tuple[int, int, int, int] | None:
    """Ausschnitt, in dessen Wabe ein Gebäude ganz hineinpasst, oder None, wenn keins gefunden wurde.

    1. Auf SEARCH_SIZE verkleinern, alles was nicht nach Gras aussieht ist Kandidat.
    2. Öffnen (erst schrumpfen, dann wachsen) entfernt alles Schmale: Wege, Zäune, Blumen, Schilder.
    3. Jede genügend große zusammenhängende Fläche ist ein Gebäude. Ihr Rechteck wird im ungeöffneten
       Bild nachgeschärft, weil das Öffnen Dachspitzen und Schornsteine abrundet.
    4. Der Ausschnitt wächst ab `min_size` in SUBJECT_STEP-Stufen, bis das Rechteck samt Rand in die
       Wabe passt.
    5. Bei mehreren Gebäuden gewinnt das, das seinen Ausschnitt am meisten füllt, also am Ende am
       größten und ganz im Sprite steht.

    Ohne wrap bleibt der Ausschnitt im Bild; liegt das Gebäude am Rand, muss er entsprechend wachsen
    (im vollen Lauf vom 11.11.2026 bei 138 von 1000 Häusern bis aufs ganze Bild). Mit wrap (nahtlose
    Bilder) sitzt das Gebäude immer mittig, die Box darf dann über den Rand ragen, crop_image bricht
    sie um. Links und oben liegen dabei immer innerhalb des Bilds.
    """
    n = img.size[0]
    small = img.convert("RGB").resize((SEARCH_SIZE, SEARCH_SIZE), Image.BOX)
    not_grass = ~grass_mask(small)
    solid = _opened(not_grass, OPEN_SIZE, wrap)
    labels, areas = _label(solid, wrap)
    scale = n / SEARCH_SIZE
    sizes = list(range(min_size, n, SUBJECT_STEP)) + [n]

    best = None
    for k, area in enumerate(areas):
        if k == 0 or area < SUBJECT_MIN_AREA * SEARCH_SIZE ** 2:
            continue
        component, ground = labels == k, not_grass
        shift_y = shift_x = 0
        if wrap:
            # Fläche in die Mitte rollen, damit sie nicht über den Rand geteilt ist
            ys, xs = np.nonzero(component)
            shift_y = SEARCH_SIZE // 2 - round(_circular_center(ys, SEARCH_SIZE))
            shift_x = SEARCH_SIZE // 2 - round(_circular_center(xs, SEARCH_SIZE))
            component = np.roll(component, (shift_y, shift_x), axis=(0, 1))
            ground = np.roll(ground, (shift_y, shift_x), axis=(0, 1))
        near = _filtered(component, ImageFilter.MaxFilter, OPEN_SIZE) & ground
        ys, xs = np.nonzero(near)
        x0, y0 = (xs.min() - shift_x) * scale, (ys.min() - shift_y) * scale
        x1, y1 = (xs.max() + 1 - shift_x) * scale, (ys.max() + 1 - shift_y) * scale
        mx, my = SUBJECT_MARGIN * (x1 - x0), SUBJECT_MARGIN * (y1 - y0)
        rect = (x0 - mx, y0 - my, x1 + mx, y1 + my)
        bx, by = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
        for size in sizes:
            if wrap:
                cx, cy = bx, by
            else:
                cx = min(max(bx, size / 2), n - size / 2)
                cy = min(max(by, size / 2), n - size / 2)
            if fits_hex(rect, cx, cy, size):
                break
        fill = area * scale ** 2 / size ** 2
        if best is None or fill > best[0]:
            left, top = round(cx - size / 2), round(cy - size / 2)
            if wrap:
                left, top = left % n, top % n
            best = (fill, (left, top, left + size, top + size))
    return best[1] if best else None


def crop_boxes(img: Image.Image, crop_size: int, crops: int, subject_mode: bool,
               wrap: bool = False) -> list[tuple[int, int, int, int]]:
    """Alle Ausschnitte eines Rohbilds als (links, oben, rechts, unten).

    Bei subject_mode ist crop_size die Mindestgröße; ohne erkanntes Gebäude gilt wie früher der
    Kandidat mit der höchsten Kantenenergie. Mit wrap darf der Gebäude-Ausschnitt über den Rand
    ragen, dann mit crop_image ausschneiden.
    """
    if subject_mode:
        return [subject_box(img, crop_size, wrap) or best_subject_box(img, crop_size)]
    return [(x, y, x + crop_size, y + crop_size) for x, y in crop_positions(img.size[0], crop_size, crops)]


def crop_name(source: Path, index: int) -> str:
    return f"{source.stem}_c{index}.png"


def process_class(class_dir: Path, out_dir: Path, crop_size: int,
                  crops: int, subject_mode: bool, wrap: bool | None = None) -> dict[str, str]:
    """Schneidet alle Rohbilder einer Klasse aus. wrap=None: aus den Protokollen im Ordner darüber
    lesen, ob die Klasse nahtlos erzeugt wurde (siehe wraps)."""
    if wrap is None:
        wrap = wraps(class_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # alte Ausschnitte weg, sonst bleiben z.B. nach --crops 4 -> 2 die Teile _c2/_c3 liegen
    for stale in out_dir.glob("*.png"):
        stale.unlink()
    rejected = {p.name for p in (out_dir / "_rejected").glob("*.png")}
    sources: dict[str, str] = {}
    skipped = 0
    sizes: Counter[int] = Counter()
    wrapped = 0

    images = sorted(class_dir.glob("*.png"))
    for n, path in enumerate(images, start=1):
        img = Image.open(path).convert("RGB")
        if img.size[0] != img.size[1]:
            print(f"  übersprungen (nicht quadratisch): {path.name}")
            continue
        if crop_size > img.size[0]:
            raise SystemExit(
                f"CROP_SIZE {crop_size} ist größer als das Bild ({img.size[0]} px): {path}"
            )

        for i, box in enumerate(crop_boxes(img, crop_size, crops, subject_mode, wrap)):
            name = crop_name(path, i)
            if name in rejected:      # beim Kuratieren aussortiert, nicht zurückholen
                skipped += 1
                continue
            crop_image(img, box).save(out_dir / name)
            sources[name] = path.name
            sizes[box[2] - box[0]] += 1
            wrapped += box[2] > img.size[0] or box[3] > img.size[1]

        if n % 25 == 0 or n == len(images):
            print(f"  {class_dir.name}: {n}/{len(images)} Rohbilder -> {len(sources)} Ausschnitte", flush=True)

    if subject_mode and sizes:
        print(f"  {class_dir.name}: Ausschnittgrößen " + ", ".join(f"{s} px: {c}" for s, c in sorted(sizes.items()))
              + (f"; {wrapped} über den Bildrand umgebrochen (nahtlos erzeugt)" if wrap else
                 "; nicht als nahtlos protokolliert, Ausschnitte bleiben im Bild"))
    if skipped:
        print(f"  {class_dir.name}: {skipped} Ausschnitt(e) liegen in _rejected/ und bleiben dort")
    return sources


def write_sources(out_dir: Path, new_sources: dict[str, dict[str, str]]) -> Path:
    """crop_sources.json aktualisieren: neu geschnittene Klassen ersetzen, andere behalten."""
    mapping_path = out_dir / SOURCES_FILE
    all_sources = {}
    if mapping_path.exists():
        all_sources = json.loads(mapping_path.read_text(encoding="utf-8"))
    all_sources.update(new_sources)
    mapping_path.write_text(json.dumps(dict(sorted(all_sources.items())), indent=2, ensure_ascii=False),
                            encoding="utf-8")
    return mapping_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=DATA_DIR / "dataset_raw")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "dataset_cropped")
    parser.add_argument("--crop-size", type=int, default=DEFAULT_CROP_SIZE)
    parser.add_argument("--crops", type=int, default=None,
                        help="Ausschnitte je Rohbild; überschreibt die Klassen-Voreinstellung")
    parser.add_argument("--only", nargs="*", default=None, help="nur diese Klassen")
    args = parser.parse_args()

    class_dirs = [d for d in sorted(args.raw_dir.iterdir()) if d.is_dir()]
    if args.only:
        wanted = set(args.only)
        class_dirs = [d for d in class_dirs if d.name in wanted]
    if not class_dirs:
        raise SystemExit(f"Keine passenden Klassenordner unter {args.raw_dir}.")

    new_sources: dict[str, dict[str, str]] = {}
    for class_dir in class_dirs:
        subject_mode = class_dir.name in SUBJECT_CLASSES
        crops = args.crops if args.crops is not None else DEFAULT_CROPS_PER_CLASS.get(class_dir.name, 4)
        if subject_mode:
            crops = 1
        print(f"{class_dir.name}: " + (f"1 Ausschnitt ab {args.crop_size} px, so groß, dass das Gebäude in die Wabe passt"
                                       if subject_mode else f"{crops} Ausschnitt(e) à {args.crop_size} px"))
        new_sources[class_dir.name] = process_class(
            class_dir, args.out_dir / class_dir.name, args.crop_size, crops, subject_mode
        )

    mapping_path = write_sources(args.out_dir, new_sources)
    total = sum(len(v) for v in new_sources.values())
    print(f"\n{total} Ausschnitte geschrieben nach {args.out_dir}")
    print(f"Zuordnung Ausschnitt -> Quellbild: {mapping_path}")
    print("\nNächster Schritt:")
    print(f"    python pipeline/postprocess_tiles.py --raw-dir {args.out_dir}")


if __name__ == "__main__":
    main()
