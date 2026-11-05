# TrainDataGen

Pipeline zum Erzeugen von Trainingsdaten für die Bachelorarbeit
**„Stilkonsistente Generierung von 2D-Pixel-Art-Tile-Sprites: LoRA-Finetuning im Vergleich zu einer GAN-Baseline“**.

Die Arbeit vergleicht ein per LoRA feinabgestimmtes Stable Diffusion 1.5 mit einem von Grund auf
trainierten conditional DCGAN. Dieses Projekt liefert die Daten für beide Modelle:

1. Kandidaten mit **SDXL + Tileset-LoRA** erzeugen,
2. sie in echte Pixel-Art-Kacheln mit **einer gemeinsamen Farbpalette** umrechnen,
3. Fehlgriffe per **Contact-Sheet** aussortieren,
4. daraus ein **GAN-Dataset** (Klassenordner) und ein **LoRA-Dataset** (Bilder + Captions) bauen.

## Pipeline

```
generate_tiles.py        ->  dataset_raw/<klasse>/*.png         (1024x1024, roh)
postprocess_tiles.py     ->  dataset_128/<klasse>/*.png         (128x128, Palette angewendet)
                             dataset_32/<klasse>/*.png          (32x32)
                             shared_palette_preview.png
curate_tiles.py sheet    ->  contact_sheets/<klasse>_contact.png + <klasse>_index.txt
   (rejects.txt von Hand anlegen)
curate_tiles.py apply    ->  verschiebt Rejects nach <klasse>/_rejected/
organize_dataset.py      ->  gan_dataset/<klasse>/*.png         (32x32, für das cDCGAN)
                             lora_dataset/images/*.png          (128x128, für das LoRA)
                             lora_dataset/metadata.jsonl        (Captions)
```

| Skript | Aufgabe | Braucht GPU |
|---|---|---|
| `generate_tiles.py` | Rohbilder pro Klasse mit SDXL + LoRA, feste Seeds | ja |
| `postprocess_tiles.py` | BOX-Downsample, gemeinsame Palette, Nearest-Downscale | nein |
| `curate_tiles.py` | Contact-Sheets erzeugen und Rejects in allen Auflösungen aussortieren | nein |
| `organize_dataset.py` | Zielstrukturen für GAN und LoRA bauen | nein |
| `workflow.ipynb` | alle Schritte und Parameter an einem Ort (siehe unten) | nur Abschnitt 2 |

## Notebook

[`workflow.ipynb`](workflow.ipynb) bildet den ganzen Ablauf ab und ist der bequemste Weg. Alle
Parameter (Modelle, Prompts, Seeds, Auflösungen, Palette, Captions) stehen in einer Zelle am Anfang.
Das Notebook ruft die Funktionen der Skripte auf und ergänzt:

- **Probelauf** mit wenigen Bildern pro Klasse, Vorschau roh/128/32 und Schätzung der Laufzeit,
- **Protokoll** jedes vollen Laufs (`dataset_raw/generation_params_<Zeit>.json`) mit allen
  Parametern, Seed-Bereichen, Paketversionen und Git-Commit,
- **Fortsetzen** nach Abbruch: vollständige Klassen werden übersprungen,
- **Palette** als Farbfeld und als Hex-Liste (`shared_palette.json`),
- **Schutz vor doppeltem Aussortieren**: Rejects werden nur angewendet, solange die Ordner zum
  Contact-Sheet passen, die aussortierten Dateien landen in `rejects_applied_<Zeit>.json`,
- **Übersicht** der Bildzahlen pro Klasse und Stufe.

Das Notebook im Projektordner öffnen (PyCharm, VS Code oder `jupyter lab`), damit die Skripte
importiert werden können.

## Installation

Python 3.10 oder neuer. Unter Windows:

```bash
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

PyTorch **vor** den restlichen Paketen mit CUDA-Build installieren. Die RTX 5070 Ti (Blackwell)
braucht CUDA 12.8 oder neuer, laut Forschungsdesign läuft PyTorch 2.13 mit CUDA 13.0:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

```bash
pip install -r requirements.txt
```

Wer nur nachbearbeiten, kuratieren und Datensätze bauen will, braucht nur Pillow und numpy.

**Speicherplatz:** SDXL-Checkpoint und Hugging-Face-Cache brauchen mehrere GB. Damit C: nicht
vollläuft, den Cache auf ein anderes Laufwerk legen, z.B. `HF_HOME=F:\ML\hf_cache`.

## Modelle

Die Modelle liegen nicht im Repo. Manuell von Civitai laden, Lizenzbedingungen prüfen und in der
Arbeit dokumentieren:

| Rolle | Modell | Erwarteter Pfad |
|---|---|---|
| Checkpoint | SDXL-Basis, z.B. Juggernaut XL (civitai.com/models/133005) | `models/juggernautXL.safetensors` |
| LoRA | SomeTile Tile-set (civitai.com/models/1260880/sometile-tile-set), Trigger-Wort `sometile` | `models/SomeTile_Tile-set.safetensors` |

Andere Pfade in `CHECKPOINT_PATH` und `LORA_PATH` oben in `generate_tiles.py` eintragen. Beim ersten
Lauf lädt `diffusers` die passenden Konfigurationsdateien vom Hugging Face Hub, dafür braucht es
einmal Internet.

## Ablauf

Alle Befehle im Projektordner ausführen, die Standardpfade sind relativ dazu.

### 1. Rohbilder erzeugen

```bash
python generate_tiles.py
```

Standard: alle Klassen, 220 Bilder pro Klasse (Puffer für 15 bis 30 % Ausschuss), 1024 px,
30 Schritte, CFG 5.5, LoRA-Stärke 0.85. Jedes Bild hat einen eigenen Seed, die Seed-Bereiche der
Klassen sind getrennt, der Lauf ist damit reproduzierbar. Nur einzelne Klassen oder weniger Bilder:

```bash
python generate_tiles.py --classes wald wiese --num-per-class 20
```

Klassen, Prompts und Negativprompt stehen in `CLASSES` und `NEGATIVE_PROMPT` in `generate_tiles.py`.

### 2. In Pixel-Art umrechnen

```bash
python postprocess_tiles.py
```

Pro Bild: 1024 → 128 per BOX (mittelt das unregelmäßige „Fake-Pixel“-Raster der Diffusion
heraus), Quantisierung auf eine gemeinsame Palette ohne Dithering, 128 → 32 per Nearest Neighbor.
Die Palette (Standard 32 Farben, Median Cut) entsteht aus einer festen Stichprobe von 60 Rohbildern
über alle Klassen. Zur Kontrolle wird `shared_palette_preview.png` gespeichert. Optionen:
`--palette-colors`, `--palette-sample`, `--raw-dir`, `--out-128`, `--out-32`.

### 3. Kuratieren

Contact-Sheets erzeugen (ein nummeriertes Raster pro Klasse):

```bash
python curate_tiles.py sheet --dir dataset_128
```

Sheets in `contact_sheets/` ansehen und eine `rejects.txt` anlegen, eine Zeile pro
auszusortierendem Bild (Klasse + Index aus `<klasse>_index.txt`, `#` für Kommentare):

```
wald 3
wald 17
wasser 0
```

Rejects in allen Auflösungen anwenden. Nichts wird gelöscht, die Dateien landen in `_rejected/`:

```bash
python curate_tiles.py apply --rejects rejects.txt --dirs dataset_128 dataset_32 dataset_raw
```

> **Achtung:** Die Indizes beziehen sich auf die Dateiliste zum Zeitpunkt des Sheets. `apply` pro
> Sheet nur **einmal** ausführen. Danach verschieben sich die Indizes, für eine zweite Runde zuerst
> neue Sheets erzeugen.

`rejects.txt` lohnt sich zu versionieren, damit die Auswahl nachvollziehbar bleibt.

### 4. Datensätze bauen

```bash
python organize_dataset.py
```

- `gan_dataset/<klasse>/` – die 32×32-Kacheln, ein Ordner pro Klasse.
- `lora_dataset/images/` + `metadata.jsonl` – die 128×128-Kacheln mit Caption im
  Hugging-Face-`imagefolder`-Format (`{"file_name": "images/...", "text": "..."}`).

Die Captions setzen sich aus `CLASS_DESCRIPTIONS` und `STYLE_SUFFIX` in `organize_dataset.py`
zusammen. Klassen ohne Eintrag dort werden übersprungen.

## Designentscheidungen

- **SDXL als Generator, SD 1.5 als Finetuning-Ziel.** Würden die Daten mit SD 1.5 erzeugt, würde
  man eher messen, wie gut ein SD-1.5-LoRA den Output von SD 1.5 nachbildet, und die GAN-Baseline
  wäre benachteiligt. Ein anderes Modell als Generator schwächt diese Zirkularität ab, beseitigt
  sie aber nicht. Das gehört als Limitation in die Methodik.
- **BOX vor Nearest.** Die „Pixelblöcke“ von SDXL sind unregelmäßig. Ein direkter Nearest-Downscale
  von 1024 auf 32 träfe zufällige Stellen und wäre verrauscht. Der Flächenmittelwert auf 128 glättet
  das zuerst.
- **Eine Palette für alles.** Alle Kacheln stammen aus demselben Farbraum. Das sorgt für
  Stilkonsistenz und macht die Paletten-Treue messbar.
- **Nearest 128 → 32** ist derselbe Downscale-Pfad wie bei der späteren Modell-Inferenz.
- **Genauere Raster-Erkennung.** Werkzeuge wie *pixelart-cleaner* oder *pixeldetector* erkennen
  das Pixelraster direkt und liefern schärfere Ergebnisse. Sie sind bewusst nicht eingebunden,
  pixelart-cleaner unter anderem wegen seiner GPL-3.0-Lizenz.

## Abweichungen vom aktuellen Forschungsdesign

Die Skripte bilden einen früheren Stand ab. Das Forschungsdesign (Nachträge bis 04.11.2026) hat
inzwischen anders entschieden:

| Punkt | Skripte | Forschungsdesign |
|---|---|---|
| Datenquelle | SDXL + SomeTile-LoRA | 2×2 LPC-Teile, per Composer zu 64×64 zusammengesetzt |
| Klassen | wald, dorf, wasser, wiese, feld, haus | Wiese, Wald, Feld |
| GAN-Auflösung | 32×32 | 64×64, in Wabenform |
| LoRA-Trainingsauflösung | 128×128 | 512 px (1 Art-Pixel = 8 px) |
| Captions | Klassenbeschreibung + Stil-Suffix | fester Stil-Token + Klassenwort, z.B. „pixeltile, forest“ |
| Klassengröße | 220 Rohbilder, minus Ausschuss | 600 Training + 200 Validierung je Klasse |

Klassen, Prompts, Größen und Captions lassen sich im Notebook (Abschnitt 0) umstellen, ohne die
Skripte zu ändern. Die Wabenmaske gibt es in dieser Pipeline noch nicht. Welche Rolle die
SDXL-Daten neben den Composer-Sprites spielen, ist offen (siehe Forschungsdesign, Nachtrag vom
05.11.2026).

## Lizenzen

Die erzeugten Bilder unterliegen den Bedingungen der verwendeten Modelle (Checkpoint und LoRA).
Diese stehen auf den jeweiligen Civitai-Seiten und sind in der Arbeit zu dokumentieren.
