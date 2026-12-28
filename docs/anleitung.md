# Anleitung

Installation, Bedienung und alle Schritte im Detail. Den Überblick gibt die [README](../README.md).

- [Speicherorte](#speicherorte)
- [Pipeline](#pipeline)
- [Notebook](#notebook)
- [Installation](#installation)
- [Modelle](#modelle)
- [Ablauf](#ablauf): Rohbilder erzeugen, Farben angleichen
- [Eigener Weg bis zum Datensatz](#eigener-weg-bis-zum-datensatz-nicht-für-die-arbeit-verwendet)

Die Pfade auf F: gehören zu dem Rechner, auf dem der Datensatz entstand. Auf einem anderen Rechner den Datenordner
über `TRAIN_DATA_DIR` setzen und die Modellpfade anpassen (siehe [Modelle](#modelle)). Das Notebook und
`grade_colors.py` brechen ab, wenn der Datenordner auf C: liegt. Wer nur C: hat, entfernt diese Prüfung.

## Speicherorte

**Nichts Erzeugtes landet auf C:.** Alle Daten, Modelle und Caches liegen auf F: (Laufwerk „Dev“):

| Was | Wo | Festgelegt in |
|---|---|---|
| Daten (alle Stufen, Probeläufe, Protokolle, `rejects.txt`) | `F:\ML\train_data_gen` | `paths.py` (`DATA_DIR`), Notebook `WORK_DIR` |
| Modelle | `F:\ML\models` | `paths.py` (`MODELS_DIR`) |
| Hugging-Face-Cache | `F:\ML\hf-cache` | `paths.py` setzt `HF_HOME`, Notebook `HF_HOME` |
| pip-Cache | `F:\ML\pip-cache` | `PIP_CACHE_DIR` bei der Installation |

Ein anderer Datenordner geht per Umgebungsvariable `TRAIN_DATA_DIR`, ohne Code zu ändern. Das
Notebook bricht ab, wenn `WORK_DIR` oder `HF_HOME` auf C: zeigen. Im Repo liegt nur Code.

## Pipeline

Alle Pfade relativ zum Datenordner `F:\ML\train_data_gen`:

```
generate_tiles.py        ->  dataset_raw/<klasse>/*.png         (1024x1024, roh)
prompt_preview.py        ->  preview/<zeit>_<name>/             (Probelauf je Prompt-Variante, zählt Tokens)
grade_colors.py          ->  dataset_graded/<klasse>/*.png      (1024x1024, Farben angeglichen)
                             dataset_graded/grading.json        (Ziele, Streuung vorher/nachher)
measure_pixel_grid.py    ->  nur Ausgabe: Pixelraster der Rohbilder, Vorschlag für die Ausschnittgröße
crop_cells.py            ->  dataset_cropped/<klasse>/*_c<n>.png (512x512-Ausschnitte)
                             dataset_cropped/crop_sources.json  (Ausschnitt -> Rohbild)
postprocess_tiles.py     ->  dataset_128/<klasse>/*.png         (128x128, Palette angewendet)
                             dataset_64/<klasse>/*.png          (64x64, Wabe, RGBA)
                             shared_palette_preview.png + shared_palette.json
curate_tiles.py sheet    ->  contact_sheets/<klasse>_contact.png + <klasse>_index.txt
   (rejects.txt von Hand anlegen)
curate_tiles.py apply    ->  verschiebt Rejects nach <klasse>/_rejected/
organize_dataset.py      ->  hex_dataset/<klasse>/*.png         (64x64-Waben, für cDCGAN und LoRA)
                             lora_dataset/images/*.png          (512x512, x8 per Nearest)
                             lora_dataset/metadata.jsonl        (Captions)
```

| Skript | Aufgabe | Braucht GPU |
|---|---|---|
| `generate_tiles.py` | Rohbilder pro Klasse mit SDXL + LoRA, feste Seeds | ja |
| `full_run.py` | voller Lauf mit den Einstellungen aus dem Notebook, pausier- und fortsetzbar | ja |
| `prompt_preview.py` | Probelauf: jede Prompt-Variante mit ein paar Seeds, Bogen als 64-px-Waben, Token-Prüfung | ja |
| `grade_colors.py` | Farbangleichung: Sättigung, Helligkeit, Farbton und Kontrast je Klasse, Gras in allen Klassen wie die Wiese | nein |
| `measure_pixel_grid.py` | prüft, ob die Rohbilder ein regelmäßiges Pixelraster haben, schlägt eine Ausschnittgröße vor | nein |
| `crop_cells.py` | schneidet einzelne Zellen aus den Rohbildern (Haus: ein Ausschnitt, in dessen Wabe das ganze Gebäude passt) | nein |
| `postprocess_tiles.py` | BOX-Downsample, gemeinsame Palette, Nearest-Downscale, Wabenmaske | nein |
| `curate_tiles.py` | Contact-Sheets erzeugen und Rejects in allen Auflösungen aussortieren | nein |
| `organize_dataset.py` | Datensatz für beide Modelle und LoRA-Export bauen | nein |
| `workflow.ipynb` | alle Schritte und Parameter an einem Ort (siehe unten) | nur Abschnitt 2 |

## Notebook

[`workflow.ipynb`](../pipeline/workflow.ipynb) bildet den ganzen Ablauf ab und ist der bequemste Weg. Alle
Parameter (Modelle, Prompts, Seeds, Auflösungen, Wabe, Palette, Captions) stehen in einer Zelle am
Anfang. Das Notebook ruft die Funktionen der Skripte auf und ergänzt:

- **Probelauf** mit wenigen Bildern pro Klasse, Vorschau roh/128 px/64-px-Wabe und Schätzung der Laufzeit,
- **Protokoll** jedes vollen Laufs (`dataset_raw/generation_params_<Zeit>.json`) mit allen
  Parametern, Seed-Bereichen, Paketversionen und Git-Commit,
- **Fortsetzen** nach Abbruch: vollständige Klassen werden übersprungen,
- **Schutz vor gemischten Läufen**: Liegen in `dataset_raw/` schon Bilder aus einem Lauf mit anderen
  Prompts oder Einstellungen, bricht der volle Lauf ab, statt alte und neue Bilder zu mischen,
- **Ausschneiden** (`CROP_CELLS`) mit Vorschau: Rohbild mit den Ausschnitten als gelbe Rahmen, im
  Probelauf auch gleich die fertigen Waben je Ausschnitt,
- **Palette** als Farbfeld und als Hex-Liste (`shared_palette.json`),
- **Schutz vor doppeltem Aussortieren**: Rejects werden nur angewendet, solange die Ordner zum
  Contact-Sheet passen, die aussortierten Dateien landen in `rejects_applied_<Zeit>.json`,
- **Übersicht** der Bildzahlen pro Klasse und Stufe, mit Prüfung, dass jedes Sprite eine saubere
  Wabe ist (wie der Datenlader von SpriteGen es verlangt).

Das Notebook im Ordner `pipeline/` öffnen (PyCharm, VS Code oder `jupyter lab`), damit die Skripte
importiert werden können.

## Installation

Python 3.10 oder neuer. Unter Windows:

```bash
python -m venv .venv
```

```powershell
.venv\Scripts\activate
```

PyTorch **vor** den restlichen Paketen mit CUDA-Build installieren. Die RTX 5070 Ti (Blackwell)
braucht CUDA 12.8 oder neuer. Version 2.13.0 mit CUDA 13.0 ist dieselbe wie in SpriteGen und läuft
laut Forschungsdesign auf der Karte. Der Download ist etwa 1,9 GB groß, `PIP_CACHE_DIR` hält den
Cache von C: fern:

```powershell
$env:PIP_CACHE_DIR = "F:\ML\pip-cache"
```

```bash
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
```

```bash
pip install -r requirements.txt
```

Wer nur nachbearbeiten, kuratieren und Datensätze bauen will, braucht nur Pillow und numpy.

**Speicherplatz:** SDXL-Checkpoint und Hugging-Face-Cache brauchen mehrere GB. Beides liegt auf F:
(siehe Speicherorte). Nur die `.venv` mit torch liegt im Projekt auf C: (etwa 5 GB).

## Modelle

Die Modelle liegen nicht im Repo, sondern unter `F:\ML\models` (C: ist fast voll). Beide sind
SDXL-1.0-Modelle von Civitai:

| Rolle | Modell | Datei | Größe | Lizenz laut Civitai (Details in [lizenzen.md](lizenzen.md)) |
|---|---|---|---|---|
| Checkpoint | Juggernaut XL, Version Ragnarok ([civitai.com/models/133005](https://civitai.com/models/133005), Version 1759168) | `JuggernautXL_Ragnarok_ByRunDiffusion.safetensors` | 6,62 GB | Namensnennung nötig, Bilder kommerziell nutzbar |
| LoRA | SomeTile Tile-set V1 ([civitai.com/models/1260880](https://civitai.com/models/1260880), Version 1421765), Trigger-Wort `sometile` | `SomeTile_Tile-set.safetensors` | 0,21 GB | ohne Namensnennung, weitgehend frei |

SHA256 zum Prüfen:
`DD08FA32F98D05A2443CA1419E46DF1575A0811F6E3B246D9DD47FF20F5EB66A` (Juggernaut) und
`0B692E559F393A1DDE3791AE7FC6CC2C2D186EDF7094D85BF349CF924F693E59` (SomeTile).

Andere Pfade in `CHECKPOINT_PATH` und `LORA_PATH` eintragen (Notebook, Abschnitt 0, oder oben in
`generate_tiles.py`). Beim ersten Lauf lädt `diffusers` die passenden Konfigurationsdateien vom
Hugging Face Hub, dafür braucht es einmal Internet.

> **CPU- statt GPU-Version von torch:** Ein einfaches `pip install -r requirements.txt` ohne den
> CUDA-Schritt oben installiert `torch …+cpu`. Dann meldet Abschnitt 1 des Notebooks „keine
> CUDA-GPU gefunden“. Abhilfe: den `pip install torch --index-url …/cu130`-Befehl oben ausführen.

## Ablauf

Die Befehle im Projektordner ausführen. Ein- und Ausgabeordner liegen standardmäßig im Datenordner
auf F: (`paths.py`), egal von wo aus die Skripte starten.

### 1. Rohbilder erzeugen

**Empfohlen für den vollen Lauf: `full_run.py`.** Es nimmt die Einstellungen aus der Parameterzelle
des Notebooks (also genau das, was im Probelauf getestet wurde), schreibt wie das Notebook nach
`dataset_raw/` samt Protokoll und lässt sich pausieren und fortsetzen. Vorher den Notebook-Kernel
beenden (Kernel → Shut Down), sonst ist der Grafikspeicher belegt.

```powershell
.venv\Scripts\python.exe pipeline\full_run.py --dry-run
```

```powershell
.venv\Scripts\python.exe pipeline\full_run.py
```

- `--dry-run` zeigt nur den Plan: Seed-Bereiche, was schon fertig ist, Restzeit.
- **Pausieren:** Datei `PAUSE` im Datenordner anlegen (`F:\ML\train_data_gen\PAUSE`). Das Skript
  hält nach dem aktuellen Bild an, das Modell bleibt geladen. Datei löschen, dann geht es weiter.
- **Beenden:** Strg+C. Das angefangene Bild wird verworfen, alle fertigen bleiben.
- **Fortsetzen:** einfach wieder starten. Jedes vorhandene Bild (auch in `_rejected/`) wird
  übersprungen. Dank fester Seeds kommt derselbe Datensatz heraus wie ohne Unterbrechung.
- `--only wald haus` erzeugt nur bestimmte Klassen, die Seeds bleiben dieselben wie im vollen Lauf.
- `--count 50` erzeugt je Klasse nur die ersten 50 Bilder, mit denselben Seeds wie im vollen Lauf
  (Wald: 3000 bis 3049). Vorhandene zählen mit. Ein größeres `--count` oder ein Lauf ohne macht bei
  denselben Seeds weiter. Zusammen mit `--only`: nur x Bilder einer Klasse, z. B.

  ```bash
  .venv\Scripts\python.exe pipeline\full_run.py --only wald --count 50
  ```

- Wie im Notebook bricht das Skript ab, wenn `dataset_raw/` Bilder aus einem Lauf mit anderen
  Einstellungen enthält (zusätzlich geprüft: Bilder pro Klasse und Start-Seed). Modell, Auflösung,
  Schritte, CFG und Negativprompt gelten für den ganzen Ordner. Prompts und Negativbegriffe einer
  Klasse prüft es nur, solange von dieser Klasse noch Bilder liegen, und zwar gegen den jüngsten
  Lauf, der sie erzeugt hat.
- **Eine Klasse mit neuen Prompts neu erzeugen** (z. B. Wald): Prompts in der Parameterzelle ändern,
  `dataset_raw\wald` nach `_archiv\` verschieben, dann `--only wald` (zum Ausprobieren mit
  `--count`). Die anderen Klassen bleiben, wie sie sind.

**Grafikspeicher** (seit 08.12.2026): Die Umwandlung ins fertige Bild braucht kurz viel mehr Speicher
als die 30 Schritte davor. diffusers schaltet den VAE dafür bei jedem Bild auf fp32, sonst drohen
schwarze Bilder. Passt das nicht in die 16 GB, bricht der Windows-Treiber nicht ab, sondern lagert in
den Arbeitsspeicher aus, und der Lauf wird schleichend langsamer. Zwei Maßnahmen in `full_run.py`
halten die Spitze unter der Grenze. Beide ändern die Bilder nicht, das ist pixelgenau geprüft.

- **`free_gpu_cache()`** gibt nach jedem Bild den Speicher zurück, den PyTorch sonst für später
  festhält. Ohne wuchs dieser Vorrat über Stunden, und ein Bild brauchte am Ende 19 statt 7 s.
- **`encode_prompts` und `slim_down`** (in `generate_tiles.py`): Alle Prompts werden einmal vorab
  übersetzt. Danach kommen die Text-Encoder auf die CPU, und die LoRA-Zusatzschichten werden entladen,
  zusammen etwa 1,8 GB. Ohne lagerte jede Umwandlung 1,7 bis 1,9 GB aus, ein Bild brauchte 9,5 statt
  7,2 s.

So sieht ein gesunder Lauf im Task-Manager aus (Leistung, GPU der RTX 5070 Ti):
- **dedizierter GPU-Speicher:** ein Zacken je Bild. Der Sockel ist das UNet mit seinen 30 Schritten,
  der Zacken die Umwandlung im VAE, danach ist der Speicher wieder frei.
- **gemeinsamer GPU-Speicher:** bleibt flach.

Wächst der Sockel oder steigt der gemeinsame Speicher mit, lagert der Lauf aus.

![Task-Manager während des vollen Laufs: ein Speicher-Zacken je Bild, gemeinsamer GPU-Speicher flach](bilder/gpu_speicher_voller_lauf.png)

Die Prompts und ihre Regeln stehen in [prompts.md](prompts.md).

Alternativ das Skript direkt mit seinen eigenen Standardwerten (ohne Protokoll, ohne Fortsetzen):

```powershell
.venv\Scripts\python.exe pipeline\generate_tiles.py
```

Standard: Wiese, Wald, Feld, Haus mit je 1000 Bildern (Puffer für 15 bis 30 % Ausschuss), 1024 px,
30 Schritte, CFG 6.5, LoRA-Stärke 0.8. Jedes Bild hat einen eigenen Seed, die Seed-Bereiche der
Klassen sind getrennt, der Lauf ist damit reproduzierbar. Nur einzelne Klassen oder weniger Bilder:

```powershell
.venv\Scripts\python.exe pipeline\generate_tiles.py --classes wald haus --num-per-class 20
```

Klassen, Prompts und Negativprompt stehen in `CLASSES` und `NEGATIVE_PROMPT` in `generate_tiles.py`,
genauso wie in der Parameterzelle des Notebooks (`build_prompt` mit `LIGHTING`, `COLOR_ANCHOR` und
`STYLE_ANCHOR`).

Die Seed-Bereiche zählen über die gewählten Klassen hoch. Mit `--classes` kann eine Klasse deshalb andere
Seeds bekommen als im Lauf über alle Klassen. Dieselben Bilder entstehen nur mit derselben Auswahl und Anzahl.

**Neue Prompts erst ausprobieren:** `prompt_preview.py` erzeugt jede Variante mit ein paar Seeds
(ab 90000, kollidiert nicht mit dem Datensatz) nach `preview/<zeit>_<name>/` und legt je Klasse einen
Bogen an: links die Rohbilder, rechts ein Viertel als 64-px-Wabe. Der Rohordner bleibt unberührt.

```powershell
.venv\Scripts\python.exe pipeline\prompt_preview.py --classes wald feld
```

Ohne `--classes` alle Klassen, `--seeds` Bilder je Variante (Standard 3). Mit `--candidates datei.json`
lassen sich Varianten testen, ohne das Notebook zu ändern (Format im Kopf des Skripts).
Das Forschungsdesign sieht 600 Trainings- und 200 Validierungssprites je Klasse vor, mit Ausschuss
also etwa 1000 Rohbilder je Klasse.

### 1b. Farben angleichen

```powershell
.venv\Scripts\python.exe pipeline\grade_colors.py --preview 6
```

```powershell
.venv\Scripts\python.exe pipeline\grade_colors.py
```

`grade_colors.py` schreibt jedes Rohbild farblich angeglichen nach `dataset_graded/` (gleiche Namen,
Klassenordner und Erzeugungsprotokolle). In CIELAB, gemessen auf 128 px, angewandt auf das volle Bild:

1. Sättigung mal 0,8 für alle Klassen (`--saturation`), gegen das knallige Grün.
2. Helligkeit zu 80 % (`--strength`), Farbton zu 50 % (`--color-strength`) zum Median der Klasse.
   Der Farbton zieht schwächer, damit Klassen mit zwei Gesichtern (Feld grün und golden) nicht zu
   einem farblosen Mittelding werden.
3. Kontrast zur Hälfte Richtung Median der Klasse (`--contrast-strength`).
4. Gras in allen Klassen auf das Wiesengras (seit 08.12.2026, `--reference`, Standard
   `{"haus": "wiese", "wald": "wiese", "feld": "wiese"}`): Die Graspixel werden gemessen und zu 80 %
   auf das typische Wiesengras gezogen, mit weichem Rand. Die Wiese selbst wird über ihr Gras gemessen
   und zieht auch im Farbton zu 80 %.

Was als Gras zählt, hängt von der Klasse ab (Konstanten oben in `grade_colors.py`). Beim Haus
(`SUBJECT_CLASSES`) entfallen die Schritte 2 und 3, Dach und Wände behalten ihre Farben. Beim Feld gilt
eine feste Untergrenze von 65° im Farbton (`GRASS_HUE_MIN`), sonst zählt goldener Weizen als Gras. Beim
Wald (`GROUND_CLASSES`) wird nur die hellere Hälfte der Grünpixel gemessen, also der Boden zwischen den
Bäumen. Verschoben werden alle Grünpixel um denselben Betrag, die Bäume bleiben dunkler als der Boden.
`--preview N` schreibt nur
einen Vorher-nachher-Bogen (`grading_preview.png`). Jeder Lauf gleicht alle Bilder neu an (etwa
15 Minuten für 4 × 1000), Bilder ohne Rohbild fliegen raus. Ziele und Streuung vorher und nachher
stehen in `dataset_graded/grading.json`. Im Notebook ist das Abschnitt 2c (`GRADE_*`).

**Weiter in SpriteGen:** `import-images` (`configs/import.yaml`, `source`) liest `dataset_graded/`, sortiert die Bilder der
Ausschlussliste aus und baut den Datensatz. Ohne Angleichung (`GRADE_COLORS = False`) nimmt das Notebook die Rohbilder.

## Eigener Weg bis zum Datensatz (nicht für die Arbeit verwendet)

Die Schritte 2 bis 5 machen aus den Rohbildern ohne SpriteGen fertige Sprites. Für die Arbeit übernimmt das
`import-images` in SpriteGen. Hier dienen `crop_cells.py` und `postprocess_tiles.py` noch der Vorschau und der
Farbangleichung.

### 2. Zellen ausschneiden

```powershell
.venv\Scripts\python.exe pipeline\measure_pixel_grid.py
```

```powershell
.venv\Scripts\python.exe pipeline\crop_cells.py
```

`measure_pixel_grid.py` prüft, ob die Rohbilder ein regelmäßiges „Fake-Pixel“-Raster haben, und
schlägt dann eine Ausschnittgröße vor, bei der ein Sprite-Pixel genau einen Fake-Pixel trifft. Die
Spalte „Treffer“ zeigt, in wie vielen Bildern ein Raster zu finden war. Am 10.11.2026 waren es 14
von 90, die Rohbilder haben also kein durchgehendes Raster, und die Ausschnittgröße richtet sich
nach dem Inhalt.

`crop_cells.py` schneidet aus jedem Rohbild Ausschnitte von 512 px nach `dataset_cropped/<klasse>/`:
bei Wiese, Wald und Feld die vier Quadranten, beim Haus einen ums Gebäude. Der Haus-Ausschnitt wächst
in 128er-Stufen bis 1024 px, bis das Gebäude ganz in die Wabe passt (siehe Designentscheidungen).
Bei nahtlos erzeugten Bildern (steht im Protokoll `generation_params_*.json`) darf er über den
Bildrand umbrechen, ein Haus am Rand steht dann trotzdem mittig.
Findet die Suche kein Gebäude, nimmt sie von 9 Positionen die mit den meisten Kanten. Am Ende
steht, wie viele Haus-Ausschnitte welche Größe haben. Ein Ausschnitt heißt `<rohbild>_c<nummer>.png`, die
Zuordnung steht zusätzlich in `dataset_cropped/crop_sources.json`. Optionen: `--crop-size`,
`--crops` (für alle flächigen Klassen), `--only`, `--raw-dir`, `--out-dir`. Vor dem Schneiden
löscht das Skript die alten Ausschnitte der Klasse, Ausschnitte in `_rejected/` bleiben dort.

> **Methodik:** Ausschnitte aus demselben Rohbild sind stark korreliert. Beim Aufteilen in Training
> und Validierung gehören alle Ausschnitte eines Rohbilds in denselben Split.

Wer ohne Ausschneiden arbeiten will, lässt den Schritt weg und rechnet im nächsten Schritt die
ganzen Rohbilder um (im Notebook `CROP_CELLS = False`).

### 3. In Pixel-Art umrechnen

```powershell
.venv\Scripts\python.exe pipeline\postprocess_tiles.py --raw-dir F:\ML\train_data_gen\dataset_cropped
```

Ohne `--raw-dir` nimmt das Skript die ganzen Rohbilder aus `dataset_raw/`.

Pro Bild: Ausschnitt (512 px) oder Rohbild (1024 px) → 128 per BOX (mittelt das unregelmäßige
„Fake-Pixel“-Raster der Diffusion heraus), Quantisierung auf eine gemeinsame Palette ohne Dithering, 128 → 64 per Nearest Neighbor,
dann die Wabenmaske. Die Wabe hat die Spitze oben und ist 64 px hoch und 55,4 px breit, 2764 von
4096 Pixeln gehören dazu. Außerhalb ist das Sprite durchsichtig und magenta (255, 0, 255), genau wie
in SpriteGen und im Spiel. Die Palette (Standard 32 Farben, Median Cut) entsteht aus einer festen
Stichprobe von 60 Eingangsbildern über alle Klassen und wird als Farbfeld (`shared_palette_preview.png`)
und Hex-Liste (`shared_palette.json`) gespeichert.

Optionen: `--palette-colors`, `--palette-sample`, `--raw-dir`, `--out-mid`, `--out-final`, `--no-hex`.

Die Palette erst berechnen, wenn alle Klassen erzeugt sind. Sonst passt sie nur zu den Klassen,
die schon da sind.

### 4. Kuratieren

Contact-Sheets aus den fertigen Waben erzeugen (ein nummeriertes Raster pro Klasse). So sieht man,
was die Maske abschneidet:

```powershell
.venv\Scripts\python.exe pipeline\curate_tiles.py sheet
```

Sheets in `F:\ML\train_data_gen\contact_sheets\` ansehen und dort im Datenordner eine `rejects.txt`
anlegen, eine Zeile pro auszusortierendem Bild (Klasse + Index aus `<klasse>_index.txt`, `#` für
Kommentare):

```
wald 3
wald 17
haus 0
```

Rejects in allen Auflösungen anwenden. Nichts wird gelöscht, die Dateien landen in `_rejected/`:

```powershell
.venv\Scripts\python.exe pipeline\curate_tiles.py apply
```

Standard sind `rejects.txt` und die Ordner `dataset_64`, `dataset_128`, `dataset_cropped` und
`dataset_raw` im Datenordner, andere per `--rejects` und `--dirs`. Die Indizes beziehen sich auf den
ersten Ordner (den des Contact-Sheets), verschoben wird nach Dateinamen. Mit Ausschnitten trifft das
den Ausschnitt in `dataset_cropped`. Das Rohbild bleibt liegen, es hat noch andere Ausschnitte.

> **Achtung:** Die Indizes beziehen sich auf die Dateiliste zum Zeitpunkt des Sheets. `apply` pro
> Sheet nur **einmal** ausführen. Danach verschieben sich die Indizes, für eine zweite Runde zuerst
> neue Sheets erzeugen.

`rejects.txt` und die Protokolle `rejects_applied_<Zeit>.json` (Notebook) liegen bei den Daten auf F:.
Sie gehören zur Methodik, also beim Abschluss eines Datensatzes mitsichern.

### 5. Datensätze bauen

```powershell
.venv\Scripts\python.exe pipeline\organize_dataset.py
```

Das Skript leert die Zielordner nicht. Vor einem neuen Datensatz den alten Inhalt entfernen, im Notebook geht das per Option.

- `hex_dataset/<klasse>/` – die fertigen 64×64-Waben, ein Ordner pro Klasse. Das ist das Format von
  SpriteGen `data/hex/train`: Dort lesen der cDCGAN- und der LoRA-Trainer denselben Ordner, der
  LoRA-Trainer vergrößert selbst ×8 auf 512 px. Beide Modelle bekommen so dieselben Sprites, wie es
  das Fairness-Protokoll verlangt. In SpriteGen `data.root` in `configs/gan.yaml` und
  `configs/lora.yaml` auf diesen Ordner stellen.
- `lora_dataset/images/` + `metadata.jsonl` – dieselben Sprites ×8 auf 512 px, auf der
  Hintergrundfarbe, mit Caption im Hugging-Face-`imagefolder`-Format. Nur nötig für LoRA-Trainer
  außerhalb von SpriteGen (`--no-lora` lässt ihn weg).

Die Captions stehen in `CAPTIONS` in `organize_dataset.py` und sind dieselben wie in SpriteGen
`configs/lora.yaml`: fester Stil-Token plus Klassenwort (`pixeltile, meadow`, `pixeltile, forest`,
`pixeltile, farmland`, `pixeltile, house`). So bekommt das LoRA nur die Klasse als Information,
genau wie das GAN über sein Label.
