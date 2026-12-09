# TrainDataGen

Pipeline zum Erzeugen von Trainingsdaten für die Bachelorarbeit
**„Stilkonsistente Generierung von 2D-Pixel-Art-Tile-Sprites: LoRA-Finetuning im Vergleich zu einer GAN-Baseline“**.

Die Arbeit vergleicht ein per LoRA feinabgestimmtes Stable Diffusion 1.5 mit einem von Grund auf
trainierten conditional DCGAN. Dieses Projekt liefert die Daten für beide Modelle:

1. Kandidaten mit **SDXL + Tileset-LoRA** erzeugen und ihre **Farben angleichen** (alle Klassen aus
   einer Farbwelt, damit die Karten im Spiel zusammenpassen),
2. aus jedem Kandidaten **einzelne Zellen ausschneiden** und sie in echte Pixel-Art-Sprites
   (**64×64, Wabenform**) mit **einer gemeinsamen Farbpalette** umrechnen,
3. Fehlgriffe per **Contact-Sheet** aussortieren,
4. daraus **einen Datensatz für beide Modelle** bauen, im Format von SpriteGenLM
   (`data/hex/train/<klasse>/`), dazu einen **512-px-Export mit Captions** für andere LoRA-Trainer.

Klassen: **Wiese, Wald, Feld, Haus** (Forschungsdesign, Nachtrag vom 09.11.2026).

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
| `grade_colors.py` | Farbangleichung: Sättigung, Helligkeit, Farbton und Kontrast je Klasse, Gras ums Haus wie die Wiese | nein |
| `measure_pixel_grid.py` | prüft, ob die Rohbilder ein regelmäßiges Pixelraster haben, schlägt eine Ausschnittgröße vor | nein |
| `crop_cells.py` | schneidet einzelne Zellen aus den Rohbildern (Haus: ein Ausschnitt, in dessen Wabe das ganze Gebäude passt) | nein |
| `postprocess_tiles.py` | BOX-Downsample, gemeinsame Palette, Nearest-Downscale, Wabenmaske | nein |
| `curate_tiles.py` | Contact-Sheets erzeugen und Rejects in allen Auflösungen aussortieren | nein |
| `organize_dataset.py` | Datensatz für beide Modelle und LoRA-Export bauen | nein |
| `workflow.ipynb` | alle Schritte und Parameter an einem Ort (siehe unten) | nur Abschnitt 2 |

## Notebook

[`workflow.ipynb`](workflow.ipynb) bildet den ganzen Ablauf ab und ist der bequemste Weg. Alle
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
  Wabe ist (wie der Datenlader von SpriteGenLM es verlangt).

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
braucht CUDA 12.8 oder neuer. Version 2.13.0 mit CUDA 13.0 ist dieselbe wie in SpriteGenLM und läuft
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

| Rolle | Modell | Datei | Größe | Lizenz laut Civitai (Details unter „Lizenzen“) |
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

```bash
.venv\Scripts\python.exe full_run.py --dry-run
```

```bash
.venv\Scripts\python.exe full_run.py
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
  .venv\Scripts\python.exe full_run.py --only wald --count 50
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

![Task-Manager während des vollen Laufs: ein Speicher-Zacken je Bild, gemeinsamer GPU-Speicher flach](docs/gpu_speicher_voller_lauf.png)

Alternativ das Skript direkt mit seinen eigenen Standardwerten (ohne Protokoll, ohne Fortsetzen):

```bash
python generate_tiles.py
```

Standard: Wiese, Wald, Feld, Haus mit je 1000 Bildern (Puffer für 15 bis 30 % Ausschuss), 1024 px,
30 Schritte, CFG 6.5, LoRA-Stärke 0.8. Jedes Bild hat einen eigenen Seed, die Seed-Bereiche der
Klassen sind getrennt, der Lauf ist damit reproduzierbar. Nur einzelne Klassen oder weniger Bilder:

```bash
python generate_tiles.py --classes wald haus --num-per-class 20
```

Klassen, Prompts und Negativprompt stehen in `CLASSES` und `NEGATIVE_PROMPT` in `generate_tiles.py`,
genauso wie in der Parameterzelle des Notebooks (`build_prompt` mit `LIGHTING`, `COLOR_ANCHOR` und
`STYLE_ANCHOR`).

**Regeln für die Prompts** (seit 07.12.2026, damit die Karten eine Welt ergeben):

- **Ein Pixel-Stil für alle Klassen, und er steht vorn** (seit 08.12.2026). Ziel ist 16-Bit-Pixel-Art
  wie Kacheln eines Rollenspiels. `build_prompt` setzt `STYLE_ANCHOR` („16-bit pixel art, flat color
  shading, hard pixel edges, limited color palette“) direkt hinter das Trigger-Wort, weil SDXL frühe
  Wörter stärker gewichtet. Am Ende des Prompts wirkte er kaum: Wiese und Feld kamen als gemalte
  Texturen, Haus und Wald als Pixel-Art. Der Negativprompt schließt „painting, illustration“ aus.

- **Farben immer konsistent.** Jeder Prompt geht durch `build_prompt` und bekommt dieselbe
  Farbbeschreibung (`COLOR_ANCHOR`: gedämpfte, natürliche Farben). Keine Farbwörter, die dem
  widersprechen („vivid“, „bright green“, „dark“). Weil SDXL sich nur ungefähr daran hält, gleicht
  Schritt 1b die Farben danach zusätzlich an.
- **Gras hat in allen Klassen dieselbe Farbe** (seit 08.12.2026). Wiese, die Lücken im Wald, die
  Streifen im Feld und das Gras ums Haus sind dasselbe Salbeigrün. `COLOR_ANCHOR` nennt es deshalb
  ausdrücklich („sage green grass“), in den Varianten steht nur „grass“ ohne eigene Farbe.
- **Varianten nach dem Vorbild der Favoriten.** Alle Varianten einer Klasse folgen dem Bild, das in
  der Vorschau am besten gefiel. Wiese: derselbe Grasboden mit wechselnden Blumenfarben, eine Variante
  ohne Blumen. Wald: kleine Tannen auf Gras. Feld: goldene Reihen mit schmalen Grasstreifen. Haus:
  ein einzelnes Haus ohne Wege. Die Favoriten sind im Code mit `# <- Favorit` markiert.
- **Ein Maßstab für alle Klassen, alles von oben** (Zielgrößen seit 08.12.2026, in der 64-px-Wabe):

  | Motiv | Ziel | gemessen 08.12. (vorher) |
  |---|---|---|
  | Haus | 26–30 px breit | etwa 34 px |
  | Baumkrone | 10–12 px | 4–5 px |
  | Busch | 4–6 px | |
  | Blüte | 1–2 px, nur Farbtupfer | 5–6 px |
  | Feldreihe | 3–4 px | etwa 3 px |

  Den Maßstab liefert der Prompt („medium-sized“ bei den Bäumen, „tiny“ bei den Blumen, Gras „seen from
  high above“ statt hoher Halme), nicht ein anderer Ausschnitt je Klasse. „large“ ließ die Tannen klein
  oder machte verschneite Riesentannen, deshalb steht „snow“ im Wald-Negativ. Ein Pixel-Art-Pixel ist etwa 7
  Rohpixel groß und soll in jeder Klasse etwa ein Sprite-Pixel werden. Ein stärker gezoomter Ausschnitt
  würde die Pixel einer Klasse gröber machen als die der anderen.
- **Höchstens 77 CLIP-Tokens** je Prompt und je Negativprompt (mit `CLASS_NEGATIVE`). Danach
  schneidet SDXL ab, zuerst den Stil-Anker am Ende. `prompt_preview.py` zählt und warnt.

**Neue Prompts erst ausprobieren:** `prompt_preview.py` erzeugt jede Variante mit ein paar Seeds
(ab 90000, kollidiert nicht mit dem Datensatz) nach `preview/<zeit>_<name>/` und legt je Klasse einen
Bogen an: links die Rohbilder, rechts ein Viertel als 64-px-Wabe. Der Rohordner bleibt unberührt.

```bash
.venv\Scripts\python.exe prompt_preview.py --classes wald feld
```

Ohne `--classes` alle Klassen, `--seeds` Bilder je Variante (Standard 3). Mit `--candidates datei.json`
lassen sich Varianten testen, ohne das Notebook zu ändern (Format im Kopf des Skripts).
Das Forschungsdesign sieht 600 Trainings- und 200 Validierungssprites je Klasse vor, mit Ausschuss
also etwa 1000 Rohbilder je Klasse.

### 1b. Farben angleichen

```bash
.venv\Scripts\python.exe grade_colors.py --preview 6
```

```bash
.venv\Scripts\python.exe grade_colors.py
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

Die nächsten Schritte und `import-images` in SpriteGenLM (`configs/import.yaml`, `source`) lesen aus
`dataset_graded/`. Ohne Angleichung (`GRADE_COLORS = False`) nimmt das Notebook die Rohbilder.

### 2. Zellen ausschneiden

```bash
python measure_pixel_grid.py
```

```bash
python crop_cells.py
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

```bash
python postprocess_tiles.py --raw-dir F:\ML\train_data_gen\dataset_cropped
```

Ohne `--raw-dir` nimmt das Skript die ganzen Rohbilder aus `dataset_raw/`.

Pro Bild: Ausschnitt (512 px) oder Rohbild (1024 px) → 128 per BOX (mittelt das unregelmäßige
„Fake-Pixel“-Raster der Diffusion heraus), Quantisierung auf eine gemeinsame Palette ohne Dithering, 128 → 64 per Nearest Neighbor,
dann die Wabenmaske. Die Wabe hat die Spitze oben und ist 64 px hoch und 55,4 px breit, 2764 von
4096 Pixeln gehören dazu. Außerhalb ist das Sprite durchsichtig und magenta (255, 0, 255), genau wie
in SpriteGenLM und im Spiel. Die Palette (Standard 32 Farben, Median Cut) entsteht aus einer festen
Stichprobe von 60 Eingangsbildern über alle Klassen und wird als Farbfeld (`shared_palette_preview.png`)
und Hex-Liste (`shared_palette.json`) gespeichert.

Optionen: `--palette-colors`, `--palette-sample`, `--raw-dir`, `--out-mid`, `--out-final`, `--no-hex`.

Die Palette erst berechnen, wenn alle Klassen erzeugt sind. Sonst passt sie nur zu den Klassen,
die schon da sind.

### 4. Kuratieren

Contact-Sheets aus den fertigen Waben erzeugen (ein nummeriertes Raster pro Klasse). So sieht man,
was die Maske abschneidet:

```bash
python curate_tiles.py sheet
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

```bash
python curate_tiles.py apply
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

```bash
python organize_dataset.py
```

- `hex_dataset/<klasse>/` – die fertigen 64×64-Waben, ein Ordner pro Klasse. Das ist das Format von
  SpriteGenLM `data/hex/train`: Dort lesen der cDCGAN- und der LoRA-Trainer denselben Ordner, der
  LoRA-Trainer vergrößert selbst ×8 auf 512 px. Beide Modelle bekommen so dieselben Sprites, wie es
  das Fairness-Protokoll verlangt. In SpriteGenLM `data.root` in `configs/gan.yaml` und
  `configs/lora.yaml` auf diesen Ordner stellen.
- `lora_dataset/images/` + `metadata.jsonl` – dieselben Sprites ×8 auf 512 px, auf der
  Hintergrundfarbe, mit Caption im Hugging-Face-`imagefolder`-Format. Nur nötig für LoRA-Trainer
  außerhalb von SpriteGenLM (`--no-lora` lässt ihn weg).

Die Captions stehen in `CAPTIONS` in `organize_dataset.py` und sind dieselben wie in SpriteGenLM
`configs/lora.yaml`: fester Stil-Token plus Klassenwort (`pixeltile, meadow`, `pixeltile, forest`,
`pixeltile, farmland`, `pixeltile, house`). So bekommt das LoRA nur die Klasse als Information,
genau wie das GAN über sein Label.

## Designentscheidungen

- **Eine Farbwelt und ein Maßstab für alle Klassen** (07.12.2026). Im Spiel lagen die Karten wie
  ein Flickenteppich nebeneinander. Schon die echten Trainingssprites, zufällig gelegt, sahen so aus:
  knallgrüne Wiese (Chroma 72) neben grauem „Wald“ (16), jede Wiese etwas anders hell, Gras ums Haus
  gelber als die Wiese, Kohlköpfe so groß wie ein Haus. Ein Modell, das die Daten perfekt trifft,
  könnte es nicht besser. Deshalb: derselbe Farbanker in jedem Prompt, Wald und Feld von oben mit
  festem Maßstab, danach die Farbangleichung (Schritt 1b) und in SpriteGenLM eine gemeinsame
  Palette. Auf einer Testkarte aus 150 Rohbildern je Klasse sank der Farbabstand an den Kanten
  zufällig gelegter Karten von 34 auf 27 ΔE (gleiche Klasse) und von 58 auf 46 ΔE (verschiedene
  Klassen). Die gemeinsame Palette allein änderte daran nichts messbar, sie sorgt dafür, dass gleiche
  Flächen auch exakt dieselben Farben haben. Seit 08.12.2026 nennt der Farbanker das Gras
  ausdrücklich, damit es in allen vier Klassen dieselbe Farbe hat, die Varianten jeder Klasse
  folgen den Favoriten aus der Vorschau, und der Pixel-Stil steht vorn in jedem Prompt, damit alle
  Klassen im selben Stil kommen und nicht Wiese und Feld als gemalte Textur.
- **SDXL als Generator, SD 1.5 als Finetuning-Ziel.** Würden die Daten mit SD 1.5 erzeugt, würde
  man eher messen, wie gut ein SD-1.5-LoRA den Output von SD 1.5 nachbildet, und die GAN-Baseline
  wäre benachteiligt. Ein anderes Modell als Generator schwächt diese Zirkularität ab, beseitigt
  sie aber nicht. Das gehört als Limitation in die Methodik.
- **Erzeugen in 1024 px.** SDXL ist auf 1024×1024 trainiert und liefert nur dort gute Bilder.
  Direkt 64 px geht nicht, SDXL rechnet intern mit einem Achtel der Auflösung.
- **Ausschneiden statt Stauchen** (10.11.2026). Das SomeTile-LoRA ist auf Tileset-Blätter und
  Top-down-Karten trainiert. Ein 1024er Bild ist deshalb ein kleiner Kartenausschnitt aus vielen
  quadratischen Zellen, mit Wegen, Beeten und sichtbaren Zellkanten. Diese Struktur ist der Inhalt,
  den das LoRA gelernt hat, ein Negativprompt hält sie kaum auf. `crop_cells.py` schneidet deshalb
  einzelne Zellen aus. Kartenraster und Rand landen nicht mehr im Sprite, der Detailmaßstab stimmt
  besser (siehe nächster Punkt), und aus einem Rohbild werden bis zu vier Sprites. Weil diese
  Ausschnitte korreliert sind, dürfen sie nicht auf Training und Validierung verteilt werden.
- **Details im Maßstab des Sprites.** Mit 512er Ausschnitten fasst ein Sprite-Pixel 8×8 Pixel des
  Rohbilds zusammen, aus dem ganzen 1024er Bild wären es 16×16. Die Prompts verlangen trotzdem
  wenige, große Motive (z.B. 1 bis 3 Bäume) mit Details, die ein paar Sprite-Pixel füllen, und halten
  Wichtiges in der Mitte, weil die Wabe die Ränder abschneidet.
- **Haus-Ausschnitt passend zur Wabe** (10.11.2026). Ein fester 512er Ausschnitt hat große Häuser
  abgeschnitten, und die Suche nach den meisten Kanten landete bei mehreren Häusern oft zwischen
  zweien. Jetzt sucht `crop_cells.subject_box` das Gebäude: Was nicht nach Gras aussieht, ist
  Kandidat. Die Grasgrenze richtet sich nach dem vorherrschenden Farbton des Bilds, weil Strohdächer
  (25 bis 45°) und Gras (75 bis 100°, älteres Olivgras ca. 65°) sonst ineinanderlaufen. Öffnen mit
  ca. 50 px entfernt Wege, Zäune und Blumen. Der Ausschnitt wächst dann in 128er-Stufen
  (512 → 128 bis 1024 → 128 bleiben ganzzahlig), bis das Gebäude mit 5 % Rand in die Wabe passt.
  Bei mehreren Häusern gewinnt das, das seinen Ausschnitt am meisten füllt. Folge für die Methodik:
  Beim Haus fasst ein Sprite-Pixel je nach Gebäudegröße 8×8 bis 16×16 Pixel des Rohbilds zusammen,
  der Maßstab schwankt also innerhalb der Klasse. Bei älteren Bildern mit Hof und Mauer zählt die
  Mauer mit, dort wird es meist das ganze Bild.
- **Haus-Ausschnitt bricht über den Rand um** (11.11.2026). Im vollen Lauf lag bei vielen Häusern
  das Haus am Bildrand oder war über den Rand geteilt: `center_on_subject` rückt bei vielen weißen
  Blumen nicht das Haus in die Mitte. Ein Ausschnitt, der im Bild bleiben muss, wuchs dann bis aufs
  ganze Bild (161 von 1000). Weil die Bilder nahtlos sind, darf der Ausschnitt jetzt umbrechen. Die
  Suche verbindet dafür Flächen über den Rand hinweg und rollt jedes Gebäude vor dem Messen in die
  Mitte. Größen bei den 1000 Häusern: 512 px 292, 640 px 391, 768 px 203, 896 px 74, ganzes Bild 40;
  273 Ausschnitte brechen um. Ob eine Klasse nahtlos ist, liest `crop_cells.wraps` aus den
  Protokollen. Ohne Protokoll bleibt der Ausschnitt im Bild.
- **Kein festes Pixelraster.** `measure_pixel_grid.py` fand am 10.11.2026 nur in 14 von 90
  Rohbildern ein regelmäßiges Raster, mit Blockgrößen zwischen 2 und 8 px. Die Ausschnittgröße
  folgt deshalb dem Inhalt: 512 px ergibt vier Quadranten und bleibt mit 512 → 128 → 64 ganzzahlig.
- **Kein Rahmen, kein Gitter.** Das Tileset-LoRA macht aus flächigen Motiven gern eine einzelne
  Kachel mit Rand (Steinmauer um Wiesen, Baumring um Wald) und setzt Pflanzen als rechteckige
  Rasenstücke ein. Gegenmittel:
  - **Nahtlos-Modus** (`SEAMLESS_CLASSES`, Standard alle vier Klassen): zirkuläres Padding in allen
    Faltungen von UNet und VAE. Das Bild wird nahtlos kachelbar, ein Rahmen passt dann nicht mehr
    dazu, und jedes Sprite lässt sich nahtlos mit seiner Umgebung verbinden.
  - **Zentrieren** (`CENTER_CLASSES`, Standard Haus): Im Nahtlos-Modus kennt das Modell keine
    Bildmitte, das Haus kann über den Rand wandern. `center_on_subject` verschiebt das Bild danach
    zyklisch, bis das Motiv mittig liegt. Bei nahtlosen Bildern entsteht dabei keine Kante. Viele
    weiße Blumen lenken es ab, der Haus-Ausschnitt in `crop_cells.py` bricht deshalb zusätzlich
    über den Rand um (siehe oben).
  - Prompts mit „terrain“ statt „tile“ und „seamless“, Pflanzen im Feld als Getreide, Kohl oder
    Karottengrün statt „weeds“, keine Mohnblumen im Feld.
  - Negativbegriffe **pro Klasse** (`negative` in `TileClass`, `CLASS_NEGATIVE` im Notebook):
    Wald gegen Wege, Baumstümpfe und eckige Minecraft-/Terraria-Formen, Feld gegen rote Blumen und
    Gitter, Haus gegen Zaun, Mauer, Grundstücksrand, Dorf und Wege. So wirkt z.B. „blocky shapes“
    nur beim Wald.
  - Ausschneiden (siehe oben) schneidet einen verbliebenen Rand ohnehin weg.
- **Ein Prompt-Muster, ein Licht, ein Stil-Anker** (10.11.2026). `build_prompt` setzt jeden Prompt
  gleich zusammen: Boden oder Textur, ein bis zwei benannte Objekte, dieselbe Lichtbeschreibung für
  alle Klassen (`LIGHTING`, „soft natural daylight, even lighting“) und derselbe Stil-Anker
  (`STYLE_ANCHOR`, „flat color shading, hard pixel edges, limited color palette, crisp pixel art“).
  Vorher war mal ein einzelnes Hauptmotiv beschrieben, mal nur eine Fläche, und das Licht wechselte.
  „sunlight“, „shadows“ oder „dappled sunlight“ führen bei Juggernaut XL zu dunklen Bildern mit
  Lichtstrahlen, der Negativprompt schließt dramatisches Licht, Lichtstrahlen und Dunkelheit aus.
  „flat colors“ steht nicht mehr im Negativprompt, weil Pixel-Art von flächigen Farben lebt. Gegen
  den gemalten Look stehen dort jetzt „soft gradient, airbrushed“.
- **Höchstens 77 Tokens.** SDXL liest pro Prompt nur 77 Tokens und schneidet den Rest still ab.
  Prompts und Negativprompt bleiben darunter, das Notebook warnt sonst.
- **Weitere Prompt-Regeln** (08.12.2026, alle Prompts dagegen geprüft):
  - Was vorn steht, wirkt stärker: Trigger-Wort, Stil, dann das Motiv.
  - Stichworte statt Sätze, nur beschreiben, was zu sehen sein soll. Keine Verneinung im positiven
    Prompt („no other buildings“ ist deshalb raus), Ungewolltes gehört in den Negativprompt.
  - Wörter mit beobachteter Nebenwirkung meiden: „cornflowers“ (Halme wie im Kornfeld), „blue“
    (Wasser, Rohre), „large“ (Riesentannen), „lighter/darker grass“ (waagrechte Streifen).
  - Keine Zahlen, das Modell zählt nicht. Größenwörter wirken sprunghaft, also im Kurztest prüfen.
  - Keine Gewichtung wie `(wort:1.3)`: `diffusers` gibt den Text so weiter, das versteht nur
    Automatic1111 oder ComfyUI (oder `diffusers` mit Compel).
  - Immer nur eine Sache ändern und mit denselben Seeds vergleichen (`prompt_preview.py`).
- **BOX vor Nearest.** Die „Pixelblöcke“ von SDXL sind unregelmäßig. Ein direkter Nearest-Downscale
  träfe zufällige Stellen und wäre verrauscht. Der Flächenmittelwert auf 128 glättet das zuerst.
- **Über 128 px statt direkt auf 64 px.** Ein Vergleich am 09.11.2026 hat gezeigt: Direkt auf 64 px
  wirkt ruhiger, aber Konturen und Glanzlichter verblassen. Über 128 px bleibt mehr Kontrast.
- **Eine Palette für alles.** Alle Sprites stammen aus demselben Farbraum. Das sorgt für
  Stilkonsistenz und macht die Paletten-Treue messbar.
- **Wabenmaske wie im Spiel.** Gleiche Geometrie wie DorfGen (`HexGeometry.cs`) und SpriteGenLM
  (`spritegen/data/hexify.py`): Ein Pixel gehört zur Wabe, sobald es sie mit einer Fläche berührt.
- **Genauere Raster-Erkennung.** Werkzeuge wie *pixelart-cleaner* oder *pixeldetector* erkennen
  das Pixelraster direkt und liefern schärfere Ergebnisse. Sie sind bewusst nicht eingebunden,
  pixelart-cleaner unter anderem wegen seiner GPL-3.0-Lizenz. `measure_pixel_grid.py` nutzt nur
  dasselbe Prinzip (Autokorrelation der Kanten), der Code ist eigener.

## Unterschiede zu den Composer-Daten in SpriteGenLM

Format, Größe, Wabe, Hintergrund und Captions sind jetzt gleich. Es bleiben:

| Punkt | TrainDataGen | SpriteGenLM / Forschungsdesign |
|---|---|---|
| Datenquelle | SDXL + SomeTile-LoRA | 2×2 LPC-Teile, per Composer zu 64×64 zusammengesetzt |
| Klassen | Wiese, Wald, Feld, Haus | Forschungsdesign (09.11.2026): dieselben vier. `configs/data.yaml` in SpriteGenLM nennt noch drei |
| Klassengröße | 1000 Rohbilder je Klasse, mit Ausschnitten bis zu 4 Sprites je Rohbild (Haus 1), minus Ausschuss | 600 Training + 200 Validierung je Klasse |
| Aufteilung | kein Train/Val-Split, keine Datenstufen-Listen, kein `manifest.csv`. Bei einem Split nach Rohbild gruppieren | `train/`, `val/`, `levels/`, `manifest.csv` |

Welche Rolle die SDXL-Daten neben den Composer-Sprites spielen, ist offen (siehe Forschungsdesign,
Nachträge vom 05.11. und 09.11.2026).

## Lizenzen

Geprüft am 08.12.2026 an den Lizenzseiten und Freigaben auf Civitai (öffentliche API) und an der
Modellkarte bei Hugging Face. Im Forschungsdesign stehen sie im Nachtrag vom 08.12.2026.

| Modell | Autor | Lizenz | Namensnennung | Bilder kommerziell | Ableitungen |
|---|---|---|---|---|---|
| Juggernaut XL Ragnarok (Checkpoint) | KandooAI, mit RunDiffusion | CreativeML Open RAIL++-M | **Pflicht** | ja | ja, nur unter denselben Bedingungen |
| SomeTile Tile-set V1 (LoRA) | DotoroDev | CreativeML Open RAIL++-M | nicht nötig | ja (auch Modell) | ja, auch unter anderer Lizenz |
| Stable Diffusion XL 1.0 (Basis) | Stability AI | CreativeML Open RAIL++-M | – | – | Nutzungsbeschränkungen bleiben |
| diffusers (Bibliothek) | Hugging Face | Apache-2.0 | – | – | – |

- **Nennung für Juggernaut XL:** „Juggernaut XL (Ragnarok) von KandooAI/RunDiffusion,
  civitai.com/models/133005“. Der Autor erlaubt alles, auch den Verkauf der Bilder, und bittet nur um
  eine Nennung.
- **Erzeugte Bilder:** Der Lizenzgeber beansprucht keine Rechte daran. Verantwortlich ist, wer sie
  erzeugt, und die Nutzungsbeschränkungen (Anhang A der Lizenz) gelten auch für die Bilder.
- **Trainierte Modelle:** Die RAIL++-M-Lizenz zählt Modelle, die mit synthetischen Daten des Modells
  trainiert werden, zu den Ableitungen. Das cDCGAN und das SD-1.5-LoRA aus SpriteGenLM können darunter
  fallen. Wer sie weitergibt, gibt den Lizenzhinweis und die Nutzungsbeschränkungen mit.
