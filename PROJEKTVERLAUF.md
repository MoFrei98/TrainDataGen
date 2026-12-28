# Projektverlauf

Was in TrainDataGen getan wurde und warum. Neue Einträge kommen unten dazu.

**Ziel des Projekts:** Trainingsdaten für die Bachelorarbeit „Stilkonsistente Generierung von
2D-Pixel-Art-Tile-Sprites: LoRA-Finetuning im Vergleich zu einer GAN-Baseline“ erzeugen, und zwar
für beide Modelle: das SD-1.5-LoRA und das cDCGAN.

Ältere Einträge nennen Namen und Orte von damals: SpriteGenLM heißt heute
[SpriteGen](https://github.com/MoFrei98/SpriteGen), und die Skripte liegen seit dem 28.12.2026 unter `pipeline/`.

## Inhalt

- [05.11.2026 – Projekt angelegt](#05112026--projekt-angelegt)
- [05.11.2026 – Notebook workflow.ipynb](#05112026--notebook-workflowipynb)
- [05.11.2026 – Forschungsdesign aktualisiert](#05112026--forschungsdesign-aktualisiert)
- [09.11.2026 – Umstellung auf 64-px-Waben, Haus wieder dabei](#09112026--umstellung-auf-64-px-waben-haus-wieder-dabei)
- [09.11.2026 – Probelauf mit 3 Bildern pro Klasse vorbereitet](#09112026--probelauf-mit-3-bildern-pro-klasse-vorbereitet)
- [09.11.2026 – Alles auf F:, Prompts ohne Rahmen](#09112026--alles-auf-f-prompts-ohne-rahmen)
- [09.11.2026 – Vorbereitung des vollen Laufs](#09112026--vorbereitung-des-vollen-laufs)
- [10.11.2026 – Ausschneiden statt Stauchen, einheitliche Prompts](#10112026--ausschneiden-statt-stauchen-einheitliche-prompts)
- [11.11.2026 – Voller Lauf fertig, Haus-Ausschnitt über den Rand](#11112026--voller-lauf-fertig-haus-ausschnitt-über-den-rand)
- [27.11.2026 – full_run.py: nur x Bilder einer Klasse](#27112026--full_runpy-nur-x-bilder-einer-klasse)
- [07.12.2026 – Eine Welt statt Flickenteppich: Farben, Maßstab, Wald und Feld neu](#07122026--eine-welt-statt-flickenteppich-farben-maßstab-wald-und-feld-neu)
- [08.12.2026 – Lizenzen der Bildmodelle im Forschungsdesign](#08122026--lizenzen-der-bildmodelle-im-forschungsdesign)
- [08.12.2026 – Voller Lauf mit Farbanker und Maßstab](#08122026--voller-lauf-mit-farbanker-und-maßstab)
- [08.12.2026 – Rolle der Composer-Sprites](#08122026--rolle-der-composer-sprites)
- [09.12.2026 – Ende des vollen Laufs, Farbangleichung und Import](#09122026--ende-des-vollen-laufs-farbangleichung-und-import)
- [09.12.2026 – Kuratieren mit Messwerten](#09122026--kuratieren-mit-messwerten)
- [28.12.2026 – Repo öffentlich, aufgeräumt für die Abgabe](#28122026--repo-öffentlich-aufgeräumt-für-die-abgabe)
- [Beobachtungen an den Skripten](#beobachtungen-an-den-skripten)
- [Offen](#offen)

---

## 05.11.2026 – Projekt angelegt

### Ausgangslage

Vier Skripte lagen ohne Projektstruktur im OneDrive-Ordner `DorfGen/train_data_gen`:

| Skript | Aufgabe |
|---|---|
| `generate_tiles.py` | Rohbilder mit SDXL + Tileset-LoRA „SomeTile“ erzeugen |
| `postprocess_tiles.py` | BOX-Downsample auf 128 px, gemeinsame Palette, Nearest auf 32 px |
| `curate_tiles.py` | Contact-Sheets erzeugen, Rejects in allen Auflösungen aussortieren |
| `organize_dataset.py` | GAN-Dataset (Klassenordner) und LoRA-Dataset (Bilder + Captions) bauen |

Es gab kein Git, keine Abhängigkeitsliste und keine Anleitung. Die Skripte verweisen für Setup und
Designentscheidungen auf ein README, das es noch nicht gab.

### Was getan wurde und warum

**`requirements.txt`**
- PyTorch wird **separat** mit CUDA-Build installiert (`--index-url .../cu130`). Auf PyPI gibt es
  für Windows nur die CPU-Version, und die RTX 5070 Ti braucht CUDA 12.8 oder neuer.
- Mindestversionen statt fester Versionen: Die passende torch-Version hängt vom CUDA-Build ab, eine
  feste Version würde schnell kollidieren. Welche Versionen ein Lauf tatsächlich nutzt, protokolliert
  das Notebook (siehe unten).
- `peft` steht drin, weil `diffusers` es für `load_lora_weights` braucht.
- Geprüft per `pip install --dry-run`: Die Liste löst sich auf (u. a. diffusers 0.42.1,
  transformers 5.22.1, Pillow 13.0.0, numpy 2.5.4).

**`README.md`**
- Installation, Modelle (Civitai-Links, erwartete Pfade), Ablauf mit allen Befehlen.
- Die Designentscheidungen, auf die die Skripte verweisen: SDXL als Generator gegen die
  Zirkularität, BOX vor Nearest, eine Palette für alles, GPL-Grund gegen pixelart-cleaner.
- Ein Hinweis, dass `curate_tiles.py apply` pro Sheet nur einmal laufen darf. Danach verschieben
  sich die Indizes, und ein zweiter Lauf würde andere Bilder aussortieren.
- Eine Tabelle mit den **Abweichungen vom Forschungsdesign**. Die Skripte bilden einen älteren
  Stand ab (6 Klassen, 32 px, SDXL-Daten). Seit dem 28.10.2026 sieht das Design 3 Klassen,
  64-px-Waben und Composer-Sprites aus LPC-Teilen vor. Die Skripte wurden bewusst nicht geändert.
  Die Abweichung ist dokumentiert, damit die Entscheidung beim Nutzer bleibt.

**`.gitignore`**
- Modelle (`*.safetensors`, mehrere GB) und alle erzeugten Daten bleiben draußen. Die Daten lassen
  sich aus Seeds und Parametern neu erzeugen und sind für Git zu groß.
- `rejects.txt` ist bewusst **nicht** ausgeschlossen. Die Auswahl beim Kuratieren gehört zur
  Methodik und soll nachvollziehbar bleiben.

**Tests**
- `postprocess_tiles.py`, `curate_tiles.py` und `organize_dataset.py` liefen mit synthetischen
  Bildern durch, einmal mit Pillow 10.4/numpy 1.26 und einmal mit Pillow 13/numpy 2.5 (ohne
  Deprecation-Warnungen).
- `generate_tiles.py` ist **nicht getestet**, weil die SDXL-Modelle noch nicht im Projekt liegen.

### GitHub

- Privates Repository (seit 28.12.2026 öffentlich) [MoFrei98/TrainDataGen](https://github.com/MoFrei98/TrainDataGen). Es ist
  privat, weil die Arbeit noch läuft. Öffentlich machen geht jederzeit.
- Die GitHub CLI (`gh` 2.103.3) wurde per winget installiert und angemeldet. Das Repository wurde im
  Browser angelegt, wo der Nutzer schon angemeldet war. Gepusht wird über die Anmeldung von `gh`.

### Umzug aus OneDrive

- Von `OneDrive/.../DorfGen/train_data_gen` nach `C:\Users\morri\PycharmProjects\train_data_gen`.
- **Warum:** OneDrive synchronisiert den `.git`-Ordner mit, was bei Git-Repositories zu
  Konflikten führen kann. Außerdem liegen dort die anderen Python-Projekte (z. B. `SpriteGenLM`).
- Ein direktes Verschieben ging nicht, weil der Ordner gesperrt war. Deshalb wurde kopiert, beide
  Ordner verglichen (gleicher Inhalt, gleicher Commit) und erst dann das Original gelöscht.

---

## 05.11.2026 – Notebook `workflow.ipynb`

### Was

Ein Notebook, das den ganzen Ablauf in sechs Abschnitten abbildet: Parameter, Umgebung prüfen,
Rohbilder erzeugen (Probelauf + voller Lauf), Nachbearbeiten, Kuratieren, Datensätze bauen,
Übersicht.

### Warum so gebaut

- **Alle Parameter in einer Zelle.** Vorher waren sie über vier Skripte verteilt (Konstanten oben
  in jeder Datei). Das Notebook setzt die Modulkonstanten der Skripte und ruft deren Funktionen auf.
  So gibt es keine zweite Implementierung, und die Skripte laufen weiterhin über die Kommandozeile.
- **Probelauf vor dem vollen Lauf.** Ein voller Lauf dauert mehrere Stunden. Der Probelauf erzeugt
  wenige Bilder mit denselben Seeds wie der Anfang des vollen Laufs, zeigt sie roh, mit Palette und
  in der Endgröße und schätzt die Gesamtdauer.
- **Protokoll pro Lauf** (`dataset_raw/generation_params_<Zeit>.json`): Parameter, Prompts,
  Seed-Bereiche, Scheduler, Paketversionen und Git-Commit. Das braucht die Methodik, um den
  Datensatz vollständig zu beschreiben.
- **Fortsetzen nach Abbruch:** Klassen, deren Bilder schon alle da sind, werden übersprungen.
  Aussortierte Bilder in `_rejected/` zählen als vorhanden, damit ein erneuter Lauf sie nicht
  wiederherstellt.
- **Schutz vor doppeltem Aussortieren:** Rejects werden nur angewendet, solange die Klassenordner
  genau zum Contact-Sheet passen. Die aussortierten Dateien werden mit Namen protokolliert
  (`rejects_applied_<Zeit>.json`).
- **Palette als Hex-Liste** (`shared_palette.json`), damit sie später für die Paletten-Treue genutzt
  werden kann. Dazu ein echtes Farbfeld als Vorschau (siehe Beobachtungen unten).
- **Datensatzordner vor dem Bauen leeren** (abschaltbar). `organize_dataset.py` kopiert nur hinzu,
  alte Bilder blieben sonst liegen.
- **Übersicht mit Klassenbalance:** Das Forschungsdesign verlangt gleich viele Sprites je Klasse.
- Die Kommentare in der Parameterzelle nennen, wo das Forschungsdesign andere Werte vorsieht.

### Test

- Das Notebook lief komplett mit einer Attrappe für SDXL (Ersatz für `torch` und `diffusers`, liefert
  Zufallsbilder) auf Testdaten durch, inklusive der GPU-Abschnitte.
- Geprüft wurde: Die Seed-Bereiche stimmen mit `generate_tiles.py` überein, ein zweiter voller Lauf
  überspringt fertige Klassen, ein zweites Anwenden derselben Rejects wird blockiert, und die
  richtigen Dateien landen in `_rejected/`.
- Mit echtem SDXL ist das Notebook noch nicht gelaufen.

### Begleitende Änderungen

- `requirements.txt`: `ipykernel` für das Notebook.
- `.gitignore`: `dataset_*/` (deckt auch andere Größen wie `dataset_64/` ab), `preview/`,
  `shared_palette.json`, `.ipynb_checkpoints/`.
- `README.md`: Abschnitt zum Notebook, Abweichungstabelle verweist auf das Notebook.

---

## 05.11.2026 – Forschungsdesign aktualisiert

- Sicherung: `Forschungsdesign (Backup vor Ergaenzungen 2026-11-05).docx`, wie bei den bisherigen
  Nachträgen.
- Neuer Abschnitt **„Nachträge (Stand 05.11.2026)“** vor den Quellen: Pipeline, Notebook und
  Protokoll, Begründung für SDXL, Abweichungen vom Stand 28.10., Lizenz, Teststand.
- Neuer offener Punkt: **Rolle der SDXL-Daten neben den Composer-Sprites klären.**
- Wie die bisherigen Nachträge als nachverfolgte Änderung (Autor „Claude“) eingefügt, damit die
  Ergänzung in Word sichtbar ist und angenommen oder abgelehnt werden kann.
- **Warum:** Das Forschungsdesign beschreibt die Datenlage bisher nur über den LPC-Composer. Eine
  zweite Datenquelle betrifft die Referenz für den KID und gehört deshalb dokumentiert, auch solange
  ihre Rolle offen ist.

---

## 09.11.2026 – Umstellung auf 64-px-Waben, Haus wieder dabei

### Ausgangslage

Ziel sind 64×64-Sprites, die auf die Wabenkarte von DorfGen passen und auf denen man einzelne Bäume
und Details erkennt. Die Pipeline erzeugte bisher 32-px-Quadrate in sechs Klassen. Außerdem ist die
Klasse **Haus wieder dabei** (Entscheidung des Nutzers am 09.11.2026). Am 28.10. war sie gestrichen
worden, weil der LPC-Composer nur 17 Bauweisen hergab.

### Vorüberlegungen

- **Warum 1024 px erzeugen?** SDXL ist auf 1024×1024 trainiert und liefert nur dort gute Bilder.
  Direkt 64 px geht nicht, SDXL rechnet intern mit einem Achtel der Auflösung (8×8 wären zu wenig).
- **Wie viel Detail passt in 64 px?** Ein Sprite-Pixel fasst 16×16 Pixel des Rohbilds zusammen.
  Feinere Details verschwinden. Ein Baum braucht im Rohbild etwa 200 px Breite, um im Sprite als
  Baum erkennbar zu sein (etwa 13 px). Mehr Detail pro Baum gibt es nur mit weniger, größeren
  Bäumen. Die Composer-Sprites aus SpriteGenLM zeigen den Zielkonflikt: realistisches Blattwerk über
  die ganze Fläche, aber keine einzelnen Bäume.
- **Über 128 px oder direkt auf 64 px?** An einem synthetischen Waldbild verglichen. Direkt auf
  64 px wirkt ruhiger, aber Konturen und Glanzlichter verblassen. Über 128 px bleibt mehr Kontrast.
  Deshalb bleibt `INTERMEDIATE_SIZE = 128`.
- **Format aus SpriteGenLM übernommen.** Dort lesen cDCGAN- und LoRA-Trainer dieselben 64-px-Waben
  aus `data/hex/train/<klasse>/` (RGBA, außen durchsichtig und magenta), der LoRA-Trainer
  vergrößert selbst ×8. Wenn TrainDataGen genau dieses Format liefert, können beide Trainer die
  SDXL-Daten ohne Umbau lesen, und beide Modelle bekommen dieselben Sprites (Fairness-Protokoll).

### Was getan wurde

**Skripte** (bisher bewusst unverändert, jetzt an den Stand des Forschungsdesigns angepasst)
- `generate_tiles.py`: Klassen Wiese, Wald, Feld, Haus (Dorf und Wasser entfernt, sie stehen in der
  Git-Historie). Neue Prompts: wenige, große Motive, Details im Maßstab des Sprites, Wichtiges in
  der Mitte. Haus ist ein einzelnes Gebäude mittig mit etwas Umgebung. Negativprompt ergänzt um
  angeschnittene Objekte, Cartoon-Look und flache Farben. CFG 6,5 statt 5,5 und LoRA-Stärke 0,8 statt
  0,85, damit Anzahl und Lage der Objekte eher eingehalten werden. Beides ist im Probelauf zu prüfen.
- `postprocess_tiles.py`: Endgröße 64 px, danach die **Wabenmaske**. Die Geometrie ist aus
  SpriteGenLM übernommen (`hexify.py`, wie `HexGeometry.cs` im Spiel), außen Alpha 0 und
  magenta. Die Palettenvorschau ist jetzt ein echtes Farbfeld (vorher eine gestauchte Collage), die
  Palette wird zusätzlich als `shared_palette.json` gespeichert.
- `curate_tiles.py`: Contact-Sheets standardmäßig aus `dataset_64/`, damit man beim Aussortieren
  sieht, was die Maske abschneidet. Vorschaubilder 128 px (genau 2×).
- `organize_dataset.py`: baut `hex_dataset/<klasse>/` im Format von SpriteGenLM (für beide Modelle)
  und `lora_dataset/` mit 512-px-Bildern (×8 per Nearest) und Captions für LoRA-Trainer außerhalb
  von SpriteGenLM. Captions wie in SpriteGenLM `configs/lora.yaml`: `pixeltile, meadow|forest|farmland|house`.

**Notebook:** Parameter auf denselben Stand. Neu sind `HEX_MASK`, `BACKGROUND`,
`BUILD_LORA_EXPORT`, `LORA_UPSCALE` und `CAPTIONS`. Die Vorschau zeigt jedes Bild roh, mit 128 px
und als 64-px-Wabe. Die Übersicht prüft jedes Sprite auf Größe und Pixel außerhalb der Wabe.

**Doku:** README (Pipeline, Befehle, Designentscheidungen, Unterschiede zu den Composer-Daten),
`.gitignore` (`hex_dataset/`), Forschungsdesign (Nachtrag vom 09.11.2026, siehe unten).

### Test

- Notebook komplett mit SDXL-Attrappe auf Testdaten und Skripte über die Kommandozeile: Sprites
  sind 64×64 RGBA mit genau 2764 sichtbaren Pixeln, LoRA-Export 512×512, Captions stimmen.
- Die Wabenmaske ist pixelgleich mit `spritegen.data.hexify.hex_mask` (32, 64 und 128 px).
- `spritegen.data.loading.load_arrays(..., shape="hex")` aus SpriteGenLM liest `hex_dataset/` ohne
  Fehler.
- Mit echtem SDXL ist weiterhin nichts gelaufen.

### Forschungsdesign

- Sicherung: `Forschungsdesign (Backup vor Ergaenzungen 2026-11-09).docx`.
- Neuer Abschnitt **„Nachträge (Stand 09.11.2026)“**: Haus wieder dabei (vier Klassen), TrainDataGen
  auf 64-px-Waben im Format von SpriteGenLM, Details im Maßstab des Sprites, Vergleich der
  Downscale-Wege. Offene Punkte ergänzt.
- Wieder als nachverfolgte Änderung (Autor „Claude“).

---

## 09.11.2026 – Probelauf mit 3 Bildern pro Klasse vorbereitet

### Ziel

Vor der Massenproduktion nur 3 Bilder pro Klasse erzeugen und ansehen.

### Was getan wurde und warum

- **torch war die CPU-Version.** In der Projekt-`.venv` lag `torch 2.15.0+cpu`, vermutlich aus einem
  einfachen `pip install -r requirements.txt`. Ersetzt durch `torch 2.13.0+cu130`, dieselbe Version
  wie in SpriteGenLM, die laut Forschungsdesign auf der RTX 5070 Ti läuft. Der pip-Cache lag dabei
  auf `F:\ML\pip-cache`. README warnt jetzt ausdrücklich vor der CPU-Version.
- **Speicherplatz:** Auf C: waren nur noch 19 GB frei (97 % belegt). Die Modelle liegen deshalb unter
  `F:\ML\models`, der Hugging-Face-Cache unter `F:\ML\hf-cache`.
- **Modelle geladen** (mit Zustimmung des Nutzers) und per SHA256 gegen die Angaben von Civitai
  geprüft: Juggernaut XL Ragnarok (SDXL 1.0, 6,62 GB, verlangt Namensnennung) und SomeTile V1
  (SDXL 1.0, 0,21 GB). Vorher geprüft: Das SomeTile-LoRA ist für SDXL 1.0 gemacht und passt damit
  zur Pipeline.
- **Probelauf im Notebook:** `PREVIEW_IMAGES_PER_CLASS = 3`. Jeder Probelauf bekommt einen eigenen
  Ordner `preview/<Zeit>_cfg<CFG>_lora<Stärke>/` mit `params.json`, Rohbildern, fertigen Waben und
  Vorschaubildern. Ältere Läufe bleiben erhalten, damit sich Einstellungen vergleichen lassen. Die
  Seeds sind dieselben wie beim vollen Lauf.
- Modellpfade im Notebook und in `generate_tiles.py` auf `F:\ML\models` umgestellt.

### Fehler beim ersten echten Lauf

- `build_pipeline()` brach ab mit `'StableDiffusionXLPipeline' object has no attribute
  'enable_vae_slicing'`. In diffusers 0.42 gibt es die Funktion nur noch am VAE. Ersetzt durch
  `pipe.vae.enable_slicing()`. Laden des Checkpoints, LoRA und GPU-Transfer liefen schon vorher.
- Mit einer winzigen SDXL-Testpipeline (`hf-internal-testing/tiny-stable-diffusion-xl-pipe`) auf der
  GPU geprüft, dass Pipeline-Aufbau und `generate_for_class` mit diffusers 0.42.1 durchlaufen.
- Prompt-Längen mit dem echten SDXL-Tokenizer gezählt: alle unter der Grenze von 77 Tokens (längster
  Prompt 38, Negativprompt 66). Das Notebook warnt jetzt, wenn ein Prompt zu lang wird, weil SDXL
  den Rest sonst still abschneidet.
- Notebook: `generate_tiles` wird beim Laden der Pipeline neu importiert, damit Änderungen am Skript
  ohne Kernel-Neustart wirken. Harmlose Warnungen (tqdm ohne ipywidgets, fehlende Symlinks im
  HF-Cache unter Windows) sind ausgeblendet.
- Nach einem Kernel-Neustart lief „Pipeline laden“ als erste Zelle und brach mit
  `NameError: project_path` ab. Jede Codezelle nach der Einrichtung prüft jetzt, ob Abschnitt 0
  gelaufen ist, und sagt sonst klar, was zu tun ist.

---

## 09.11.2026 – Alles auf F:, Prompts ohne Rahmen

### Daten nur noch auf F:

- **Anlass:** Der erste Probelauf landete unter `C:\...\train_data_gen\preview`, weil `WORK_DIR` der
  Projektordner war. C: ist fast voll. Vorgabe des Nutzers: auf keinen Fall auf C: speichern.
- Neues Modul `paths.py`: `DATA_DIR = F:\ML\train_data_gen` (änderbar über `TRAIN_DATA_DIR`),
  `MODELS_DIR = F:\ML\models`, und `HF_HOME = F:\ML\hf-cache`, bevor diffusers geladen wird. Alle vier
  Skripte nehmen ihre Standardpfade daraus, auch `curate_tiles.py apply` (Rejects-Datei und Ordner
  jetzt mit Standardwert).
- Notebook: `WORK_DIR = F:\ML\train_data_gen`. Die Einrichtungszelle bricht ab, wenn `WORK_DIR` oder
  `HF_HOME` auf C: zeigen. Geändert wurden nur diese Zeilen, die Ausgaben des Nutzers blieben im
  Notebook erhalten.
- Der Probelauf `20261109_143343_cfg6.5_lora0.8` liegt jetzt unter `F:\ML\train_data_gen\preview\`.
- Getestet: Notebook und Skripte schreiben mit Standardpfaden nur nach F:, die Sperre greift.

### Versehentlicher voller Lauf

- Neben dem Probelauf lief auch Abschnitt 2b (voller Lauf) an, noch mit den alten Prompts und nach C:.
  Mit Zustimmung des Nutzers über die Jupyter-API unterbrochen (wie Kernel → Interrupt), die Pipeline
  blieb geladen. Die 69 erzeugten Wiesenbilder liegen in
  `F:\ML\train_data_gen\_archiv\20261109_143525_voller_lauf_alte_prompts\`, nicht in `dataset_raw`,
  damit sie sich nicht mit Bildern aus den neuen Prompts mischen.
- Neuer **Schutz im Notebook:** Enthält `dataset_raw/` Bilder aus einem Lauf mit anderen Prompts oder
  Einstellungen (laut `generation_params_*.json`), bricht der volle Lauf ab. Ohne diesen Schutz
  hätte „Fortsetzen“ alte, vollständige Klassen übersprungen und alte und neue Bilder gemischt.
  Getestet: gleiche Einstellungen überspringen, geändertes CFG bricht ab.

### Prompts ohne Rahmen und Gitter

- **Rückmeldung zum Probelauf:** Haus gefällt. Bei allen Klassen stört ein Rahmen am Rand (Bäume,
  Steine, Zäune, Hecken), die Felder zeigen Gitter aus Quadraten und zu wenig Pflanzen.
- **Vermutete Ursache:** Das Tileset-LoRA ist auf Kacheln trainiert, die oft einen Rand haben, und
  das Wort „tile“ verstärkt das.
- **Änderungen:** „top-down rpg tile“ → „top-down rpg terrain, seamless“, „game asset“ entfällt.
  Formulierungen wie „… around“, die Zäune ringsum begünstigen, sind raus, dafür „continuing past the
  edges“ oder „open grass“. Felder: geschwungene Furchen, sichtbare Pflanzen (Getreide, Kohl,
  Karottengrün, Unkraut), unregelmäßiger Boden. Negativprompt: Rahmen, Einfassung, Zaun am Rand, Ring
  aus Bäumen, Steine am Rand, Gitter, Schachbrett, quadratische Parzellen, Kachelmuster. Dafür
  „anti-aliased“, „soft gradient“, „signature“, „jpeg artifacts“, „creature“ und „UI“ gestrichen,
  damit der Negativprompt unter 77 Tokens bleibt (jetzt 71, längster Prompt 37).
- Skript und Notebook haben dieselben Prompts. Ob die Rahmen damit verschwinden, zeigt erst der
  nächste Probelauf. Dieselben Seeds erlauben den direkten Vergleich mit dem ersten. Falls doch noch
  Rahmen bleiben, wären die nächsten Hebel: LoRA-Stärke senken oder die Rohbilder vor dem
  Verkleinern mittig zuschneiden.

### Zweiter Probelauf (14:52) und Nahtlos-Modus

- **Ergebnis:** Haus weiterhin gut. Aber: Alle drei Wiesen haben wieder einen Rand (Steinmauer,
  Blumenhecke). Ein Feld zeigt grüne Rechtecke mit Heuballen in einem gerahmten Weizenfeld, ein
  anderes ist eine fotografische Nahaufnahme von Ähren. Die Waldbilder sind dunkel und haben
  diagonale Lichtstrahlen, die „Kiefern“ wurden zu Farnsternen.
- **Ursachen:**
  - Grüne Rechtecke: Prompt „harvested field … some green weeds“. Das Tileset-LoRA kennt Grünflächen
    als rechteckige Rasenstücke wie in RPG-Tilesets und setzt das „Unkraut“ so ins Feld.
  - Rand bei Wiesen: Ohne Motiv in der Mitte macht das LoRA aus dem Bild eine einzelne Kachel und
    verziert deren Rand. Negativbegriffe allein reichen dagegen nicht.
  - Licht im Wald: „dappled sunlight“, „sunlight through leaves“ und „soft shadows“ erzeugen bei
    Juggernaut XL, einem eher filmisch-fotografischen Modell, dramatisches Licht.
- **Nahtlos-Modus** (`set_seamless` in `generate_tiles.py`, `SEAMLESS_CLASSES` im Notebook):
  zirkuläres Padding in allen Faltungen von UNet und VAE, ein bekannter Trick für kachelbare
  Texturen. Ein Rahmen ergibt dann keinen Sinn mehr. Standard für Wiese, Wald und Feld, nicht für
  Haus, damit das Haus nicht über den Rand wandert. Lässt sich ohne Neuladen der Pipeline
  umschalten und steht in `params.json` und im Protokoll. Der Mischschutz vergleicht ihn mit.
- **Prompts:** Wald mit runden Laubbäumen und „bright daylight“, ohne Licht- und Schattenbegriffe,
  ohne Kiefern. Feld: „seen from high above, rows of wheat plants“ gegen die Nahaufnahme, „short
  stubble rows and a few scattered hay bales“ statt „green weeds“. Negativprompt um „dramatic
  lighting, light rays, dark“ ergänzt, dafür „text“ und „cropped objects“ gestrichen (74 Tokens).
- **Test:** Mit der Mini-SDXL-Pipeline auf der CPU geprüft, dass das Umschalten aller 65 Faltungen
  funktioniert und die Erzeugung durchläuft. Ob die Ränder wirklich verschwinden, zeigt erst der
  nächste Probelauf mit dem echten Modell. Die GPU war während der Änderung vom Notebook belegt.

### Dritter Probelauf (15:17): Haus nahtlos, Negativbegriffe pro Klasse

- **Ergebnis:** Wiese ohne Rand, Wald ohne Baumring, der Nahtlos-Modus wirkt. Aber:
  - Haus (noch ohne Nahtlos-Modus) hat weiter Zaun bzw. Grundstücksrand. Wunsch des Nutzers:
    Auch Häuser sollen sich nahtlos mit der Umgebung verbinden lassen.
  - Wald: eckige Heckenblöcke wie in Minecraft/Terraria, Birkenstümpfe und ein langer Ast, der wie
    ein Weg wirkt. Das LoRA greift im Nahtlos-Modus stärker auf seinen Tileset-Baukasten zurück,
    „bright daylight“ schob das Ganze zusätzlich in Richtung bunter Cartoon. Gewünscht: keine Wege,
    nichts Eckiges.
  - Feld: viel zu viel Mohn, obwohl der Prompt nur „a few poppies“ sagte. In 64 px wird daraus rotes
    Rauschen.
- **Haus nahtlos + zentriert:** `SEAMLESS_CLASSES` jetzt mit Haus. Weil das Modell im Nahtlos-Modus
  keine Bildmitte kennt, verschiebt `center_on_subject` (`CENTER_CLASSES`) das fertige Bild
  zyklisch, bis das Motiv mittig liegt. Motiv = die 10 % der Pixel, die am stärksten von der
  mittleren Bildfarbe abweichen. Deren Mitte wird als Kreismittelwert bestimmt. An den drei echten
  Hausbildern getestet: Nach fünf beliebigen Verschiebungen (Haus über den Rand) kommt jedes Mal
  pixelgenau dasselbe zentrierte Bild heraus. Haus-Prompts ohne „farmhouse“ und „dirt path leading
  out of the image“, stattdessen „surrounded by open meadow“.
- **Negativbegriffe pro Klasse** (`TileClass.negative`, `CLASS_NEGATIVE` im Notebook): Der
  gemeinsame Negativprompt ist auf 41 Tokens geschrumpft (Qualität, Licht, Stil). Pro Klasse kommen
  eigene Begriffe dazu, zusammen höchstens 68 Tokens:
  - Wald: path, trail, road, fallen log, tree stumps, blocky shapes, square hedges, maze, minecraft,
    terraria
  - Feld: poppies, red flowers, red dots, Gitter und Rahmen
  - Haus: fence, wall, fenced yard, enclosure, property border, square plot, frame, border, grid
  - Wiese: Rahmen, Steine am Rand, Gitter
  So stört z.B. „path“ beim Wald nicht die Häuser. Das Notebook prüft die Länge je Klasse.
- **Prompts:** Wald mit „natural forest“, unregelmäßigen, überlappenden Kronen, Unterholz, Moos und
  Laub, ohne „bright daylight“. Feld ohne Mohn.
- **Test:** Notebook mit SDXL-Attrappe komplett, Protokolle enthalten Nahtlos-Klassen, zentrierte
  Klassen und Negativbegriffe je Klasse. Der Mischschutz vergleicht sie mit. Mit echten Bildern
  noch nicht geprüft.
- **Falls der Wald weiter eckig bleibt:** Das Eckige kommt vom Tileset-LoRA. Nächster Hebel wäre
  eine geringere LoRA-Stärke nur für Wald. Dafür müsste das LoRA ungefused bleiben und je Klasse
  gewichtet werden (`set_adapters`).

---

## 09.11.2026 – Vorbereitung des vollen Laufs

- Der Nutzer ist mit den Ergebnissen des Probelaufs von 15:31 zufrieden (CFG 6,5, LoRA 0,8,
  30 Schritte, 1024 px, alle Klassen nahtlos, Haus zentriert, Prompts und Negativbegriffe wie oben).
  Ziel: ein komplettes Trainingsset für die Modelle der Live-Generierung in DorfGen.
- **Menge:** 1000 Rohbilder pro Klasse (Entscheidung des Nutzers). Nach 15–30 % Ausschuss bleiben
  etwa 700–850, genug für 600 Training + 200 Validierung wie im Forschungsdesign. Gemessenes
  Tempo: etwa 7,5 s pro Bild, also rund 8,5 Stunden. Rohdaten etwa 7,8 GB auf F:.
- **Seed-Bereiche:** Wiese 1000–1999, Wald 3000–3999, Feld 5000–5999, Haus 7000–7999. Die Probeläufe
  (mit 220 pro Klasse gerechnet) lagen bei anderen Seeds, ihre Bilder kommen im vollen Lauf also
  nicht wieder.
- Ein weiterer versehentlicher voller Lauf (14:53–15:12, 150 Wiesenbilder, Prompts von vor dem
  Nahtlos-Modus) lag schon in `F:\ML\train_data_gen\dataset_raw`. Er ist nach
  `_archiv\20261109_145344_voller_lauf_alte_prompts_ohne_nahtlos\` verschoben, sonst hätte der
  Mischschutz den neuen Lauf blockiert.
- Geprüft: Der PC geht im Netzbetrieb nie in den Ruhezustand, auf F: sind 1,3 TB frei.

### `full_run.py`: voller Lauf als pausierbares Skript

- **Anlass:** 8,5 Stunden am Stück im Notebook sind unpraktisch. Der Nutzer will pausieren und
  später weitermachen können.
- **Einstellungen aus dem Notebook:** Das Skript führt die Parameterzelle von `workflow.ipynb` aus und
  nimmt genau die Werte, die im Probelauf getestet wurden. So gibt es keine zweite Stelle, an der
  Prompts oder Werte gepflegt werden müssen. Seed-Bereiche wie im Notebook.
- **Fortsetzen pro Bild** statt pro Klasse: Jedes vorhandene Bild (auch in `_rejected/`) wird
  übersprungen. Gespeichert wird erst als `.png.part` und dann umbenannt, ein Abbruch hinterlässt
  also nie ein halbes PNG.
- **Pausieren** über eine Datei `PAUSE` im Datenordner (Modell bleibt geladen), **Beenden** mit
  Strg+C. Jeder Start schreibt ein eigenes Protokoll mit Status (läuft, pausiert, abgebrochen,
  fertig) und je Klasse: schon da, neu erzeugt, Sekunden.
- **Schutz:** derselbe Mischschutz wie im Notebook, zusätzlich mit Bildern pro Klasse und
  Start-Seed (eine andere Menge würde die Seed-Bereiche verschieben). Vor dem Laden prüft das
  Skript, ob genug Grafikspeicher frei ist. Sonst kommt der Hinweis, den Notebook-Kernel zu beenden.
- `generate_tiles.py`: neue Funktion `generate_image` für ein Bild (Notebook, Skript und
  `full_run.py` erzeugen jedes Bild damit gleich). Der Zufallsgenerator läuft auf dem Gerät der
  Pipeline, im echten Lauf wie bisher auf CUDA.
- **Tests** (ohne GPU, weil das Notebook sie belegte): Trockenlauf mit den echten Einstellungen
  (4 × 1000 Bilder, etwa 8:20 h). Mit SDXL-Attrappe geprüft: Abbruch beim 8. Bild (keine
  `.part`-Reste), Fortsetzen erzeugt genau die 13 fehlenden Bilder, dritter Start erzeugt nichts,
  geändertes CFG wird abgewiesen, die Pause-Datei hält den Lauf an, `--only` behält die Seeds. Mit
  der Mini-SDXL-Pipeline auf der CPU lief der echte diffusers-Weg für Wiese und Haus durch.
- **Erster echter Start blieb nach „Lade Pipeline …“ hängen.** Der Notebook-Kernel hielt seine
  Pipeline noch im Grafikspeicher (15,9 von 16 GB). Die Speicherprüfung hätte das abfangen sollen,
  aber `torch.cuda.mem_get_info` meldet unter Windows (WDDM-Treibermodell) pro Prozess fast alles als
  frei: 14,3 GB laut torch, 90 MB laut `nvidia-smi`. Die Prüfung nutzt jetzt `nvidia-smi` und bricht
  mit dem Hinweis ab, den Notebook-Kernel zu beenden. Geprüft bei belegter GPU.

---

## 10.11.2026 – Ausschneiden statt Stauchen, einheitliche Prompts

### Stand des vollen Laufs

- `full_run.py` lief am 09.11. ab 15:58 und am 10.11. von 11:01 bis 14:09, beide Male per Strg+C
  beendet. Im Rohordner lagen 2071 Bilder mit den **alten** Prompts: Wiese 1000, Wald 1000,
  Feld 71, Haus 0. Danach hat der Nutzer im Notebook neue Probeläufe gemacht (14:34 und 14:50).
- Mit den neuen Prompts hätte der Mischschutz jeden weiteren Lauf in `dataset_raw/` blockiert. Auf
  Wunsch des Nutzers ist der ganze Ordner samt Protokollen nach
  `_archiv\20261109_155834_voller_lauf_alte_prompts_vor_stilanker\` verschoben (3,9 GB, nichts
  gelöscht). Der Trockenlauf von `full_run.py` plant danach wieder alle 4 × 1000 Bilder.

### Neue Parameterzelle (vom Nutzer)

- **Stil-Anker und Licht für alle:** `build_prompt(ground, accent)` setzt jeden Prompt gleich
  zusammen: Trigger-Wort, „top-down rpg terrain, seamless“, Boden/Textur, ein bis zwei Objekte,
  `LIGHTING` („soft natural daylight, even lighting“) und `STYLE_ANCHOR` („flat color shading, hard
  pixel edges, limited color palette, crisp pixel art“). Anlass: Vorher war mal ein einzelnes
  Hauptmotiv beschrieben (wirkte wie ein gerendertes Icon), mal nur eine Fläche, und das Licht
  wechselte von Prompt zu Prompt.
- **„flat colors“ raus aus dem Negativprompt**, weil Pixel-Art von flächigen Farben lebt. Dafür
  „soft gradient, airbrushed“.
- **Haus:** Jeder Prompt endet auf „a single isolated house, no other buildings“, der
  Negativprompt schließt zusätzlich Dorf, mehrere Häuser und Wege aus. Vorher kamen trotz „a single“
  ganze Dorf-Szenen.
- Die Favoriten aus dem Probelauf vom 10.11. sind in der Zelle markiert (Wiese 3, Wald 1, Feld 1,
  Haus 2). Beim Einfügen in PyCharm waren diese Kommentare unter die jeweils nächste Zeile gerutscht.
  Die Zelle steht jetzt wieder so im Notebook, wie der Nutzer sie geschickt hat.
- **Token-Prüfung** mit dem echten SDXL-Tokenizer: alle Prompts 46 bis 70 Tokens. Der
  Haus-Negativprompt hatte 82, damit fielen genau die neuen Begriffe „path, street, road“ weg.
  Gekürzt um die Doppelungen „property border“ (steckt in „border“) und „several buildings“
  (steckt in „multiple houses“), jetzt 76 Tokens.
- `generate_tiles.py` hat jetzt dieselben Prompts, Negativprompts, `STYLE_ANCHOR`, `LIGHTING` und
  `build_prompt` als Standardwerte.

### `crop_cells.py`: Zellen ausschneiden (vom Nutzer, angepasst)

- **Warum:** Das SomeTile-LoRA ist auf Tileset-Blätter und Top-down-Karten trainiert. Ein 1024er
  Bild ist ein Kartenausschnitt aus vielen quadratischen Zellen. Das ganze Bild auf 64 px zu
  stauchen, quetscht diese Rasterstruktur ins Sprite. Ausschneiden nimmt dagegen einzelne Zellen:
  Raster und Rand fallen weg, ein Sprite-Pixel fasst bei 512 px nur 8×8 statt 16×16 Pixel des
  Rohbilds zusammen, und ein Rohbild liefert bis zu vier Sprites.
- **Einstellungen:** 512 px, bei Wiese, Wald und Feld die vier Quadranten. Beim Haus ein Ausschnitt,
  von 9 Positionen die mit den meisten Kanten.
- **Methodik:** Ausschnitte eines Rohbilds sind stark korreliert und gehören beim Aufteilen in
  Training und Validierung in denselben Split. Das Quellbild steht im Dateinamen
  (`wiese_01000_c2.png`) und in `dataset_cropped/crop_sources.json`.
- **Angepasst:**
  - Standardordner auf F: über `paths.DATA_DIR`. Mit den relativen Pfaden aus der Vorlage wären die
    Ausschnitte im Projektordner auf C: gelandet.
  - Vor dem Schneiden einer Klasse werden ihre alten Ausschnitte gelöscht. Sonst blieben nach
    weniger Ausschnitten je Rohbild alte `_c2`/`_c3` liegen.
  - Kuratierte Ausschnitte in `_rejected/` werden nicht neu geschrieben.
  - `--only` überschreibt `crop_sources.json` nicht mehr ganz, die anderen Klassen bleiben erhalten.
  - Neue Funktion `crop_boxes` für die Vorschau mit gelben Rahmen.

### `measure_pixel_grid.py`: Pixelraster messen (vom Nutzer, korrigiert)

- **Idee:** In der Autokorrelation des Kantenprofils die Größe eines „Fake-Pixels“ finden und daraus
  die Ausschnittgröße ableiten, bei der ein Sprite-Pixel genau einen Fake-Pixel trifft.
- **Fehler gefunden:** Der erste Lauf meldete bei allen Klassen 2 px und hätte 128 px als
  Ausschnittgröße empfohlen. Benachbarte Spalten ähneln sich in jedem Bild. Die Kurve fällt deshalb
  ohne Raster einfach ab, und der größte Wert im Suchbereich liegt immer an dessen Anfang (2 px).
- **Korrektur:** Es zählen nur echte Gipfel der Kurve, mindestens 0,1 über dem Mittel ihrer
  Nachbarn. Neue Spalte „Treffer“ (Bilder mit Raster). Unter 50 % Treffern kennzeichnet das Skript
  seine Empfehlung als nicht belastbar.
- **Ergebnis:** Raster in 14 von 90 Rohbildern (Wiese 1, Wald 6, Feld 7 von je 30) und in 1 von 12
  Bildern des Probelaufs von 14:50, Blockgrößen 2 bis 8 px. Die SDXL-Bilder haben also kein
  durchgehendes Pixelraster, die Ausschnittgröße folgt dem Inhalt (512 px).

### Notebook und Skripte

- **Parameter:** neuer Block „Ausschneiden“ mit `CROP_CELLS`, `CROP_SIZE`, `CROPS_PER_CLASS`,
  `SUBJECT_CLASSES` und `PIXEL_GRID_SAMPLE`.
- **Abschnitt 3** ist jetzt dreigeteilt: 3a misst das Pixelraster, 3b schneidet aus (mit
  Vorschau: Rohbild mit gelben Rahmen und die Ausschnitte), 3c rechnet in Waben um. 3c löscht vorher
  Sprites, zu denen es kein Eingangsbild mehr gibt, damit Waben aus ganzen Rohbildern und aus
  Ausschnitten nicht gemischt im Datensatz landen.
- **Probelauf (2a)** schneidet mit `CROP_CELLS` ebenfalls aus und zeigt je Rohbild die Ausschnitte
  und ihre fertigen Waben. `params.json` hält die Einstellungen fürs Ausschneiden fest.
- **Kuratieren:** Rejects treffen die Ausschnitte statt der Rohbilder. Ein Rohbild hat noch andere,
  gute Ausschnitte. `curate_tiles.py apply` verschiebt dafür jetzt nach Dateinamen statt nach
  Position. Mit Position hätte es in `dataset_raw` falsche Rohbilder verschoben.
- **Übersicht:** neue Spalte „Ausschnitte“. Die Klassen im LoRA-Export wurden bisher aus dem
  Dateinamen bis zum letzten `_` gelesen, bei `wiese_01000_c2.png` wäre das `wiese_01000` gewesen.
- README: Ablauf um „Zellen ausschneiden“ ergänzt. Die veraltete Angabe „220 Bilder je Klasse“
  korrigiert, das Skript erzeugt seit dem 09.11. 1000.

### Haus-Ausschnitt passend zur Wabe

Im Probelauf von 15:48 waren Wiese, Wald und Feld gut, aber beim Haus schnitt der 512er Ausschnitt
jedes Mal wichtige Teile ab: Das große Holzhaus (haus_07000) war breiter als die Wabe, im Dorfbild
(haus_07001) lag der Ausschnitt mit den meisten Kanten zwischen zwei Häusern, und beim dritten
schnitt die Wabe das Dach seitlich ab. Wunsch: Ausschnitt eventuell größer machen.

Neu in `crop_cells.py` (`subject_box`):

1. **Gebäude finden:** Auf 256 px verkleinern, alles was nicht nach Gras aussieht ist Kandidat.
   Gemessen an den Probebildern: Strohdächer haben einen Farbton von 25 bis 45°, Gras im aktuellen
   Stil 75 bis 100°, olivgrünes Gras älterer Läufe ca. 65°. Eine feste Grenze bei 47° hat
   Strohdächer als Gras gezählt (dann gewann ein Schild in der Ecke). Die Grenze liegt jetzt 20°
   unter dem vorherrschenden Farbton des Bilds, zwischen 40 und 65°.
2. **Schmales entfernen:** Öffnen mit 13 px (ca. 50 px im Rohbild) entfernt Wege, Zäune, Blumen.
   Mit 9 px hingen Wege oft noch am Haus und machten den Ausschnitt eine Stufe größer. Weil das
   Öffnen Dachspitzen und Schornsteine abrundet, wird das Rechteck danach im ungeöffneten Bild in
   der Nähe der Fläche nachgeschärft.
3. **Größe passend zur Wabe:** Der Ausschnitt wächst ab 512 px in 128er-Stufen bis 1024 px, bis
   das Rechteck mit 5 % Rand ganz in die Wabe passt, nicht nur ins Quadrat. Die Wabe schneidet oben
   und unten die Ecken ab, ein breites Haus braucht deshalb deutlich mehr als seine eigene Breite.
4. **Mehrere Häuser:** Es gewinnt das, das seinen Ausschnitt am meisten füllt. Zuerst gewann das
   größte, im Dorfbild lag das aber mit seinem Weg am Bildrand, und der Ausschnitt wurde das ganze
   Bild.
5. **Kein Gebäude gefunden:** wie früher die Position mit den meisten Kanten.

Ergebnis an allen 25 Haus-Bildern der Probeläufe (ca. 0,06 s je Bild): Die 9 Bilder vom
10.11.2026 bekommen 512 bis 896 px, das Haus steht jedes Mal ganz in der Wabe. Die alten Bilder
mit Hof und Mauer bekommen meist 1024 px, weil die Mauer mitzählt. Vergleichsbild im Scratchpad
(`haus_alt_gegen_neu.png`).

**Methodik:** Beim Haus fasst ein Sprite-Pixel jetzt 8×8 bis 16×16 Pixel des Rohbilds zusammen, je
nach Gebäudegröße. Der Maßstab schwankt also innerhalb der Klasse, die anderen Klassen bleiben bei
8×8.

Notebook: Die Kontrollbilder (2a, 3b) zeigen zusätzlich zum gelben Rahmen die Wabe in Türkis.
`params.json` hält die Einstellungen der Suche fest. Die Einrichtung lädt `crop_cells.py` neu,
Änderungen wirken ohne Kernel-Neustart.

---

## 11.11.2026 – Voller Lauf fertig, Haus-Ausschnitt über den Rand

### Bestandsaufnahme nach dem vollen Lauf

Am Morgen war der Rechner neu gestartet. Die Bestandsaufnahme:

- **Vollständig:** `dataset_raw` enthält 4 × 1000 Rohbilder (Wiese 1,6 GB, Wald 2,0 GB, Feld
  2,0 GB, Haus 1,8 GB). Jeder Seed ist da, kein PNG ist beschädigt, alle sind 1024 × 1024, keines
  ist schwarz oder fast einfarbig, keine `.part`-Reste. Der Trockenlauf meldet „Nichts zu tun“.
- **Ablauf laut Protokollen:**
  - 10.11. 15:52: erster Start, nach 6 Wiesen beendet (Protokoll noch ohne Status).
  - 10.11. 18:08 bis 11.11. 01:03 (Commit `1377be9`): Wiese 994, Wald 1000, Feld 173. Mit
    Strg+C oder einem gleichwertigen Signal beendet, Status „abgebrochen“. Im Ereignisprotokoll
    steht dazu nichts, also kein Absturz, kein Ruhezustand und kein Neustart.
  - 11.11. 02:11 bis 06:03: Feld 827, Haus 1000, Status „fertig“.
  - Alle Protokolle haben dieselben Einstellungen, der Mischschutz hat beide Fortsetzungen
    durchgelassen.
- **Tempo:** Im ersten Abschnitt 11,1 bis 12,1 s pro Bild, ab 02:11 nur 7,0 bis 7,5 s.
  Vermutlich lief am Abend noch etwas anderes auf der Grafikkarte.
- **Neustart:** Windows Update installierte ab 10.11. 23:27 das Sicherheitsupdate KB5132061 und
  startete am 11.11. um 07:13 und 07:15 neu (`MoUsoCoreWorker`, „Service Pack (geplant)“). Das
  war eine gute Stunde nach dem Ende des Laufs. Für künftige Nachtläufe Windows Update aussetzen.
- **Stichprobe (je 20 Bilder):** Wiese und Feld gleichmäßig. Feld zeigt Getreide, Kohl und
  grüne Reihen. Der Wald streut am stärksten, einige Bilder zeigen Mauern oder Ruinen, Kandidaten
  fürs Kuratieren. Haus meist ein einzelnes Haus im Gras, einige Dorfszenen.

### Haus-Ausschnitt bricht über den Rand um

Mit dem Stand vom 10.11. hätten 161 der 1000 Häuser das ganze Bild bekommen (Sprite: kleines Haus,
viel Gras). Eine Durchsicht zeigte: Meist lag das Haus am Bildrand oder war über den Rand geteilt,
oben hinaus und unten wieder herein. `center_on_subject` sucht die Mitte der 10 % auffälligsten
Pixel, und viele weiße Blumen verteilen diese über das ganze Bild. 138 der 161 lagen nur wegen des
Bildrands so hoch. Die Haus-Bilder sind nahtlos: Der Sprung über den Rand ist im Median so groß
wie zwischen zwei Nachbarpixeln (Verhältnis 1,08, ohne Nahtlos-Modus 1,7 bis 9,5).

Neu in `crop_cells.py`:

- `seamless_classes`/`wraps` lesen aus `generation_params_*.json` bzw. `params.json`, ob eine
  Klasse nahtlos erzeugt wurde. Nur dann wird umgebrochen, ohne Protokoll bleibt alles wie bisher.
- `subject_box(..., wrap=True)`: Öffnen und Flächensuche über den Rand hinweg. Jedes Gebäude wird
  vor dem Messen in die Mitte gerollt, der Ausschnitt muss nicht mehr im Bild bleiben.
- `crop_image` schneidet aus und bricht dabei um. Links und oben der Box liegen immer im Bild,
  rechts und unten dürfen hinausragen.

Ergebnis an den 1000 Häusern (ca. 27 s):

| Größe | bisher | mit Umbrechen |
|---|---|---|
| 512 px | 275 | 292 |
| 640 px | 357 | 391 |
| 768 px | 164 | 203 |
| 896 px | 43 | 74 |
| 1024 px (ganzes Bild) | 161 | 40 |

273 Ausschnitte brechen um. 727 Häuser bleiben gleich, 129 werden kleiner, 11 größer. Die 11
größeren sind Bilder mit mehreren Häusern: Ein Haus, das am Rand bisher halb fehlte, zählt jetzt
ganz und füllt seinen Ausschnitt besser. Im Sprite steht weiterhin ein ganzes Haus. Bei den
bisherigen Ganzbild-Fällen steht das Haus jetzt groß und vollständig im Sprite, in einem Fall
(haus_07021) hatte die alte Wabe sogar die Dachspitze abgeschnitten.

Notebook: Die Vorschau in 2a und 3b nutzt dieselben Boxen. `show_crop_boxes` zeichnet Rahmen und
Wabe auch auf der gegenüberliegenden Seite, wenn sie umbrechen.

---

## 27.11.2026 – `full_run.py`: nur x Bilder einer Klasse

- **Anlass:** Der Wald muss mit neuen Prompts neu erzeugt werden (Durchsicht in SpriteGenLM am
  12.11.: Birkenstämme von der Seite, Ruinen, Mauern, reiner Laubboden statt Wald von oben). Der
  Nutzer will dafür nur eine bestimmte Zahl Bilder einer Klasse erzeugen, nicht gleich 1000.
- **`--count N`:** nur die ersten N Seeds je Klasse (Wald: 3000 bis 3000+N−1), vorhandene zählen
  mit. Die Seed-Bereiche bleiben die des vollen Laufs, ein späteres größeres `--count` oder ein Lauf
  ohne macht nahtlos weiter, und der Datensatz ist am Ende derselbe. `--count` muss zwischen 1 und
  `NUM_IMAGES_PER_CLASS` liegen. Das Protokoll hält `only` und `count` fest, `schon_da` und die
  Fortschrittsanzeige beziehen sich auf N.
- **Mischschutz je Klasse für die Prompts:** Bisher verglich der Schutz die Prompts aller Klassen mit
  allen alten Protokollen, sobald irgendein Bild im Rohordner lag. Neue Wald-Prompts wären damit
  nur gegangen, wenn der ganze Rohordner samt Protokollen ins Archiv wandert, also auch die guten
  Bilder von Wiese, Feld und Haus. Jetzt gilt: Modell, Auflösung, Schritte, CFG, Negativprompt,
  Bilder pro Klasse und Start-Seed weiter für den ganzen Ordner. Prompts und Negativbegriffe einer
  Klasse nur, solange von ihr noch Bilder liegen, verglichen mit dem jüngsten Lauf, der Bilder dieser
  Klasse erzeugt hat (Protokolle aus dem Notebook ohne Zählung zählen nur, wenn es keinen solchen
  Lauf gibt).
- **Tests** mit SDXL-Attrappe in einem eigenen Datenordner: `--only wald --count 3` erzeugt Seeds
  3000 bis 3002, `--count 5` ergänzt 3003 und 3004, ein dritter Aufruf nichts. 0 und 1001 werden
  abgewiesen. Neue Wald-Prompts werden abgewiesen, solange alte Wald-Bilder liegen, gehen nach dem
  Wegräumen, lassen sich fortsetzen und die Wiese läuft daneben weiter. Zurück zu den alten
  Wald-Prompts wird dann abgewiesen, ein anderes CFG auch für eine neue Klasse. Trockenlauf auf dem
  echten Rohordner: unverändert 4 × 1000 fertig.

---

## 07.12.2026 – Eine Welt statt Flickenteppich: Farben, Maßstab, Wald und Feld neu

### Anlass

Spieltest in DorfGen mit `gan-sdxl-001` und LoRA: Die Karten sehen nicht stilkonsistent aus und
ergeben keine zusammenhängende Welt. Wunsch: bessere Stilkonsistenz und Übergänge, die auf die
Nachbarn eingehen. Längere Erzeugung ist in Ordnung.

### Diagnose: schon die Daten sind ein Flickenteppich

Testkarte (9 × 7 Waben, Wiese mit Wald-, Feld- und Hausflächen) nur aus echten Trainingssprites
von SpriteGenLM (`data/sdxl_hex/train`). Gemessen: mittlerer CIELAB-Abstand an den Kanten
(Naht-ΔE), gleiche / verschiedene Klasse:

| Variante | Naht-ΔE |
|---|---|
| A: jede Karte zufällig (wie heute im Spiel) | 36 / 57 |
| B: jede Karte die beste von 32 nach Naht-ΔE | 22 / 38 |
| C: jede Klassenfläche aus einem Rohbild | 14 / 56 |

Der Nutzer fand B am besten. Ursachen in den Daten:

- **Wald ist kein Wald:** Steinplatten, Ruinen, Birkenstämme, brauner Laubboden. Alle vier
  Wald-Prompts beschrieben den Waldboden („forest floor …“).
- **Farben passen nicht zusammen:** Wiese Chroma 72 (knallgrün), Wald 16, Feld 41. Die
  48-Farben-Paletten der Klassen in SpriteGenLM teilten nur 4 bis 19 % ihrer Farben.
- **Maßstab passt nicht:** Feld-Variante „cabbages“ macht Kohlköpfe so groß wie ein Haus,
  „stubble rows … hay bales“ ein Stoppelfeld mit Mauern und Rohren, „young green crop plants“
  knallgrüne Reihen, die wie Wiese aussehen. Weizen war gut.
- **Gras ums Haus** heller und gelber als die Wiese, im Spiel ein helles Quadrat um jedes Haus.

### Änderungen

- **Farbregel in jedem Prompt:** `COLOR_ANCHOR = "consistent muted natural colors, sage greens,
  earthy browns"`, von `build_prompt` zwischen `LIGHTING` und `STYLE_ANCHOR` eingefügt (Notebook
  und `generate_tiles.py`). Dazu im Notebook die Faustregeln „Farben immer konsistent“ und
  „Maßstab für alle Klassen gleich“.
- **Wald neu:** vier Draufsichten aufs Kronendach („dense forest canopy seen from directly
  above“, gemischt mit Tannen, Kronen mit Grasflecken, Kiefernwald). Negativ zusätzlich „tree
  trunks, side view, ruins, stone wall, paving stones, bare soil“.
- **Feld neu:** Felder von oben, Pflanzen nur als Reihen (junge Saat mit braunen Streifen, frisch
  gepflügt, Stoppeln). Weizen unverändert. Negativ zusätzlich „cabbages, large plants, stone tiles,
  walls, pipes, water“.
- **77-Token-Grenze:** Mit dem Farbanker lagen drei Haus-Prompts über 77 CLIP-Tokens (SDXL schneidet
  ab, zuerst „crisp pixel art“). Farbanker gekürzt, beim Haus-Favoriten die Blumen gestrichen,
  Wald- und Feld-Negativ gekürzt. Jetzt höchstens 77 (Prompts) bzw. 76 (Negativ).
- **`prompt_preview.py`:** Probelauf je Prompt-Variante mit festen Seeds ab 90000 nach
  `preview/`, Bogen mit 64-px-Waben, zählt Tokens. Nicht gelaufen: Die GPU war mit dem
  Kartenserver und Unity belegt.
- **`grade_colors.py` (Notebook 2c):** Farbangleichung `dataset_raw` -> `dataset_graded`.
  Sättigung × 0,8, Helligkeit zu 80 % und Farbton zu 50 % zum Median der Klasse, Kontrast zur
  Hälfte. Haus: nur das Gras, auf das Wiesengras, Dach und Wände bleiben. Abschnitt 3b schneidet
  jetzt aus `dataset_graded` (`CROP_INPUT`), die Übersicht zählt die angeglichenen Bilder mit.
  Notebook-Zellen an einer Kopie mit 10 Bildern je Klasse getestet.
- **SpriteGenLM:** `import-images` kann eine gemeinsame Palette für alle Klassen (`palette: shared`,
  jede Klasse gleich gewichtet), `configs/import.yaml` jetzt mit `shared`, 64 Farben und
  `source: …/dataset_graded`. Tests dafür ergänzt.

### Wirkung (Testkarte aus den bisherigen Rohbildern, 150 je Klasse)

| | Streuung je Klasse (ΔE) Wiese / Wald / Feld / Haus | Naht-ΔE A | Naht-ΔE B |
|---|---|---|---|
| vorher (Palette je Klasse) | 8,1 / 10,1 / 21,9 / 7,8 | 34,4 / 57,7 | 22,4 / 39,7 |
| Farbangleichung | 3,6 / 5,5 / 9,2 / 5,1 | 26,7 / 45,9 | 18,2 / 34,7 |
| Farbangleichung + gemeinsame Palette (64) | 3,6 / 5,6 / 9,3 / 5,0 | 26,6 / 45,9 | 18,4 / 34,7 |

Die Angleichung trägt die Verbesserung, die gemeinsame Palette ändert messbar nichts (schadet aber
auch nicht). Das helle Quadrat ums Haus ist weg. Wald und Feld waren dabei noch die alten Bilder.

### Nachbarn beim Erzeugen

Der zweite Teil des Wunsches (der Server bekommt die umliegenden Waben und wählt bzw. erzeugt
passend, wie Variante B) betrifft SpriteGenLM und DorfGen und lief in einer eigenen Sitzung. Sie
wurde vor dem Ende gestoppt, ihre Änderungen in SpriteGenLM (`server.py`, `sd.py`, `neighbors.py`,
Tests, README) liegen unfertig und nicht committet dort.

### Vorschau der neuen Prompts (08.12.2026, 01:14)

`prompt_preview.py --seeds 3 --name farben_draufsicht`, 48 Bilder in 769 s, Bögen unter
`F:\ML\train_data_gen\preview\20261208_011426_farben_draufsicht\`. Kein Prompt über 77 Tokens.

- **Farben:** Der Farb-Anker wirkt. Wiese und das Gras ums Haus sind gedämpftes Salbeigrün statt
  Neongrün, Wiese und Haus passen jetzt zusammen. Ausreißer sind Feld 0 und die grünen Linien in
  Feld 2 und 3 (knalliges Lindgrün), dazu Wald 0 etwas zu hell.
- **Wald:** Endlich Wald statt Steinplatten. Variante 3 (Nadelwald) ist am stimmigsten. Variante 0
  wird zur Blattstruktur (Kronen zu klein), Variante 1 springt im Maßstab (riesige Kronen,
  Rosettenpflanzen), Variante 2 zeigt viel braunen Boden.
- **Feld:** Keine Kohlköpfe, Mauern oder Rohre mehr, alle Bilder lesen sich als Feld. Der alte
  Weizen-Prompt (Variante 1) liefert bei einem von drei Seeds ein Schachbrett, Variante 2 ein Gitter
  aus grünen Linien.
- **Wiese:** Waagrechte Streifen (Terrassen) in etwa der Hälfte der Bilder, dazu Hecken und Wege.
  Das gab es schon in den alten Rohbildern, ist also keine Folge des Farb-Ankers. Mohn wird in der
  Seitenansicht gezeichnet.
- **Haus:** Farblich gut, aber weiter voll mit Hecken, Wegen, Kleinkram und teils zwei bis drei
  Häusern, wie vorher.

Für eine zweite Runde lagen nachgeschärfte Kandidaten bereit
(`preview/runde2_kandidaten.json`). Sie liefen nicht, weil der Nutzer stattdessen Favoriten
nannte (nächster Abschnitt).

### Prompts nach den Favoriten des Nutzers (08.12.2026)

Favoriten aus der Vorschau: Wiese 3a (Mohn), Wald 4a und 4c (Nadelwald), Feld 2c (Weizen) und 4c
(Stoppelfeld), Haus 1b (Reetdach-Kate) und 2b (Steinhaus). Dazu die Wünsche: bei der Wiese andere
Blumenfarben oder auch gar keine Blumen, kein Weg ums Haus, und die Wiese hat über alle vier Klassen
hinweg immer dieselbe Farbe.

- **Gras einheitlich:** `COLOR_ANCHOR` heißt jetzt "consistent muted natural colors, soft sage green
  grass, earthy browns". Er steht in jedem Prompt, also sieht SDXL in allen Klassen dieselbe
  Grasfarbe. In den Varianten steht nur "grass" ohne eigene Farbe.
- **Wiese:** sechs Varianten mit demselben Boden wie der Favorit ("meadow with tall grass patches"):
  roter Mohn, blaue Kornblumen, gelber Hahnenfuß, weiße Gänseblümchen, lila Wildblumen, ohne
  Blumen. Negativ zusätzlich "stripes, rows, hedges, maze, fence, path".
- **Wald:** der Nadelwald-Prompt unverändert, dazu drei Abwandlungen (Tannenwald, Tannen mit
  einzelnen runden Bäumen, lichter Nadelwald mit Gras). Die Laubkronen-Varianten sind raus.
  Negativ "fallen logs" statt "ruins", "hedges" statt "square hedges".
- **Feld:** Weizen und Stoppelfeld unverändert, dazu goldener Weizen und Gerste in geraden Reihen mit
  schmalen Grasstreifen. Grüne Saat und Pflugfeld sind raus. Negativ "neon green, lime green" statt
  "poppies, cabbages".
- **Haus:** Kate und Steinhaus unverändert, dazu ein Haus in einer Wiese mit weißen Blumen und ein
  Holzhaus zwischen Büschen und Steinen. Fachwerk und Holzstapel sind raus. Negativ beginnt mit
  "path, dirt path, footpath, walkway, road", dafür fielen "square plot", "settlement" und "street".
- Alle Prompts 59 bis 75 Tokens, Negativprompts 74 bis 76. Notebook und `generate_tiles.py` geprüft
  gleich.

Vorschau `preview/20261208_015008_favoriten/` (54 Bilder, 493 s). Grasfarbe gemessen als Median der
grünen Pixel (Farbton 65–170°, Sättigung ≥ 0,18; im Wald nur die hellere Hälfte, sonst zählen die
Bäume mit), Abstand zum Gras der Wiese desselben Laufs:

| ΔE zum Wiesengras | Wald | Feld | Haus |
|---|---|---|---|
| Vorschau 01:14 (alter Anker) | 8,3 | 24,0 | 12,7 |
| Vorschau 01:50 (Gras im Anker) | 15,3 | 15,5 (kaum Gras) | 4,3 |

- **Besser:** Gras ums Haus und Wiese passen jetzt zusammen (4,3 statt 12,7). Blumenfarben wechseln
  wie gewünscht (Mohn, Kornblumen, Gänseblümchen, lila). Der Wald ist in sich sehr einheitlich
  (Streuung 3,9). Weniger Wege ums Haus.
- **Schlechter:** Das Gras ist stumpfer als im Favoriten (a* −17 statt −33). Der Waldboden ist
  blasser als die Wiese. Das Feld hat seine Grasstreifen fast ganz verloren und zeigt Kachel-,
  Ziegel- und Brotlaib-Muster. Wahrscheinliche Ursache ist "neon green, lime green" im Negativprompt,
  denn der Weizen-Prompt selbst war unverändert.
- **Varianten, die nicht tragen:** Wiese Hahnenfuß (Rohre, Steinplatten), Wiese ohne Blumen
  (Streifen, braune Flecken), Wald 1 und 2 (Stämme, große Laubbäume), Haus 2 (viele kleine Häuser).
  Waagrechte Streifen bleiben bei einzelnen Seeds trotz "stripes, rows" im Negativprompt.

### Ein Pixel-Stil für alle Klassen (08.12.2026)

Beim Durchsehen der Einzelbilder fiel dem Nutzer auf: Die Klassen kommen in verschiedenen
Zeichenstilen. Haus und Wald sind Pixel-Art wie Kacheln eines Rollenspiels, Wiese und Feld eher
gemalte Texturen (Tapete, Stoff, Ziegel, Brotlaibe). Gewünscht ist ein bestimmter Pixel-Stil, und der
gehört in die Prompts.

Ursache: `STYLE_ANCHOR` stand am Ende jedes Prompts. SDXL gewichtet frühe Wörter stärker. Bei Haus
und Wald zieht das Motiv das Tileset-LoRA in seinen Stil, bei reinen Flächen fehlt dieser Zug.

- `build_prompt` setzt den Stil jetzt direkt hinter das Trigger-Wort: "sometile, 16-bit pixel art,
  flat color shading, hard pixel edges, limited color palette, top-down rpg terrain, seamless,
  Boden, Akzent, Licht, Farben". "crisp pixel art" ging in "16-bit pixel art" auf.
- Grundnegativ: "painting, illustration" dazu, "light rays" raus.
- Mit dabei die Korrekturen aus der zweiten Vorschau: "soft" aus dem Farbanker (Gras zu blass),
  "neon green, lime green" aus dem Feld-Negativ (nahm die Grasstreifen weg), dafür "bricks, fabric".
  Ersetzt: Wiese Hahnenfuß → "a few small yellow wildflowers", Wiese ohne Blumen → "grass blades
  in two shades of green", Wald 1 und 2 → zwei weitere Nadelwald-Varianten, Haus 2 → Steinkate mit
  rotem Dach.
- Klassen-Negative gekürzt, damit alles unter 77 Tokens bleibt (Prompts 61 bis 77, Negative 70
  bis 74). Notebook und `generate_tiles.py` geprüft gleich.
- `prompt_preview.py` schneidet für die Beschriftung jetzt Boden und Akzent heraus, egal wo
  `build_prompt` Stil, Licht und Farben einsetzt.

Vorschau `preview/20261208_021112_pixelstil/` (54 Bilder, 428 s):

- **Stil:** Alle vier Klassen sind jetzt Pixel-Art im selben Kachel-Stil. Am deutlichsten beim
  Feld: goldene Reihen mit Grasstreifen als Spielkacheln, nah an den Favoriten 2c und 4c. Die Wiese
  zeigt harte Pixel in Gras und Blüten, Haus 2 (Steinkate) liefert in zwei von drei Seeds genau ein
  Haus ohne Weg.
- **Wald schlechter:** Labyrinth- und Leiterbahnlinien, Stämme, Kachelgitter. Wahrscheinlich, weil
  "maze" und "side view" für die Kürzung aus dem Negativprompt fielen und der Stil vorn das LoRA
  stärker zum Kachelbogen zieht. Lichter Nadelwald (Variante 3) bleibt am besten.
- **Farben wieder auseinander:** Der Farbanker steht jetzt ganz hinten und wirkt schwächer. Gras
  kräftiger (Wiese a* −26, b* 46, nah am Favoriten 3a), aber das Feld wieder lindgrün.

| ΔE zum Wiesengras | Wald | Feld | Haus |
|---|---|---|---|
| Vorschau 01:50 (Gras im Anker, Stil hinten) | 15,3 | 15,5 | 4,3 |
| Vorschau 02:11 (Stil vorn) | 13,5 | 24,2 | 11,6 |

Folgerung: Stil und Farbe lassen sich über den Prompt nicht beide gleichzeitig festnageln. Den Stil
kann nur die Erzeugung liefern, Farben lassen sich nachträglich exakt angleichen. Deshalb Stil im
Prompt vorrangig, die einheitliche Grasfarbe über die Farbangleichung (Schritt 2c).

### Gras in allen Klassen gleich: Farbangleichung erweitert (08.12.2026)

`grade_colors.py` zieht jetzt nicht nur das Gras ums Haus, sondern auch das Gras im Wald und im Feld
auf das Wiesengras (`REFERENCE` bzw. `GRADE_REFERENCE` = Haus, Wald, Feld → Wiese). Was als Gras zählt,
ist je Klasse verschieden:

- **Haus** (`SUBJECT_CLASSES`): wie bisher nur das Gras, Dach und Wände bleiben.
- **Feld** (`GRASS_HUE_MIN` 65°): Die bewegliche Untergrenze aus `crop_cells.grass_mask` richtet sich
  nach dem vorherrschenden Farbton und sank beim goldenen Feld bis 40°, dann wäre Weizen als Gras
  verschoben worden. Feld bekommt erst den Klassenschritt (Helligkeit, Farbton, Kontrast), danach das
  Gras.
- **Wald** (`GROUND_CLASSES`): Die Kronen sind genauso grün wie der Boden. Gemessen wird deshalb nur
  die hellere Hälfte der Grünpixel, verschoben wird alles Grün um denselben Betrag. Die Bäume bleiben
  so viel dunkler als der Boden wie vorher.
- **Wiese**: wird über ihr Gras gemessen und zieht jetzt auch im Farbton mit 0,8 statt 0,5 auf ihr
  Ziel, damit die Wiese selbst immer dieselbe Farbe hat.

Probe an der Pixelstil-Vorschau (`preview/20261208_021112_pixelstil_angeglichen/`, Bögen
`..._vorher_nachher.png` und `..._testkarte.png`):

| | ΔE Gras zur Wiese: Wald / Feld / Haus | Streuung je Klasse (Sprites) | Naht A zufällig | Naht B bestes von 32 |
|---|---|---|---|---|
| roh | 13,5 / 24,2 / 11,6 | 13,2 / 5,9 / 7,7 / 6,8 | 33,1 / 36,0 | 15,4 / 20,5 |
| angeglichen | 2,9 / 4,8 / 2,7 | 4,3 / 3,8 / 4,1 / 3,7 | 22,8 / 24,2 | 11,6 / 13,2 |

(Naht: ΔE gleiche / verschiedene Klasse, Mittel über drei Karten mit gemeinsamer Palette, 64 Farben.)
Auf der Testkarte liest sich die angeglichene Fassung als eine Landschaft. Der Weizen bleibt golden,
die lindgrünen Streifen im Feld werden salbeigrün. Der Wald wird etwas dunkler und olivstichiger. Auf
der B-Karte (bestes von 32) verschwimmen die Klassen stellenweise: Die Auswahl nach Naht bevorzugt
Bilder, die wenig Kontrast zu den Nachbarn haben. Bei nur 12 bis 18 Bildern je Klasse ist das
überzeichnet, bleibt aber für die Klassenunterscheidung (cDCGAN, LoRA) im Blick zu behalten.

Notebook-Zellen 0, 2c und 3b laufen damit an einer Kopie von 40 Rohbildern durch
(`dataset_graded` spiegelt `dataset_raw`). "maze" ist zurück im Wald-Negativ (72 Tokens).

**Lieblingskarte des Nutzers:** B (bestes von 32) aus den angeglichenen Bildern. Einwand: Die Häuser
sehen alle gleich aus. Grund: Es war dreimal dasselbe Sprite (`haus_v2_90200`, Steinkate in ruhiger
Wiese). Die Auswahl nach Naht nimmt immer das Haus mit dem ruhigsten Rand, und von 12 Häusern gewinnt
fast immer dasselbe. Mit Vielfaltsregel (kein Sprite zweimal, zufällig unter den besten 4 von 32)
liegen drei verschiedene Häuser, die Naht steigt von 11,6 / 13,2 auf 14,8 / 16,0 ΔE (zufällig gelegt:
22,8 / 24,2). Bild: `preview/20261208_021112_pixelstil_testkarte_vielfalt.png`. Die Auswahl nach Naht
gehört ins Spiel bzw. den Kartenserver in SpriteGenLM, nicht in die Trainingsdaten.

### Ein Maßstab für alle Klassen (08.12.2026)

Der Nutzer: Die Größen passen nicht zueinander (Baum zu Haus zu Blume). Gemessen an der
Pixelstil-Vorschau, umgerechnet auf die 64-px-Wabe (Wiese, Wald, Feld: 512er Ausschnitt, also 8
Rohpixel je Sprite-Pixel; Haus: Ausschnitt 512 bis 640 px ums Gebäude):

| Motiv | roh (1024er Bild) | in der Wabe | Ziel |
|---|---|---|---|
| Haus (Gebäudebreite, Median) | 340 px | etwa 34 px | 26–30 px |
| Tanne | 30–45 px | 4–5 px | 10–12 px |
| Mohnblüte | 40–50 px | 5–6 px | 1–2 px |
| Weizenreihe | etwa 22 px | etwa 3 px | 3–4 px |

Eine Blume war also größer als ein Baum, ein Haus sieben bis acht Bäume breit. Die Zielgrößen folgen
dem Kartenstil von 16-Bit-Rollenspielen (Haus etwa zwei bis drei Baumkronen breit, Blumen nur
Farbtupfer) und sind etwas näher an der Wirklichkeit als dieser.

**Hebel Prompt, nicht Ausschnitt:** Ein Pixel-Art-Pixel ist in allen Klassen etwa 7 Rohpixel groß
und wird beim 512er Ausschnitt etwa ein Sprite-Pixel. Würde man den Wald stärker zoomen, damit die
Bäume größer werden, wären seine Pixel gröber als die der Wiese. Außerdem schneidet `import-images` in
SpriteGenLM selbst aus (ein Ausschnitt für alle Klassen, eigene Hausbox). Deshalb steht der Maßstab
im Prompt:

- Wald: "large ... fir crowns" statt "many small", Negativ "tiny trees".
- Wiese: Boden "short grass meadow seen from high above" statt "meadow with tall grass patches" (hohe
  Halme in Seitenansicht), Blumen "a few tiny ...", Negativ "tall grass, large flowers".
- Haus: Blumenwiese "tiny white flowers". Die Hausgröße (34 statt 26–30 px) bleibt vorerst, sie
  hängt am Ausschnitt ums Gebäude.
- Alle Prompts 64 bis 77 Tokens, Negative 73 bis 76.

Kurztest `preview/20261208_023702_massstab/` (1 Bild je Variante, 18 Bilder, 236 s), angeglichen und
als Testkarte `..._massstab_testkarte.png`. Größen nach Augenmaß im Rohbild, umgerechnet auf die Wabe:

- **Blumen:** Mohn und lila Blüten jetzt etwa 2 px, wie gewollt. Gänseblümchen noch etwa 4 px,
  Kornblumen gar nicht zu sehen, gelbe Blüten kaum. Das Gras von oben ist ruhiger, die Variante
  ohne Blumen zeigt aber wieder waagrechte Streifen.
- **Wald:** "large" wirkt nicht stufenlos. Varianten 0 und 2 bleiben bei 4 px kleinen Tannen,
  Variante 3 ("a few large") springt auf ein bis drei riesige Einzeltannen (etwa 19 px, mit Stamm und
  Schneelicht), Variante 1 zeigt senkrechte Stämme und Wände. Auf der Karte liegen deshalb kleine
  und riesige Bäume nebeneinander.
- **Haus:** unverändert, etwa 30 px. Neben der großen Einzeltanne wirkt das Verhältnis Haus zu Baum
  zum ersten Mal plausibel.

### Zweiter Kurztest Wald und Wiese, Auswahl des Nutzers (08.12.2026)

Acht Wald- und acht Wiesenkandidaten, je ein Bild (`preview/20261208_024607_wald_wiese_massstab/`,
Kandidaten in `preview/runde5_massstab_kandidaten.json`, 122 s). Wald mit "medium-sized" statt "large"
und "snow" im Negativ. Der Nutzer hat ausgewählt:

- **Wald 0, 2, 3:** dichter Wald mit Tannen von etwa 6 bis 8 px ("medium-sized fir trees close
  together"), Gruppen mit Gras dazwischen, und die lockere Lichtung mit wenigen großen Tannen
  ("several medium-sized fir trees with grass between them"). Die übrigen hatten lange Stämme, waren
  nur Muster oder zeigten Laubbüsche.
- **Wiese alle außer 1:** Mohn, Löwenzahn, weißer Klee, lila Blüten, dunklere Grasflecken,
  Gänseblümchen mit Abstand, dunkle Kleeflecken. Die blauen Blumen gefielen, aber das Gras wuchs dort
  in geraden Linien (braune, gerade Formen).

Übernommen in `generate_tiles.py` und Notebook (Wiese 7 Varianten, Wald 3), Vergleich beider gleich.
Testkarte aus der Auswahl (dazu Feld und Haus aus dem ersten Kurztest, angeglichen):
`preview/20261208_024607_auswahl_testkarte.png`, Naht ΔE 7,6 / 10,6 (B) und 13,4 / 15,7 (B mit Vielfalt).

Blau ohne gerade Linien, erster Versuch (`preview/20261208_025458_wiese_blau/`, je 3 Bilder):
"straight lines, planks" statt "stones along the edge" im Wiesen-Negativ machte es schlechter. Auch
die Mohnwiese bekam in 2 von 3 Bildern waagrechte Streifen, die blauen Varianten zeigten weiter braune
Linien oder Streifen. "stones along the edge" bleibt also drin, "straight lines" hilft nicht.

Zweiter Versuch mit dem alten Negativ (`preview/20261208_025644_wiese_blau2/`, je 3 Bilder):
"bright blue flowers", "blue forget-me-nots" und "light blue flower dots" zeigen alle braune Rohre,
gerade Linien, Streifen oder Wasserbecken, in 9 von 9 Bildern. Blau zieht offenbar Wasser und Rohre
in die Wiese. Die blaue Variante bleibt deshalb vorerst draußen.

Idee des Nutzers: Grasfarben in runden Formen statt in Linien. Getestet als Boden aller Wiesenvarianten
"short grass meadow seen from high above with soft round patches of lighter and darker grass" (bis 76
Tokens, `preview/20261208_025928_wiese_runde_flecken/`, 8 Varianten mit Blau, je 2 Bilder, 122 s).
Ergebnis schlechter: Runde Flecken kamen nicht, dafür waagrechte helle und dunkle Bänder in fast allen
Bildern, auch beim Mohn mit Seed 90000, der vorher ruhig war. "lighter and darker grass" liest das
Modell als Streifen. Nicht übernommen, die Wiese bleibt beim Boden ohne Zusatz.

Auf der Testkarte zeigt die Variante B (nur nach Naht) keinen einzigen Baum: Die lockere Lichtung
(im Kurztest Wald 3, jetzt Variante 2) liefert Viertel ohne Tanne, und deren Gras passt an jede Naht am besten. Bei den 512er
Ausschnitten wird ein Teil der Wald-Sprites aus dieser Variante nur Gras sein. Beim Kuratieren
oder in der Kartenauswahl muss ein Wald-Sprite deshalb mindestens einen Baum zeigen.

Für den vollen Lauf vorbereitet: der Rohordner vom 10./11.11. (alte Prompts vor Farbanker, 4000 Bilder,
7,4 GB) liegt jetzt unter `_archiv/20261110_155247_voller_lauf_vor_farbanker/`. `full_run.py --dry-run`
zeigt 4 × 1000 offene Bilder (Seeds 1000, 3000, 5000, 7000), etwa 8:20 h. Auf F: sind 1,2 TB frei.

### Prompts gegen die Prompt-Regeln geprüft (08.12.2026)

Auf Wunsch des Nutzers alle Prompts gegen die Regeln geprüft, die sich bis hierher ergeben haben (Skript
`prompt_regeln.py` im Scratchpad): höchstens 77 Tokens, Reihenfolge Trigger, Stil, Motiv, Stichworte statt
Sätze, keine Verneinung im positiven Prompt, keine Wörter mit bekannter Nebenwirkung, keine Zahlen, keine
Gewichtungs-Syntax (diffusers liest `(wort:1.3)` als Text), kein "sunlight" oder "shadows".

- Erfüllt: Tokens (Prompts 64 bis 73, Negative 73 bis 77), Reihenfolge, keine Zahlen, keine Gewichtung,
  kein Licht-Wort.
- **Haus, alle 4 Varianten:** "…, a single isolated house, no other buildings" war eine Verneinung im
  positiven Prompt. Kurztest ohne den Zusatz (`preview/20261208_031114_regeln/`, je 3 Bilder): nicht
  mehr Nebengebäude als vorher (gleiche Seeds: Variante 0 und 3 vorher mit zwei Gebäuden, jetzt mit
  einem; insgesamt 1 von 12 Bildern mit zwei Häusern). Hecken und Wege bleiben wie vorher. Übernommen.
- **Wiese "uneven patches of slightly darker grass":** waagrechte Streifen in allen 6 Testbildern
  (dieser Test 3 von 3). Die Ersatzformulierungen "a few small round grass tufts" und "soft round
  clumps of grass" streifen genauso. Variante gestrichen, ohne Blumen bleibt die Klee-Variante
  ("a few small patches of darker green clover", im Test ohne Streifen, teils sehr grell grün).
- **Feld "long straight rows":** gewollt, gerade Reihen gehören zu den Favoriten. Bleibt.

Stand für den vollen Lauf: Wiese 6, Wald 3, Feld 4, Haus 4 Varianten, Notebook und `generate_tiles.py`
gleich, Trockenlauf unverändert 4 × 1000 Bilder.

---

## 08.12.2026 – Lizenzen der Bildmodelle im Forschungsdesign

- **Geprüft an den Quellen:**
  - Lizenzseiten und Freigabefelder auf Civitai, abgerufen über die öffentliche API
    `civitai.com/api/v1/models/<id>`. Die Modellseite von Juggernaut XL leitet inzwischen auf eine
    andere Domain um.
  - Die Modellkarte von SDXL bei Hugging Face.
  - Die Lizenz von diffusers auf GitHub.
  - Die SHA256-Werte der geladenen Dateien stimmen mit Civitai überein.
- **Juggernaut XL Ragnarok** (KandooAI, mit RunDiffusion):
  - CreativeML Open RAIL++-M, Namensnennung ist Pflicht.
  - Bilder dürfen auch kommerziell genutzt werden.
  - Ableitungen nur unter denselben Bedingungen.
  - Der Autor erlaubt ausdrücklich alles, auch den Verkauf der Bilder, und bittet nur um eine Nennung.
- **SomeTile V1** (DotoroDev): CreativeML Open RAIL++-M, ohne Namensnennung, Bild und Modell kommerziell
  nutzbar, Ableitungen auch unter anderer Lizenz.
- **SDXL 1.0** (Stability AI) ist ebenfalls CreativeML Open RAIL++-M, **diffusers** ist Apache-2.0.
- **Neu gelernt:** Die RAIL++-M-Lizenz zählt Modelle, die mit synthetischen Daten des Modells trainiert
  werden, zu den Ableitungen. Das cDCGAN und das SD-1.5-LoRA können darunter fallen. Für die Arbeit
  ändert das nichts. Bei einer Weitergabe der trainierten Modelle gehören der Lizenzhinweis und die
  Nutzungsbeschränkungen (Anhang A) dazu.
- **Forschungsdesign:**
  - Sicherung: `Forschungsdesign (Backup vor Ergaenzungen 2026-12-08).docx`.
  - Neuer Abschnitt **„Nachträge (Stand 08.12.2026)“** vor den Quellen, mit je einem Absatz zu
    Juggernaut XL, SomeTile, SDXL, den Folgen für die trainierten Modelle und der Software. Er
    ersetzt den Satz zur Lizenz aus dem Nachtrag vom 05.11.
  - Fünf Einträge in den Quellen, mit Abrufdatum.
  - Wieder als nachverfolgte Änderung (Autor „Claude“). Word öffnet die Datei, und jede Einfügung
    ist nachverfolgt.
- `README.md`: Abschnitt „Lizenzen“ mit Tabelle und Wortlaut der Nennung.
- **Nebenbei bemerkt, nicht geändert:** Der Nachtrag vom 09.11. nennt CFG 6,5 „innerhalb der
  Empfehlungen der Modellkarte“. Das stimmt nur für SomeTile (CFG 3 bis 7). Juggernaut XL empfiehlt
  CFG 3 bis 6, dazu 30 bis 40 Schritte und den Sampler DPM++ 2M SDE.

---

## 08.12.2026 – Voller Lauf mit Farbanker und Maßstab

### Start

- **Gestartet** am 08.12. um 13:37 auf Wunsch des Nutzers, `full_run.py` ohne Optionen, Stand `df37d99`
  auf `main`.
- **Umfang:** 4 × 1000 Rohbilder, Seeds Wiese 1000, Wald 3000, Feld 5000, Haus 7000.
- **Protokoll:** `dataset_raw/generation_params_20261208_133733.json`.
- **Erste Wiesen:** Unter den ersten 5 Bildern hatte eines braune Rohre (ganz ohne Blau im Prompt),
  eines ein gleichmäßiges Punkteraster. Der Nutzer wollte den Rohr-Anteil nicht auszählen lassen und den
  Lauf laufen lassen. Aussortiert wird beim Kuratieren.

### Zwischenstand Wiese (15:31, 632 von 1000)

Übersicht `preview/20261208_153136_zwischenstand_voller_lauf/wiese_varianten.png`: je Variante eine Zeile
mit 10 zufälligen Bildern. Verteilung der Varianten über die Seeds: Mohn 126, Löwenzahn 103, Klee 104,
Lila 110, Gänseblümchen 110, dunkle Kleeflecken 81.

- **Mohn:** fast alles gut und einheitlich.
- **Löwenzahn:** die schwächste Variante. Kaum Löwenzahn zu sehen, dafür:
  - waagrechte Grasstreifen (01044, 01203, 01443, 01498)
  - ein Raster aus Büschen (01042)
  - braune Stöcke (01087)
  - gelbgrünes Gras
- **Klee und dunkle Kleeflecken:** teils gut, teils wieder Streifen (01452, 01084, 01433, 01576).
- **Lila und Gänseblümchen:** meist brauchbar, einige mit braunen Kästchen (01099, 01175, 01236, 01248).
- **Insgesamt:** In dieser Stichprobe fällt beim Kuratieren etwa jedes vierte Bild weg, bei Löwenzahn deutlich mehr.

### Grasfarbe: Farbangleichung zur Probe

Der Nutzer sah in den Rohbildern weiter unterschiedliche Grasfarben. Das ist erwartet: Der Farbanker im
Prompt grenzt die Farbe nur ein, gleich macht sie erst `grade_colors.py` nach dem Lauf.

Zur Probe dieselben 60 Wiesen mit `grade_colors.grade()` angeglichen. Das Ziel ist aus allen 632 Wiesen
berechnet: L\*a\*b\* = 60,6 / −16,8 / 29,1. Bögen `wiese_angeglichen_0.8.png` und `wiese_angeglichen_1.0.png`
im selben Ordner. Die Messwerte betreffen das Gras der 60 Bilder:

| | Helligkeit L* | Streuung L* | Farbabstand zum Mittel | Chroma |
|---|---|---|---|---|
| Rohbilder | 43 bis 73 | 5,79 | 12,12 | 44 |
| angeglichen, STRENGTH 0.8 | 57 bis 63 | 1,16 | 2,20 | 34 |
| angeglichen, STRENGTH 1.0 | 60 bis 62 | 0,35 | 0,42 | 34 |

**Entscheidung des Nutzers:** STRENGTH bleibt bei 0.8, dem Standard.

Streifen, das Büsche-Raster und die braunen Kästchen bleiben auch nach der Angleichung. Die muss das
Kuratieren erledigen.

### Lauf wurde langsamer: Grafikspeicher läuft voll

**Messung:** Sekunden pro Bild, aus den Zeitstempeln der Dateien.

| Uhrzeit | 13:44 | 14:04 | 14:23 | 14:33 | 15:01 | 15:31 | 15:37 |
|---|---|---|---|---|---|---|---|
| Sekunden pro Bild | 7,9 | 9,9 | 11,9 | 12,6 | 10,0 | 14,7 | 19,1 |

Bei 19 s pro Bild wäre der Lauf erst am 09.12. gegen 9 Uhr fertig geworden statt gegen 22 Uhr.

**Ursache:**
- Gemessen mit dem Windows-Leistungszähler `GPU Process Memory`: Der Lauf selbst belegte 15,4 GB
  Grafikspeicher und lagerte 1,36 GB in den Arbeitsspeicher aus. Andere Programme hatten kaum etwas auf der
  Karte, nur `dwm` mit 0,3 GB. Die erste Vermutung, andere Programme seien schuld, war falsch.
- Für die Umwandlung schaltet diffusers den VAE bei jedem Bild auf fp32 und danach zurück auf fp16
  (`force_upcast`, `pipeline_stable_diffusion_xl.py` ab Zeile 1264). Daher kommen die zwei Warnungen
  „modules in AutoencoderKL that should be kept in float32“ pro Bild.
- Der Speichervorrat von PyTorch gibt freie Blöcke nicht zurück. Die großen fp32-Blöcke wechseln sich mit
  den fp16-Blöcken des UNet ab, der Vorrat zerstückelt und wächst.
- Der Windows-Treiber (WDDM) bricht nicht mit „out of memory“ ab, sondern lagert in den
  Arbeitsspeicher aus. Der ist über PCIe angebunden und viel langsamer. Deshalb wurde der Lauf schleichend
  langsamer, statt abzubrechen.

**Abhilfe in `full_run.py`:** Neue Funktion `free_gpu_cache()`, die nach jedem gespeicherten Bild
`torch.cuda.empty_cache()` aufruft. Die Bilder ändern sich dadurch nicht. Diese Änderung ist noch nicht
committet. Das neue Protokoll nennt deshalb weiter `df37d99`.

**Neustart:**
- Der Nutzer hat den Lauf um 15:41 mit Strg+C beendet. Fertig waren 670 Wiesen, das alte Protokoll steht
  auf „abgebrochen“.
- Neu gestartet um 15:45. Der Mischschutz hat nichts beanstandet.
- Neues Protokoll: `generation_params_20261208_154506.json`.
- Die Pipeline lud 147 s (das LoRA wird auf der CPU eingeschmolzen).
- **Erste Messung nach dem Neustart (15:47):**
  - 8,9 s pro Bild im Schnitt über 8 Bilder.
  - 4,6 statt 3 Schritte pro Sekunde.
  - 8,6 GB Grafikspeicher belegt, nichts ausgelagert.
  - Die Karte zieht 268 W statt 148 W: Sie rechnet wieder, statt auf den Speicher zu warten.
  - Gegenüber dem Anfang des ersten Starts (7,4 bis 7,9 s) etwa 1 s langsamer. Vermutlich holt sich
    PyTorch nach dem Leeren bei jedem Bild den Speicher neu vom Treiber.

**Weitere Beschleunigung, mitten im Lauf nicht genutzt:** Jede dieser Maßnahmen ändert die Bilder.
Dann passten die schon fertigen Wiesen nicht mehr zum Rest.

| Maßnahme | erwarteter Gewinn |
|---|---|
| VAE, der sicher in fp16 läuft (sdxl-vae-fp16-fix) | weniger Speicher, etwas schneller |
| 20 statt 30 Schritte | etwa ein Drittel schneller |
| Lightning- oder Hyper-LoRA mit 4 bis 8 Schritten | 3- bis 5-mal schneller, müsste neu getestet werden |

Das kommt erst für einen späteren Lauf in Frage.

### Text-Encoder raus aus dem Grafikspeicher (15:56)

**Messung nach dem ersten Neustart:** Der Grafikspeicher des Laufs wurde jede Sekunde gemessen. Im
Task-Manager zeigt sich das als Sägezahn, ein Zacken pro Bild.

| Phase | Dauer | Grafikspeicher | ausgelagert |
|---|---|---|---|
| UNet, 30 Schritte | ~6 s | 8,2 GB | 0,1 GB |
| VAE in fp32 (Umwandlung ins Bild) | ~3 s | 15,1 GB | 1,7 bis 1,9 GB |
| nach `free_gpu_cache()` | | 8,2 GB | 0,1 GB |

`free_gpu_cache()` verhindert also das Wachsen, aber die Spitze passt nicht in die Karte. Gemessen
wurden 9,1 bis 9,6 s pro Bild.

**Neues Vorgehen** (Vorschlag von Claude, der Nutzer wollte es versuchen):
- **`generate_tiles.encode_prompts(pipe, klassen)`:** übersetzt alle Prompts der Klassen einmal vorab,
  Wiese, Wald, Feld und Haus zusammen 17. Es benutzt dieselbe Funktion mit denselben Argumenten, die
  `pipe()` sonst bei jedem Bild aufruft (`encode_prompt`, CFG an, ein Bild je Prompt). Der Schlüssel
  ist das Paar aus Prompt und Negativprompt.
- **`generate_tiles.slim_down(pipe)`:** danach. Es schiebt beide Text-Encoder auf die CPU (etwa 1,6 GB)
  und entfernt die LoRA-Zusatzschichten mit `unload_lora_weights()` (etwa 0,2 GB). Die eingeschmolzenen
  LoRA-Gewichte bleiben im UNet.
- **`generate_image(..., embeds=...)`:** gibt `pipe()` die vorab übersetzten Prompts statt der Texte.
  Ohne `embeds` (Notebook, `prompt_preview.py`) bleibt alles wie bisher.
- **`full_run.py`:** ruft beides direkt nach dem Laden auf und meldet „17 Prompts vorab übersetzt“.

**Prüfung vor dem Einsatz:** Der Lauf wurde bei 726 Wiesen angehalten. Das Skript `pruefe_schlank.py` im
Scratchpad hat fertige Bilder noch einmal erzeugt und pixelgenau mit den Dateien aus dem Lauf verglichen.

| Weg | Seed | Ergebnis | Zeit | Spitze reserviert |
|---|---|---|---|---|
| alt | 1000 | pixelgleich | 10,0 s (erstes Bild) | 16,1 GB |
| neu | 1000 | pixelgleich | 7,4 s | 14,7 GB |
| neu | 1700 | pixelgleich | 6,9 s | 14,5 GB |
| neu | 1000 | pixelgleich | 6,9 s | 14,4 GB |

Belegt nach dem Laden: 6,8 GB vorher, 5,1 GB nach `slim_down`. Die Bilder bleiben also genau dieselben,
der Datensatz stammt trotz der Neustarts aus einer Einstellung.

**Zweiter Neustart:**
- um 15:56 gestartet, Protokoll `generation_params_20261208_155604.json`;
- 7,1 s pro Bild;
- 4,6 Schritte pro Sekunde;
- nichts ausgelagert (0,08 GB).

Bei 3274 offenen Bildern wäre der Lauf etwa um 22:25 fertig gewesen. Tatsächlich endete er am 09.12.
um 02:46, siehe „Ende des vollen Laufs, Farbangleichung und Import“.

`encode_prompts`, `slim_down` und `free_gpu_cache` sind seit 09.12. committet (`580132c`). Die
Protokolle des Laufs nennen `df37d99`, weil sie vor dem Commit gestartet wurden.

---

## 08.12.2026 – Rolle der Composer-Sprites

**Was sie sind:** 64-px-Sprites, die `compose` in SpriteGenLM aus 2 × 2 unveränderten 32-px-Teilen
echter LPC-Pixel-Art zusammensetzt. Sie liegen in `data/composed` und als Waben in `data/hex`. Seit dem
28.10.2026 sind sie die Datenquelle im Forschungsdesign.

**Geprüft in SpriteGenLM**, nur gelesen. Die Auswertung (`evaluate`) nimmt als Referenz die
Trainingsdaten des jeweiligen Laufs (`cfg["data"]["root"]`).

| Lauf | trainiert auf | Ergebnisse |
|---|---|---|
| `gan-001`, `lora-001` | `data/composed/train` (Quadrat) | `outputs/results/results_quadrat_pilot.csv` |
| `gan-hex-001`, `lora-hex-001` | `data/hex/train` (Composer als Wabe) | `outputs/results/results.csv` |
| `gan-sdxl-001`, `lora-sdxl-001` | `data/sdxl_hex/train` (SDXL-Daten) | laufen im Spiel |

Vier Modelle haben die Composer-Sprites also als Training und als Referenz bekommen.

**Entscheidung des Nutzers:** Die Composer-Sprites müssen in der Arbeit vorkommen und dienen als
Vergleich: echte Pixel-Art gegen SDXL-erzeugte Trainingsdaten, je mit cDCGAN und LoRA.

---

## 09.12.2026 – Ende des vollen Laufs, Farbangleichung und Import

Auf Wunsch des Nutzers lief nach dem Lauf alles bis zu den fertigen Waben selbstständig durch.
Aussortiert wurde dabei nichts, das entscheidet der Nutzer. Trainiert wurde auch nicht.

### Voller Lauf

| Protokoll | Start | Ende | Status | erzeugt |
|---|---|---|---|---|
| `generation_params_20261208_133733.json` | 08.12. 13:37 | 15:41 | abgebrochen (Strg+C, Nutzer) | 670 Wiesen |
| `generation_params_20261208_154506.json` | 15:45 | 15:54 | abgebrochen (Claude, Pixelprüfung) | 56 Wiesen |
| `generation_params_20261208_155604.json` | 15:56 | 19:17 | abgebrochen, Grund nicht protokolliert | Wiese 274, Wald 1000, Feld 369 |
| `generation_params_20261208_205639.json` | 20:56 | 21:56 | abgebrochen, Grund nicht protokolliert | Feld 508 |
| `generation_params_20261209_003212.json` | 09.12. 00:29 | 02:46 | **fertig** | Feld 123, Haus 1000 |

Am Ende stehen 4 × 1000 Rohbilder in `dataset_raw`. Dank fester Seeds ist der Datensatz derselbe wie ohne
Unterbrechung. Alle Starts haben dieselben Einstellungen, der Mischschutz hat nichts beanstandet.

### Farbangleichung

`grade_colors.py` mit den Standardwerten (STRENGTH 0.8, Entscheidung des Nutzers vom 08.12.) hat
`dataset_raw` nach `dataset_graded` angeglichen, 4000 Bilder in etwa 15 Minuten. Protokoll:
`dataset_graded/grading.json`. Streuung zwischen den Bildern einer Klasse:

| Klasse | Helligkeit L* | Streuung L*, vorher → nachher | Chroma, vorher → nachher | Farbstreuung, vorher → nachher |
|---|---|---|---|---|
| Wiese | 59,8 | 4,18 → 1,07 | 42,7 → 32,7 | 12,85 → 2,97 |
| Wald | 52,1 | 4,06 → 1,55 | 33,3 → 29,7 | 5,34 → 1,82 |
| Feld | 64,6 | 3,10 → 1,92 | 71,7 → 44,5 | 9,28 → 5,35 |
| Haus | 57,4 | 3,28 → 1,35 | 35,9 → 30,0 | 6,63 → 2,27 |

### Import in SpriteGenLM

**Vorher:** `git pull` (war aktuell) und `git status`. Im Arbeitsordner lagen fremde, nicht committete
Änderungen (`PROJEKTVERLAUF.md`, `README.md`, `configs/inventory.yaml`, `docs/anhang_lizenzen_lpc.md`).
Sie blieben unberührt.

**`.gitignore`** um `data/sdxl2/*` und `data/sdxl2_hex/*` ergänzt, nach dem Muster von `data/sdxl`. Sonst
wären 6400 PNGs als ungetrackt aufgetaucht. Nicht committet.

**`import-images`** (`configs/import.yaml`, Quelle `dataset_graded`) nach `data/sdxl2`:
- je Klasse 600 Train und 200 Val, nach Quellbild getrennt;
- eine gemeinsame Palette mit 64 Farben;
- Datenstufen 25, 50 und 100 % mit je 3 Seeds;
- ein Haus-Bild ohne erkennbares Motiv ist herausgefallen.

Train und Val nehmen je Klasse erst einen Ausschnitt aus jedem Bild, bei 600 + 200 also aus 800
Rohbildern. Ein zweiter Ausschnitt aus einem Bild kommt erst dazu, wenn weniger Bilder da sind.

**`hexify --input data/sdxl2 --output data/sdxl2_hex`:** Waben für alle 3200 Sprites. Vorschau in
`outputs/hex/vorschau.png`, sie ersetzt die vorige.

**Erster Blick auf die Vorschau** (6 Train + 6 Val je Klasse):
- Das Gras hat in allen Klassen dieselbe Farbe.
- Haus und Feld sehen gut aus.
- Fehler, die beim Kuratieren raus müssen:
  - Wiese mit braunen Kästchen und Streifen
  - Feld mit braunem Linien-Labyrinth
  - Wald mit langen Stämmen von der Seite
  - Wald mit fast leerer Lichtung

### Für das Kuratieren

Bögen mit allen 4000 angeglichenen Bildern liegen unter `preview/20261209_kuratieren/`: 10 je Klasse, je
100 Bilder mit Seed-Nummer. Aussortierte Bilder kommen in SpriteGenLM in `configs/import_exclude.txt`.
Danach laufen `import-images` und `hexify` noch einmal, das dauert nur ein paar Minuten.

---

## 09.12.2026 – Kuratieren mit Messwerten

**Entscheidung des Nutzers:** 4000 Bilder von Hand durchzusehen ist zu viel. Claude sortiert aus.

**Vorgehen:**
1. Für jedes angeglichene Bild Fehlermerkmale messen, auf einer 256-px-Verkleinerung. Gemessen werden
   Streifen, Anteile von Braun, Grau, Gold und dunklem Grün sowie die längste gerade Linie aus braunen
   oder grauen Pixeln.
2. Je Klasse Bögen nach einem Merkmal sortieren und ansehen. Die Schwelle liegt dort, wo die Bilder
   gut werden.
3. Stichproben der behaltenen Bilder ansehen. Was durchrutscht, bekommt ein neues Merkmal (z. B. graue
   Rohre bei der Wiese, die der Braun-Filter nicht sieht).
4. Haus anders: Der Motivausschnitt entscheidet. Deshalb wurden alle 1000 Häuser so ausgeschnitten wie
   in `import-images` und als 64-px-Sprites angesehen.

**Regeln** (ein Bild fliegt raus, wenn eine Regel zutrifft):

| Klasse | Regel | Grund | Bilder |
|---|---|---|---|
| Wiese | `streifen_h` ≥ 2,6 | waagrechte Streifen | 203 |
| | `streifen_v` ≥ 3,4 | Raster oder senkrechte Streifen | 12 |
| | `braun` ≥ 0,055 | braune Kästchen | 96 |
| | `vlinie` ≥ 0,085, `hlinie` ≥ 0,10 | braune Rohre oder Linien | 24 / 24 |
| | `glinie` ≥ 0,09 | graue Rohre oder Mauern | 10 |
| Wald | `vlinie` ≥ 0,20 | lange Stämme | 236 |
| | `streifen_v` ≥ 6,0 | Bäume in Säulen | 53 |
| | `glinie` ≥ 0,29, `grau` ≥ 0,24 | graue Linien, Mauern, Flächen | 17 / 6 |
| | `dunkel_min` ≤ 0,06 | ein Viertel fast ohne Baum | 17 |
| | `hlinie` ≥ 0,09 | Zaun oder Mauer | 30 |
| | `rotstamm` ≥ 0,02 | rote Bäume oder Dächer | 7 |
| Feld | `gelb` < 0,2 und Farbton > 70° | kein Getreide, nur Grün | 273 |
| Haus | Motiv berührt den Bildrand | Haus abgeschnitten | 64 |
| | von Hand | zwei Häuser in einem Sprite | 7 |

Ein Bild kann unter mehrere Regeln fallen. Die Zeilen ergeben deshalb zusammen mehr als die Zahl der
aussortierten Bilder.

**Ergebnis:** 940 von 4000 Bildern aussortiert, eingetragen in SpriteGenLM `configs/import_exclude.txt`,
der Grund steht als Kommentar hinter jeder Zeile.

| Klasse | aussortiert | bleiben | Bilder Train / Val |
|---|---|---|---|
| Wiese | 291 | 709 | 532 / 177 |
| Wald | 306 | 694 | 520 / 174 |
| Feld | 273 | 727 | 545 / 182 |
| Haus | 70 | 930 | 600 / 200 |

Danach liefen `import-images` und `hexify` noch einmal: je Klasse wieder 600 Train und 200 Val in
`data/sdxl2` und `data/sdxl2_hex`. Bei Wiese, Wald und Feld stammen einige Sprites aus einem zweiten
Viertel desselben Bildes.

**Beobachtungen:**
- Die grünen Felder ohne Getreide waren schon im Rohbild grün. SDXL hat dort kein Getreide gemalt, an der
  Farbangleichung liegt es nicht.
- Gleichmäßig gelbe Felder ohne Reihen sind geblieben. Sie sind klar als Feld zu erkennen.
- Lange Stämme sind beim Wald der häufigste Fehler, fast ein Viertel der Bilder.
- Beim Haus trennt der Anteil eines zweiten Motivs nicht: Fast alle so markierten Häuser waren gut.
  Deshalb blieb es beim Randtest und den 7 Doppelhäusern von Hand.

**Ablage:** `preview/20261209_kuratieren_auto/`
- Messwerte: `merkmale.csv`, `haus_merkmale.csv`
- Liste mit Gründen: `ausschluss.txt`
- Bögen zum Festlegen der Schwellen: `kal_*.png`
- Stichproben: `stich_*.png`
- alle Haus-Sprites: `haus_sprites_*.png`
- Ergebnis: `ergebnis_sprites_train.png`
- Skripte: `skripte/`

---

## 28.12.2026 – Repo öffentlich, aufgeräumt für die Abgabe

- **Anlass:** Das Repo ist jetzt öffentlich und dient der Bachelorarbeit als digitaler Anhang.
- **Aufbau:** Skripte und Notebook liegen in `pipeline/`, die Belege zur Arbeit in `anhang/`, alles Weitere in `docs/`. An den
  Skripten haben sich nur Kommentare, Hilfetexte und Meldungen geändert, keine Logik.
- **README:** jetzt eine kurze Übersicht. Die alte README ist aufgeteilt in `docs/anleitung.md`, `docs/prompts.md`,
  `docs/designentscheidungen.md` und `docs/lizenzen.md`.
- **Anhang:** die fünf Protokolle des vollen Laufs, das Protokoll der Farbangleichung und die Kuratierung (Messwerte, Regeln,
  Ausschlussliste, Bögen, Skripte). Bisher lagen sie nur im Datenordner. Die Bögen sind als JPEG gespeichert.
- **Geprüft:** `regeln.py` erzeugt aus den Messwerten im Anhang genau die Ausschlussliste mit 940 Bildern. Die Liste stimmt mit
  `configs/import_exclude.txt` in SpriteGen überein.
- **Datensatz der Arbeit:** `sdxl3_hex` in SpriteGen. Er beruht auf denselben 4000 Rohbildern und derselben Ausschlussliste wie
  `sdxl2_hex` vom 09.12. Beim Feld kommen seit dem 12.12. nur noch Ausschnitte mit senkrechten Reihen vor, dadurch entfallen
  weitere 278 Bilder.

---

## Beobachtungen an den Skripten

- **Seeds hängen von der Klassenauswahl ab.** `generate_tiles.py --classes wald` vergibt andere
  Seeds als ein Lauf über alle Klassen. Für gleiche Bilder braucht es dieselbe Auswahl. Das
  Notebook verhält sich gleich und protokolliert die Bereiche.
- **`curate_tiles.py apply` zweimal ausführen sortiert falsche Bilder aus.** Im Notebook
  abgesichert, in der Kommandozeile nur per README-Hinweis.
- **`organize_dataset.py` leert die Zielordner nicht.** Im Notebook per Option gelöst.
- ~~`shared_palette_preview.png` war kein Farbfeld~~ – am 09.11.2026 behoben.

## Offen

Keine offenen Punkte für die Arbeit. Nicht weiterverfolgt: eine Wiese mit blauen Blumen (Blau brachte bisher immer Rohre und
Wasser).

### Erledigt

- [x] Training und Auswertung auf den kuratierten Daten: in SpriteGen abgeschlossen (Dezember 2026)
- [x] Skripte und Messwerte der Kuratierung ins Repo übernommen: `anhang/kuratierung/` (28.12.2026)
- [x] Kuratieren: 940 Bilder aussortiert, nach Messwerten von Claude auf Wunsch des Nutzers (09.12.2026, siehe
      „Kuratieren mit Messwerten“)
- [x] Voller Lauf mit Farbanker und Maßstab, Farbangleichung und Import (09.12.2026, siehe „Ende des vollen Laufs,
      Farbangleichung und Import“)
- [x] Rolle der SDXL-Daten neben den Composer-Sprites geklärt (08.12.2026, Entscheidung des Nutzers):
      Beide bleiben in der Arbeit, die Composer-Sprites als Vergleich (siehe „Rolle der Composer-Sprites“)
- [x] Modelle von Civitai laden (09.11.2026, `F:\ML\models`)
- [x] Lizenzen der Modelle in der Arbeit dokumentieren (08.12.2026, Nachtrag im Forschungsdesign)
- [x] Haus in SpriteGenLM: `configs/data.yaml` und `configs/import.yaml` nennen alle vier Klassen
      (Entscheidung vom 12.11.2026)
- [x] Erster Probelauf mit echtem SDXL (09.11.2026): CFG 6,5 und LoRA 0,8 gewählt, siehe „Vorbereitung
      des vollen Laufs“. Ein eigener Vergleich CFG 5,5 gegen 7 ist nicht dokumentiert.
- [x] Menge: 1000 Rohbilder je Klasse (Entscheidung des Nutzers vom 09.11.2026)
- [x] Train/Val-Split und Datenstufen: macht `import-images` in SpriteGenLM. Es teilt nach Rohbild auf,
      je Klasse 600 + 200 Sprites, Stufen 25/50/100 % (`configs/import.yaml`).
- [x] Menge mit Ausschnitten: `import-images` zieht je Klasse genau 600 + 200 Sprites, die Klassen sind
      also gleich groß. Nur beim Haus kann es knapp werden, siehe oben.
- [x] Abschnitt 3 im Notebook (Ausschneiden, Waben): Für den Weg über SpriteGenLM fällt er weg.
      `import-images` schneidet selbst aus `dataset_graded` aus.
- [x] Die 2071 Rohbilder mit den alten Prompts archiviert (10.11.2026, siehe oben)
- [x] Voller Lauf mit den neuen Prompts: 4 × 1000 Rohbilder (11.11.2026, siehe oben)
- [x] Probelauf der neuen Prompts (08.12.2026, siehe „Vorschau der neuen Prompts“)
- [x] Vorschauen mit Prompts nach den Favoriten und mit Pixel-Stil vorn (08.12.2026, siehe oben)
- [x] Wald noch einmal ansehen („maze“ wieder im Negativ) und Maßstab (08.12.2026, Auswahl des Nutzers)
- [x] `dataset_raw` nach `_archiv\` verschoben (08.12.2026)
