# Projektverlauf

Was in TrainDataGen getan wurde und warum. Neue Einträge kommen unten dazu.

**Ziel des Projekts:** Trainingsdaten für die Bachelorarbeit „Stilkonsistente Generierung von
2D-Pixel-Art-Tile-Sprites: LoRA-Finetuning im Vergleich zu einer GAN-Baseline“ erzeugen, und zwar
für beide Modelle: das SD-1.5-LoRA und das cDCGAN.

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

- Privates Repository [MoFrei98/TrainDataGen](https://github.com/MoFrei98/TrainDataGen). Es ist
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

## Beobachtungen an den Skripten

- **Seeds hängen von der Klassenauswahl ab.** `generate_tiles.py --classes wald` vergibt andere
  Seeds als ein Lauf über alle Klassen. Für gleiche Bilder braucht es dieselbe Auswahl. Das
  Notebook verhält sich gleich und protokolliert die Bereiche.
- **`curate_tiles.py apply` zweimal ausführen sortiert falsche Bilder aus.** Im Notebook
  abgesichert, in der Kommandozeile nur per README-Hinweis.
- **`organize_dataset.py` leert die Zielordner nicht.** Im Notebook per Option gelöst.
- ~~`shared_palette_preview.png` war kein Farbfeld~~ – am 09.11.2026 behoben.

## Offen

- [ ] Rolle der SDXL-Daten neben den Composer-Sprites klären (Ersatz, Plan C oder gar nicht)
- [ ] Haus in SpriteGenLM: `configs/data.yaml` nennt noch drei Klassen, der Composer kann nur
      17 Bauweisen. Klären, ob Haus dort zurückkommt oder nur aus SDXL-Daten stammt
- [x] Modelle von Civitai laden (09.11.2026, `F:\ML\models`)
- [ ] Lizenzen der Modelle in der Arbeit dokumentieren (Juggernaut XL verlangt Namensnennung)
- [ ] Ersten Probelauf mit echtem SDXL im Notebook machen, CFG 5,5 gegen 7 vergleichen
- [ ] Menge festlegen: für 600 + 200 Sprites je Klasse etwa 1000 Rohbilder je Klasse erzeugen
- [ ] Train/Val-Split und Datenstufen-Listen wie in SpriteGenLM, falls die SDXL-Daten trainiert werden.
      Mit Ausschnitten nach Rohbild gruppieren (`crop_sources.json`)
- [x] Die 2071 Rohbilder mit den alten Prompts archiviert (10.11.2026, siehe oben)
- [ ] Menge mit Ausschnitten neu festlegen: 1000 Rohbilder ergeben bei Wiese, Wald und Feld 4000
      Sprites, beim Haus 1000. Für gleich große Klassen reichen bei den flächigen Klassen etwa 250
      Rohbilder
- [ ] Ausschneiden im Forschungsdesign nachtragen (Datenaufbereitung, Split nach Rohbild)
- [x] Voller Lauf mit den neuen Prompts: 4 × 1000 Rohbilder (11.11.2026, siehe oben)
- [ ] Abschnitt 3 im Notebook laufen lassen (Ausschneiden, Waben), danach kuratieren
