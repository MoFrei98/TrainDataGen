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

## Beobachtungen an den Skripten (nicht geändert)

- **Seeds hängen von der Klassenauswahl ab.** `generate_tiles.py --classes wald` vergibt andere
  Seeds als ein Lauf über alle Klassen. Für gleiche Bilder braucht es dieselbe Auswahl. Das
  Notebook verhält sich gleich und protokolliert die Bereiche.
- **`curate_tiles.py apply` zweimal ausführen sortiert falsche Bilder aus.** Im Notebook
  abgesichert, in der Kommandozeile nur per README-Hinweis.
- **`shared_palette_preview.png` aus `postprocess_tiles.py`** ist kein Farbfeld, sondern die
  quantisierte Stichproben-Collage, gestaucht auf 512×64. Das Notebook speichert stattdessen ein
  echtes Farbfeld.
- **`organize_dataset.py` leert die Zielordner nicht.** Im Notebook per Option gelöst.

## Offen

- [ ] Rolle der SDXL-Daten neben den Composer-Sprites klären (Ersatz, Plan C oder gar nicht)
- [ ] Modelle von Civitai laden, Lizenzen prüfen und dokumentieren
- [ ] Ersten Probelauf mit echtem SDXL im Notebook machen
- [ ] Falls die Pipeline genutzt wird: an den Stand vom 28.10.2026 anpassen (3 Klassen, 64 px,
      Wabenmaske, Captions aus Stil-Token und Klassenwort)
