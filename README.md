# TrainDataGen

Erzeugt die Bilder, aus denen der Trainingsdatensatz der folgenden Bachelorarbeit entsteht:

> **Stilkonsistente Generierung von 2D-Pixel-Art-Tile-Sprites: LoRA-Finetuning im Vergleich zu einer GAN-Baseline**

Ein Diffusionsmodell (SDXL mit Tileset-LoRA) malt Landschaftskacheln in vier Klassen: Wiese, Wald, Feld und Haus.
Danach werden die Farben aller Bilder angeglichen und Fehlgriffe aussortiert. Aus dem Rest schneidet das
Schwesterprojekt [SpriteGen](https://github.com/MoFrei98/SpriteGen) die 64×64-Sprites, mit denen beide Modelle der Arbeit
trainieren.

![Vom Rohbild zum Sprite: je Klasse zwei Beispiele als Rohbild, nach der Farbangleichung und als fertiges Sprite](docs/bilder/uebersicht.png)

*Je Klasse zwei zufällig gezogene Bilder aus dem Trainingsdatensatz. Bilder erzeugt mit Juggernaut XL (Ragnarok) von
KandooAI/RunDiffusion und SomeTile von DotoroDev ([Lizenzen](docs/lizenzen.md)).*

## Schnell gefunden

| Ich möchte … | Hier |
|---|---|
| die Belege zur Arbeit sehen | [`anhang/`](anhang/README.md) |
| wissen, mit welchen Prompts die Bilder entstanden | [`docs/prompts.md`](docs/prompts.md) |
| wissen, warum die Pipeline so gebaut ist | [`docs/designentscheidungen.md`](docs/designentscheidungen.md) |
| sehen, was wann getan wurde | [`PROJEKTVERLAUF.md`](PROJEKTVERLAUF.md) |
| die Pipeline selbst ausführen | [`docs/anleitung.md`](docs/anleitung.md) |
| die Lizenzen der Bildmodelle prüfen | [`docs/lizenzen.md`](docs/lizenzen.md) |

## Einordnung

```mermaid
flowchart LR
    subgraph T["TrainDataGen (dieses Repo)"]
        A["Rohbilder erzeugen"] --> B["Farben angleichen"] --> C["Fehlgriffe aussortieren"]
    end
    C --> S["SpriteGen: Datensatz, Training, Auswertung"]
    S --> D["DorfGen: Spiel als Demonstrator"]
```

| Projekt | Aufgabe | Abschnitt der Arbeit |
|---|---|---|
| **TrainDataGen** | Rohbilder erzeugen, Farben angleichen, Fehlgriffe aussortieren | 3.2, 4.1 |
| [SpriteGen](https://github.com/MoFrei98/SpriteGen) | Datensatz bauen, LoRA und cDCGAN trainieren und auswerten, Inferenzserver | 3 bis 5 |
| [DorfGen](https://github.com/MoFrei98/DorfGen) | Demonstrator in Unity | 4.3 |

## Der Datensatz in Zahlen

| | Wiese | Wald | Feld | Haus | gesamt |
|---|---|---|---|---|---|
| Rohbilder (1024×1024) | 1000 | 1000 | 1000 | 1000 | **4000** |
| aussortiert | 291 | 306 | 273 | 70 | **940** |
| Sprites für Training / Validierung | 600 / 200 | 600 / 200 | 600 / 200 | 600 / 200 | **2400 / 800** |

- **Erzeugung:** Juggernaut XL Ragnarok mit SomeTile-LoRA (Stärke 0,8), 30 Schritte, CFG 6,5, ein fester Seed je Bild,
  knapp 9 Stunden Rechenzeit am 08. und 09.12.2026.
- **Farbangleichung:** in CIELAB, Farbstreuung innerhalb der Klassen dadurch um 42 bis 77 % kleiner.
- **Aussortieren:** nach Messwerten mit festen Schwellen, beim Haus zusätzlich 7 Bilder nach Sichtung.
- **Sprites:** Beim Feld liefern weitere 278 Bilder keinen passenden Ausschnitt. Training und Validierung sind nach
  Rohbild getrennt.

## Aufbau

```
pipeline/          Skripte und Notebook
anhang/            Belege zur Arbeit: Protokolle, Farbangleichung, Kuratierung
docs/              Anleitung, Prompts, Designentscheidungen, Lizenzen
PROJEKTVERLAUF.md  Entwicklungstagebuch
requirements.txt   Python-Pakete (PyTorch getrennt, siehe Anleitung)
```

Diese Skripte haben den Datensatz der Arbeit erzeugt:

| Skript | Aufgabe |
|---|---|
| [`full_run.py`](pipeline/full_run.py) | voller Lauf, pausier- und fortsetzbar, schreibt ein Protokoll |
| [`generate_tiles.py`](pipeline/generate_tiles.py) | Modell laden und einzelne Bilder erzeugen |
| [`workflow.ipynb`](pipeline/workflow.ipynb) | Parameter und Prompts, Probeläufe |
| [`prompt_preview.py`](pipeline/prompt_preview.py) | Prompt-Varianten testen |
| [`grade_colors.py`](pipeline/grade_colors.py) | Farben angleichen |
| [`anhang/kuratierung/skripte/`](anhang/kuratierung/skripte) | Fehlgriffe messen und aussortieren |

Die übrigen Skripte in `pipeline/` dienen der Vorschau oder stammen aus einem früheren Weg ohne SpriteGen. Sie stehen in der
[Anleitung](docs/anleitung.md#eigener-weg-bis-zum-datensatz-nicht-für-die-arbeit-verwendet).

## Ausführen

Nötig sind Python ab 3.10, eine CUDA-Grafikkarte mit 16 GB und zwei Modelle von Civitai. Die Einrichtung beschreibt die
[Anleitung](docs/anleitung.md#installation). Danach:

```powershell
.venv\Scripts\python.exe pipeline\full_run.py --dry-run
```

```powershell
.venv\Scripts\python.exe pipeline\full_run.py
```

```powershell
.venv\Scripts\python.exe pipeline\grade_colors.py
```

Modelle, Rohbilder und Trainingsbilder liegen nicht im Repo.
