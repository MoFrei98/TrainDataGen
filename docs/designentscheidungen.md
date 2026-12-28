# Designentscheidungen

Warum die Pipeline so gebaut ist. Die Regeln für die Prompts stehen in [prompts.md](prompts.md), die zeitliche Abfolge im
[Projektverlauf](../PROJEKTVERLAUF.md).

- **Eine Farbwelt und ein Maßstab für alle Klassen** (07.12.2026). Im Spiel lagen die Karten wie
  ein Flickenteppich nebeneinander. Schon die echten Trainingssprites, zufällig gelegt, sahen so aus:
  knallgrüne Wiese (Chroma 72) neben grauem „Wald“ (16), jede Wiese etwas anders hell, Gras ums Haus
  gelber als die Wiese, Kohlköpfe so groß wie ein Haus. Ein Modell, das die Daten perfekt trifft,
  könnte es nicht besser. Deshalb: derselbe Farbanker in jedem Prompt, Wald und Feld von oben mit
  festem Maßstab, danach die Farbangleichung (Schritt 1b) und in SpriteGen eine gemeinsame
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
  sie aber nicht. Das ist eine Limitation der Arbeit.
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
  (`STYLE_ANCHOR`, damals am Ende, seit 08.12.2026 vorn im Prompt, siehe [prompts.md](prompts.md)).
  Vorher war mal ein einzelnes Hauptmotiv beschrieben, mal nur eine Fläche, und das Licht wechselte.
  „sunlight“, „shadows“ oder „dappled sunlight“ führen bei Juggernaut XL zu dunklen Bildern mit
  Lichtstrahlen, der Negativprompt schließt dramatisches Licht, Lichtstrahlen und Dunkelheit aus.
  „flat colors“ steht nicht mehr im Negativprompt, weil Pixel-Art von flächigen Farben lebt. Gegen
  den gemalten Look stehen dort jetzt „soft gradient, airbrushed“.
- **Höchstens 77 Tokens.** SDXL liest pro Prompt nur 77 Tokens und schneidet den Rest still ab.
  Prompts und Negativprompt bleiben darunter, das Notebook warnt sonst.
- **BOX vor Nearest.** Die „Pixelblöcke“ von SDXL sind unregelmäßig. Ein direkter Nearest-Downscale
  träfe zufällige Stellen und wäre verrauscht. Der Flächenmittelwert auf 128 glättet das zuerst.
- **Über 128 px statt direkt auf 64 px.** Ein Vergleich am 09.11.2026 hat gezeigt: Direkt auf 64 px
  wirkt ruhiger, aber Konturen und Glanzlichter verblassen. Über 128 px bleibt mehr Kontrast.
- **Eine Palette für alles.** Alle Sprites stammen aus demselben Farbraum. Das sorgt für
  Stilkonsistenz und macht die Paletten-Treue messbar.
- **Wabenmaske wie im Spiel.** Gleiche Geometrie wie DorfGen (`HexGeometry.cs`) und SpriteGen
  (`spritegen/data/hexify.py`): Ein Pixel gehört zur Wabe, sobald es sie mit einer Fläche berührt.
- **Genauere Raster-Erkennung.** Werkzeuge wie *pixelart-cleaner* oder *pixeldetector* erkennen
  das Pixelraster direkt und liefern schärfere Ergebnisse. Sie sind bewusst nicht eingebunden,
  pixelart-cleaner unter anderem wegen seiner GPL-3.0-Lizenz. `measure_pixel_grid.py` nutzt nur
  dasselbe Prinzip (Autokorrelation der Kanten), der Code ist eigener.

## Unterschiede zu den Composer-Daten

SpriteGen enthält eine zweite Datenquelle: Sprites aus echter LPC-Pixel-Art, vom Composer zusammengesetzt. In der
Arbeit dienen sie als Gegenprobe. Format, Größe, Wabe, Hintergrund und Captions sind gleich, es bleiben:

| Punkt | Daten aus TrainDataGen | Composer-Daten |
|---|---|---|
| Quelle | SDXL mit SomeTile-LoRA | 2×2 unveränderte 32-px-Teile aus LPC-Grafiken |
| Klassen | Wiese, Wald, Feld, Haus | Wiese, Wald, Feld (für Haus gab es nur 17 Bauweisen) |
| Rolle in der Arbeit | Hauptdatensatz | Gegenprobe |
