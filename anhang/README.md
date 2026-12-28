# Anhang

Belege zu den Rohbildern des Trainingsdatensatzes (Abschnitte 3.2 und 4.1 der Arbeit). Messwerte, Konfigurationen und
Abbildungen zu Training und Auswertung liegen in [SpriteGen](https://github.com/MoFrei98/SpriteGen).

| Aussage in der Arbeit | Beleg |
|---|---|
| 1000 Rohbilder je Klasse, feste Seeds, 30 Schritte, CFG 6,5, LoRA-Stärke 0,8 | [`protokolle/`](protokolle), lesbar in [`docs/prompts.md`](../docs/prompts.md) |
| Farben der Rohbilder je Klasse angeglichen | [`protokolle/grading.json`](protokolle/grading.json) |
| 940 von 4000 Rohbildern aussortiert | [`kuratierung/ausschluss.txt`](kuratierung/ausschluss.txt) |
| Aussortiert nach Messwerten | [`kuratierung/merkmale.csv`](kuratierung/merkmale.csv), [`kuratierung/haus_merkmale.csv`](kuratierung/haus_merkmale.csv) |
| Schwellen an Beispielbögen festgelegt | [`kuratierung/skripte/regeln.py`](kuratierung/skripte/regeln.py), [`kuratierung/boegen/`](kuratierung/boegen) |

## Protokolle

Der volle Lauf wurde viermal unterbrochen und fortgesetzt. Jeder Start schreibt ein eigenes Protokoll. Einstellungen, Prompts
und Seeds sind in allen fünf gleich.

| Protokoll | Start | Ende | erzeugt |
|---|---|---|---|
| [`…_20261208_133733`](protokolle/generation_params_20261208_133733.json) | 08.12.2026, 13:37 | 15:41 | Wiese 670 |
| [`…_20261208_154506`](protokolle/generation_params_20261208_154506.json) | 08.12.2026, 15:45 | 15:54 | Wiese 56 |
| [`…_20261208_155604`](protokolle/generation_params_20261208_155604.json) | 08.12.2026, 15:56 | 19:17 | Wiese 274, Wald 1000, Feld 369 |
| [`…_20261208_205639`](protokolle/generation_params_20261208_205639.json) | 08.12.2026, 20:56 | 21:56 | Feld 508 |
| [`…_20261209_003212`](protokolle/generation_params_20261209_003212.json) | 09.12.2026, 00:32 | 02:46 | Feld 123, Haus 1000 |

`grading.json` enthält die Zielwerte der Farbangleichung und die Streuung je Klasse vorher und nachher:

| Klasse | Streuung der Helligkeit (L*) | Streuung der Farbe |
|---|---|---|
| Wiese | 4,18 → 1,07 | 12,85 → 2,97 |
| Wald | 4,06 → 1,55 | 5,34 → 1,82 |
| Feld | 3,10 → 1,92 | 9,28 → 5,35 |
| Haus | 3,28 → 1,35 | 6,63 → 2,27 |

## Kuratierung

| Datei | Inhalt |
|---|---|
| [`ausschluss.txt`](kuratierung/ausschluss.txt) | die 940 aussortierten Bilder, jeweils mit Grund und Messwert |
| [`merkmale.csv`](kuratierung/merkmale.csv) | 13 Messwerte für jedes der 4000 Bilder, zum Beispiel Streifen, Braunanteil und längste Linie |
| [`haus_merkmale.csv`](kuratierung/haus_merkmale.csv) | je Haus: berührt das Gebäude den Bildrand, gibt es ein zweites Motiv, wie groß ist es |
| [`haus_boxen.csv`](kuratierung/haus_boxen.csv) | Größe und Lage des Ausschnitts um jedes Haus |
| [`boegen/kal_*.jpg`](kuratierung/boegen) | Bilder nach einem Messwert sortiert, daran wurden die Schwellen festgelegt |
| [`boegen/stich_*.jpg`](kuratierung/boegen) | Stichproben der behaltenen Bilder zur Kontrolle |
| [`skripte/`](kuratierung/skripte) | Messung (`merkmale.py`, `haus_merkmale.py`), Regeln (`regeln.py`) und Bögen |

Die Regeln mit Schwellen und Trefferzahlen stehen im
[Projektverlauf](../PROJEKTVERLAUF.md#09122026--kuratieren-mit-messwerten).

**Nachrechnen:** Aus den Messwerten ergibt sich die Ausschlussliste ohne Bilder und ohne Zusatzpakete. Im Projektordner:

```powershell
python anhang\kuratierung\skripte\regeln.py anhang\kuratierung\merkmale.csv anhang\kuratierung\haus_merkmale.csv ausschluss_neu.txt
```

Die übrigen Skripte sind so abgelegt, wie sie liefen. Sie brauchen die Bilder und zum Teil SpriteGen (früher SpriteGenLM) und
enthalten Pfade des ursprünglichen Rechners.

Die Bögen zeigen Bilder, die mit Juggernaut XL (Ragnarok) von KandooAI/RunDiffusion und SomeTile von DotoroDev erzeugt wurden
([Lizenzen](../docs/lizenzen.md)).
