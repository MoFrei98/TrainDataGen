# Prompts

Mit diesen Prompts entstanden die 4 × 1000 Rohbilder des Datensatzes (Lauf vom 08. und 09.12.2026). Sie stehen wörtlich
in den [Protokollen](../anhang/protokolle/), je Bild wählt der Seed eine Variante der Klasse.

## Prompts des Datensatzes

Jeder Prompt hat denselben Rahmen (`build_prompt`), nur das Motiv wechselt:

> `sometile, 16-bit pixel art, flat color shading, hard pixel edges, limited color palette, top-down rpg terrain, seamless, `**Motiv**`, soft natural daylight, even lighting, consistent muted natural colors, sage green grass, earthy browns`

| Klasse | Seeds | Motiv |
|---|---|---|
| Wiese | 1000 bis 1999 | short grass meadow seen from high above, a few tiny red poppies |
|  |  | short grass meadow seen from high above, a few tiny yellow dandelions |
|  |  | short grass meadow seen from high above, a few tiny white clover flowers |
|  |  | short grass meadow seen from high above, a few tiny purple wildflowers |
|  |  | short grass meadow seen from high above, a few tiny white daisies far apart |
|  |  | short grass meadow seen from high above, a few small patches of darker green clover |
| Wald | 3000 bis 3999 | pine forest seen from directly above, medium-sized fir trees close together |
|  |  | dense pine forest seen from directly above, medium-sized fir trees in little groups with grass between them |
|  |  | sparse pine forest seen from directly above, several medium-sized fir trees with grass between them |
| Feld | 5000 bis 5999 | farmland soil with soft curved furrows, a few patches of golden wheat |
|  |  | harvested wheat field seen from directly above, short pale stubble in long soft rows |
|  |  | golden wheat field seen from directly above, long straight rows of ripe wheat with narrow strips of grass between them |
|  |  | barley field seen from directly above, long straight rows of pale golden barley with narrow strips of grass between them |
| Haus | 7000 bis 7999 | open grass meadow, a small cottage with a thatched roof and wooden walls, a single isolated house |
|  |  | open grass meadow, a single stone house with a red tiled roof and a chimney, a single isolated house |
|  |  | open grass meadow with tiny white flowers, a small stone cottage with a red roof, a single isolated house |
|  |  | open grass meadow with small bushes and stones, a wooden house with a shingle roof, a single isolated house |

**Negativprompt für alle Klassen:** blurry, smooth shading, soft gradient, airbrushed, painting, illustration, photo, photorealistic, 3d render, isometric, watermark, low quality, character, person, cartoon, dramatic lighting, dark

| Klasse | zusätzlicher Negativprompt |
|---|---|
| Wiese | frame, border, stones along the edge, grid, checkerboard, stripes, rows, hedges, fence, path, tall grass, large flowers |
| Wald | path, road, tree trunks, fallen logs, stone wall, paving stones, bare soil, tree stumps, hedges, maze, tiny trees, snow |
| Feld | red flowers, large plants, bricks, fabric, stone tiles, walls, pipes, water, grid, checkerboard, frame, border |
| Haus | path, dirt path, footpath, road, fence, wall, fenced yard, frame, border, grid, village, multiple houses |

**Einstellungen:** 1024×1024 px, 30 Schritte, CFG 6,5, LoRA-Stärke 0,8, Euler-Ancestral-Sampler, alle Klassen nahtlos,
Haus zentriert.

## Regeln

So sind die Prompts entstanden. Der Weg dorthin steht im [Projektverlauf](../PROJEKTVERLAUF.md).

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
