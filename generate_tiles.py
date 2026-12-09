"""
generate_tiles.py
------------------
Erzeugt rohe Trainingsdaten-Kandidaten für die Bachelorarbeit
("Stilkonsistente Generierung von 2D-Pixel-Art-Tile-Sprites") per
Stable-Diffusion-XL + einem Top-down-Tileset-LoRA.

WARUM SDXL statt SD 1.5?
Das eigentliche LoRA-Finetuning in der Arbeit läuft auf SD 1.5. Würde man
die Trainingsdaten ebenfalls mit (einem bereits auf Pixel-Art spezialisierten)
SD 1.5 erzeugen, bestünde die Gefahr, dass man im Ergebnis nur misst, wie gut
SD-1.5-LoRA den Output von SD 1.5 selbst reproduzieren kann – was die
GAN-Baseline unfair benachteiligen würde, da sie eine für sie völlig fremde
Verteilung lernen müsste. SDXL als Generator ist ein anderes Modell/Latent-
Space als das SD-1.5-Finetuning-Ziel, was dieses Zirkularitätsproblem deutlich
abschwächt (aber nicht vollständig beseitigt – das gehört als bewusste
Design-Entscheidung + Limitation ins Methodik-Kapitel, siehe README.md).

Dieses Skript läuft lokal auf deiner Maschine (RTX 5070 Ti), NICHT in der
Cloud-Sandbox. Setup siehe README.md.

Erwartete Modelle (manuell von Civitai herunterladen, Lizenzbedingungen
beachten und in der Thesis dokumentieren):
  - Checkpoint: eine SDXL-Basis, z.B. Juggernaut XL (civitai.com/models/133005)
  - LoRA:      "SomeTile Tile-set" (civitai.com/models/1260880/sometile-tile-set)
               Trigger-Wort: "sometile"

Beide Pfade unten in CHECKPOINT_PATH / LORA_PATH eintragen.
"""

import argparse
import random
from dataclasses import dataclass, field
from pathlib import Path

from paths import DATA_DIR, MODELS_DIR  # setzt HF_HOME auf F:, muss vor diffusers kommen

import numpy as np
import torch
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler
from PIL import Image


# ---------------------------------------------------------------------------
# Konfiguration – hier anpassen
# ---------------------------------------------------------------------------

# Modelle und Daten liegen auf F:, nicht auf C: (siehe paths.py)
CHECKPOINT_PATH = str(MODELS_DIR / "JuggernautXL_Ragnarok_ByRunDiffusion.safetensors")  # Juggernaut XL Ragnarok, SDXL 1.0
LORA_PATH = str(MODELS_DIR / "SomeTile_Tile-set.safetensors")                           # SomeTile V1, SDXL 1.0
LORA_TRIGGER_WORD = "sometile"
LORA_SCALE = 0.8   # 0.7-0.9 laut Modellkarte; 1.0 ist oft zu stark/eintönig

OUTPUT_DIR = DATA_DIR / "dataset_raw"

RESOLUTION = 1024      # von der LoRA-Karte empfohlen, SDXL ist auf 1024 px trainiert
STEPS = 30             # Modellkarte empfiehlt 25-40
CFG_SCALE = 6.5        # Modellkarte empfiehlt 3-7; etwas höher, damit Anzahl und Lage der Objekte eher stimmen

NUM_IMAGES_PER_CLASS = 1000  # Forschungsdesign: 600 Training + 200 Validierung je Klasse,
                             # plus 15-30% Ausschuss beim Kuratieren
SEED_START = 1000           # fortlaufende Seeds -> reproduzierbar, pro Bild += 1

# Nahtlos-Modus (siehe set_seamless): verhindert den Rahmen, den das Tileset-LoRA sonst gern um
# Motive zieht (Steinmauer um Wiesen, Baumring um Wald, Zaun um Häuser). Alle Sprites lassen sich
# so nahtlos mit der Umgebung verbinden.
SEAMLESS_CLASSES = ["wiese", "wald", "feld", "haus"]
# Im Nahtlos-Modus kennt das Modell keine Bildmitte, ein Haus kann über den Rand wandern. Für diese
# Klassen wird das fertige Bild deshalb zyklisch verschoben, bis das Motiv mittig liegt (siehe
# center_on_subject). Bei nahtlosen Bildern entsteht dadurch keine Kante.
CENTER_CLASSES = ["haus"]

# Das fertige Sprite hat 64x64 px. Aus 512er Ausschnitten (crop_cells.py) entspricht ein
# Sprite-Pixel 8x8 px des Rohbilds, aus dem ganzen 1024er Bild 16x16 px.
# Details müssen also groß genug sein, um ein paar Sprite-Pixel zu füllen, und alles
# Wichtige gehört in die Mitte: Die Wabe schneidet links, rechts und an den Ecken ab.
# Pflanzen im Feld nicht als "weeds" beschreiben, das LoRA setzt sie sonst als rechteckige
# Rasenstücke ins Feld. Keine Mohnblumen im Feld, das LoRA übertreibt sie.
# Prompts, Negativprompts und Stil-Anker wie in der Parameterzelle von workflow.ipynb (Stand
# 10.11.2026). Notebook und full_run.py setzen ihre Werte ohnehin selbst.
# Gemeinsamer Negativprompt für alle Klassen. "flat colors" steht nicht mehr drin, weil Pixel-Art
# von flächigen Farben lebt, "soft gradient, airbrushed" hält trotzdem den gemalten Look fern.
# Was nur eine Klasse betrifft (z.B. "path" beim Wald, das bei Häusern stören würde), steht im
# Negativteil der Klasse. Zusammen höchstens 77 Tokens.
# 08.12.2026: "painting, illustration" dazu, weil Wiese und Feld als gemalte Textur statt als Pixel-Art kamen,
# "light rays" dafür raus ("dramatic lighting" deckt es ab).
NEGATIVE_PROMPT = (
    "blurry, smooth shading, soft gradient, airbrushed, painting, illustration, photo, photorealistic, "
    "3d render, isometric, watermark, low quality, character, person, cartoon, "
    "dramatic lighting, dark"
)

# Fester Stil-Anker und eine Lichtbeschreibung für alle Klassen, build_prompt setzt beides in jeden
# Prompt. Kein "sunlight" oder "shadows": Juggernaut XL macht daraus dunkle Bilder mit Lichtstrahlen.
# Seit 08.12.2026 steht der Stil direkt hinter dem Trigger-Wort statt am Ende: Am Ende wirkte er kaum,
# Wiese und Feld kamen als gemalte Texturen, Haus und Wald als Pixel-Art. Ziel ist für alle Klassen der
# 16-Bit-Pixel-Art-Stil der Rollenspiel-Kacheln (wie die Favoriten Haus 1b/2b und Wald 4a/4c).
STYLE_ANCHOR = "16-bit pixel art, flat color shading, hard pixel edges, limited color palette"
LIGHTING = "soft natural daylight, even lighting"
# Dieselbe Farbwelt für alle Klassen (07.12.2026): die Farben müssen über alle Klassen und Bilder konsistent sein,
# sonst passen die Karten im Spiel nicht zusammen. Kurz, damit jeder Prompt unter 77 CLIP-Tokens bleibt.
# Seit 08.12.2026 nennt der Anker das Gras ausdrücklich: Gras hat in allen vier Klassen dieselbe Farbe
# (Wiese, Lücken im Wald, Streifen im Feld, Gras ums Haus). Ohne "soft", das machte das Gras blass.
COLOR_ANCHOR = "consistent muted natural colors, sage green grass, earthy browns"


def build_prompt(ground: str, accent: str) -> str:
    """Einheitliches Muster: Trigger + Stil-Anker + Boden/Textur + Akzent-Objekt(e) + feste Beleuchtung + feste Farben."""
    return ", ".join([LORA_TRIGGER_WORD, STYLE_ANCHOR, "top-down rpg terrain", "seamless", ground, accent, LIGHTING,
                      COLOR_ANCHOR])


@dataclass
class TileClass:
    name: str                 # interner Klassenname (Ordnername), z.B. "wald"
    label_de: str              # für Logging / spätere Captions
    prompts: list[str] = field(default_factory=list)
    negative: str = ""         # Negativbegriffe nur für diese Klasse, kommen an NEGATIVE_PROMPT dran

    def negative_prompt(self) -> str:
        return f"{NEGATIVE_PROMPT}, {self.negative}" if self.negative else NEGATIVE_PROMPT


# Mehrere Prompt-Varianten pro Klasse sorgen für Variation innerhalb der
# Kategorie (unterschiedliche Sub-Motive), während der Trigger-Word + die
# gemeinsamen Stil-Tags für Konsistenz über alle Klassen hinweg sorgen.
# Klassen wie im Forschungsdesign (Nachtrag vom 09.11.2026): Wiese, Wald, Feld, Haus.
# Die Reihenfolge bestimmt die Seed-Bereiche.
_ISOLATED = "a single isolated house"   # gegen ganze Dorf-Szenen mit Wegen und Zäunen
# 08.12. (Prompt-Regeln): ", no other buildings" gestrichen. Eine Verneinung im positiven Prompt kann "buildings"
# eher hineinholen, im Kurztest kamen ohne sie nicht mehr Nebengebäude. "village, multiple houses" steht im Negativ.

# Maßstab (08.12.2026), gemessen in der 64-px-Wabe: Haus etwa 34 px breit, Tanne 4-5 px, Mohnblüte
# 5-6 px, Weizenreihe etwa 3 px. Eine Blume war also größer als ein Baum, ein Haus 7-8 Bäume breit.
# Ziel in der Wabe: Haus 26-30 px, Baumkrone 10-12 px, Busch 4-6 px, Blüte 1-2 px (nur Farbtupfer),
# Feldreihe 3-4 px. Der Ausschnitt bleibt dafür gleich (512 px -> 64 px): Ein Pixel-Art-Pixel ist
# etwa 7 Rohpixel groß und soll in jeder Klasse etwa ein Sprite-Pixel werden. Den Maßstab liefert
# deshalb der Prompt: "medium-sized" bei den Bäumen, "tiny" bei den Blumen, Gras von oben statt hoher Halme.
# "large" ließ die Tannen klein oder machte Riesentannen mit Schnee (Kurztest 08.12., 02:37).
CLASSES: list[TileClass] = [
    # Seit 08.12.2026 nach den Favoriten aus der Vorschau vom 08.12. aufgebaut (Wiese: Mohn-Wiese, Wald: Nadelwald,
    # Feld: Weizen und Stoppelfeld, Haus: Reetdach-Kate und Steinhaus). Wiese: derselbe Grasboden, wechselnde
    # Blumenfarben, eine Variante ganz ohne Blumen. Zweite Runde 08.12.: Hahnenfuß (Rohre, Steinplatten), "ohne Blumen"
    # (Streifen), Wald 1 und 2 (Stämme, Laubbäume) und Haus 2 (viele kleine Häuser) ersetzt.
    # Dritte Runde 08.12. (Kurztest Maßstab, Auswahl des Nutzers): Wiese ohne Kornblumen (Gras in geraden
    # Linien), dafür Löwenzahn, Klee, Gänseblümchen mit Abstand und zwei Varianten ohne Blumen. Wald nur noch
    # drei Varianten mit "medium-sized" statt "large".
    # Prompt-Regeln 08.12.: "uneven patches of slightly darker grass" raus, es kam in allen 6 Testbildern als
    # waagrechte Streifen. Ohne Blumen bleibt die Klee-Variante.
    TileClass("wiese", "Wiese", [
        build_prompt("short grass meadow seen from high above", "a few tiny red poppies"),
        build_prompt("short grass meadow seen from high above", "a few tiny yellow dandelions"),
        build_prompt("short grass meadow seen from high above", "a few tiny white clover flowers"),
        build_prompt("short grass meadow seen from high above", "a few tiny purple wildflowers"),
        build_prompt("short grass meadow seen from high above", "a few tiny white daisies far apart"),
        build_prompt("short grass meadow seen from high above", "a few small patches of darker green clover"),
    ],
        negative="frame, border, stones along the edge, grid, checkerboard, stripes, rows, hedges, fence, path, "
                 "tall grass, large flowers"),
    # Wald und Feld seit 07.12.2026 von direkt oben mit festem Maßstab (Krone etwa so groß wie ein Haus, Feldpflanzen
    # nur als Reihen). Vorher Waldboden mit Stämmen und Ruinen, Kohl so groß wie ein Haus, Stoppelfeld mit Mauern.
    # 08.12.: alle Varianten wie der Nadelwald (kleine Tannen auf Gras), Laubkronen wurden zur Blattstruktur.
    # "maze" blieb nach der Kürzung am 08.12. kurz draußen, sofort kamen Labyrinth- und Leiterbahnlinien.
    # Maßstab 08.12.: "snow" im Negativprompt gegen die verschneiten Riesentannen. Variante 2 ist die lockere
    # Lichtung mit wenigen großen Tannen, vom Nutzer so ausgewählt.
    TileClass("wald", "Wald", [
        build_prompt("pine forest seen from directly above", "medium-sized fir trees close together"),
        build_prompt("dense pine forest seen from directly above", "medium-sized fir trees in little groups with grass between them"),
        build_prompt("sparse pine forest seen from directly above", "several medium-sized fir trees with grass between them"),
    ],
        negative="path, road, tree trunks, fallen logs, stone wall, paving stones, bare soil, tree stumps, hedges, "
                 "maze, tiny trees, snow"),
    # 08.12.: goldene Reihen mit schmalen Grasstreifen wie Weizen und Stoppelfeld. Grüne Saat und Pflugfeld sind raus
    # (Lindgrün, Gitter aus grünen Linien). "neon green, lime green" im Negativprompt nahm dem Feld auch die
    # Grasstreifen, deshalb wieder raus. Dafür "bricks, fabric" gegen Ziegel- und Stoffmuster.
    TileClass("feld", "Feld", [
        build_prompt("farmland soil with soft curved furrows", "a few patches of golden wheat"),
        build_prompt("harvested wheat field seen from directly above", "short pale stubble in long soft rows"),
        build_prompt("golden wheat field seen from directly above", "long straight rows of ripe wheat with narrow strips of grass between them"),
        build_prompt("barley field seen from directly above", "long straight rows of pale golden barley with narrow strips of grass between them"),
    ],
        negative="red flowers, large plants, bricks, fabric, stone tiles, walls, pipes, water, "
                 "grid, checkerboard, frame, border"),
    # 08.12.: keine Wege ums Haus, die Wegbegriffe stehen deshalb vorn im Negativprompt.
    TileClass("haus", "Haus", [
        build_prompt("open grass meadow", f"a small cottage with a thatched roof and wooden walls, {_ISOLATED}"),
        build_prompt("open grass meadow", f"a single stone house with a red tiled roof and a chimney, {_ISOLATED}"),
        build_prompt("open grass meadow with tiny white flowers", f"a small stone cottage with a red roof, {_ISOLATED}"),
        build_prompt("open grass meadow with small bushes and stones", f"a wooden house with a shingle roof, {_ISOLATED}"),
    ],
        negative="path, dirt path, footpath, road, fence, wall, fenced yard, frame, border, grid, "
                 "village, multiple houses"),
]


def build_pipeline() -> StableDiffusionXLPipeline:
    pipe = StableDiffusionXLPipeline.from_single_file(
        CHECKPOINT_PATH,
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(LORA_PATH)
    pipe.fuse_lora(lora_scale=LORA_SCALE)
    pipe.to("cuda")
    # Spart VRAM beim Dekodieren. Seit diffusers 0.4x sitzt die Funktion am VAE,
    # pipe.enable_vae_slicing() gibt es nicht mehr.
    pipe.vae.enable_slicing()
    return pipe


def encode_prompts(pipe: StableDiffusionXLPipeline, classes: list[TileClass]) -> dict:
    """Alle Prompts der Klassen einmal übersetzen, für generate_image(..., embeds=...).

    Mit derselben Funktion und denselben Argumenten, die pipe() selbst bei jedem Bild aufruft (encode_prompt,
    CFG an, ein Bild je Prompt, kein clip_skip), auf der GPU. Danach braucht ein Lauf die Text-Encoder nicht
    mehr, siehe slim_down.
    """
    embeds = {}
    with torch.no_grad():
        for tile_class in classes:
            negative = tile_class.negative_prompt()
            for prompt in tile_class.prompts:
                pe, npe, ppe, nppe = pipe.encode_prompt(prompt=prompt, device=pipe.device, num_images_per_prompt=1,
                                                       do_classifier_free_guidance=True, negative_prompt=negative)
                embeds[(prompt, negative)] = {"prompt_embeds": pe, "negative_prompt_embeds": npe,
                                              "pooled_prompt_embeds": ppe, "negative_pooled_prompt_embeds": nppe}
    return embeds


def slim_down(pipe: StableDiffusionXLPipeline) -> None:
    """Grafikspeicher für den VAE frei machen, nach encode_prompts.

    Beim Umwandeln ins Bild schaltet diffusers den VAE auf fp32 (force_upcast). Im vollen Lauf am 08.12.2026
    stieg der Grafikspeicher dabei von 8,2 auf 15,1 GB, und 1,7 bis 1,9 GB wurden in den Arbeitsspeicher
    ausgelagert. Hier gehen raus: die beiden Text-Encoder (etwa 1,6 GB, auf die CPU) und die LoRA-Zusatzschichten
    (etwa 0,2 GB). Die eingeschmolzenen LoRA-Gewichte bleiben im UNet.
    """
    pipe.unload_lora_weights()
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    torch.cuda.empty_cache()


def set_seamless(pipe: StableDiffusionXLPipeline, enabled: bool) -> None:
    """Nahtlos-Modus: zirkuläres statt Null-Padding in allen Faltungen von UNet und VAE.

    Das Bild wird dadurch nahtlos kachelbar, was rechts hinausläuft, kommt links wieder herein.
    Ein Rahmen am Bildrand ergibt dann keinen Sinn mehr, das Gelände läuft über den Rand weiter.
    Lässt sich jederzeit umschalten, ohne die Pipeline neu zu laden.
    """
    mode = "circular" if enabled else "zeros"
    for model in (pipe.unet, pipe.vae):
        for module in model.modules():
            if isinstance(module, torch.nn.Conv2d):
                module.padding_mode = mode


def center_on_subject(image: Image.Image) -> Image.Image:
    """Verschiebt ein NAHTLOSES Bild zyklisch, sodass das auffälligste Motiv (z.B. das Haus) mittig liegt.

    Motiv = die 10 % der Pixel, die am stärksten von der mittleren Bildfarbe (meist Gras) abweichen.
    Dessen Mitte wird als Kreismittelwert bestimmt, weil das Bild links/rechts und oben/unten
    ineinander übergeht. Bei nahtlosen Bildern entsteht durch das Verschieben keine Kante.
    """
    a = np.asarray(image.convert("RGB"))
    diff = np.linalg.norm(a.astype(np.float32) - np.median(a.reshape(-1, 3), axis=0), axis=2)
    weight = np.where(diff >= np.percentile(diff, 90), diff, 0.0)

    def circular_center(profile: np.ndarray) -> float:
        n = len(profile)
        angles = 2 * np.pi * np.arange(n) / n
        return (np.angle((profile * np.exp(1j * angles)).sum()) % (2 * np.pi)) * n / (2 * np.pi)

    h, w = weight.shape
    cy, cx = circular_center(weight.sum(axis=1)), circular_center(weight.sum(axis=0))
    return Image.fromarray(np.roll(a, (round(h / 2 - cy), round(w / 2 - cx)), axis=(0, 1)))


def image_name(tile_class: TileClass, seed: int) -> str:
    return f"{tile_class.name}_{seed:05d}.png"


def generate_image(pipe: StableDiffusionXLPipeline, tile_class: TileClass, seed: int,
                   embeds: dict | None = None) -> Image.Image:
    """Ein Bild für eine Klasse und einen Seed. Dieselbe Funktion für Notebook, Skript und full_run.py.

    embeds: vorab übersetzte Prompts aus encode_prompts (full_run.py). Ohne übersetzt pipe() selbst.
    """
    seamless = tile_class.name in SEAMLESS_CLASSES
    set_seamless(pipe, seamless)
    prompt = random.Random(seed).choice(tile_class.prompts)
    negative = tile_class.negative_prompt()
    texts = {"prompt": prompt, "negative_prompt": negative} if embeds is None else embeds[(prompt, negative)]
    device = getattr(getattr(pipe, "device", None), "type", "cuda")   # "cuda" im echten Lauf
    generator = torch.Generator(device=device).manual_seed(seed)

    image = pipe(
        **texts,
        width=RESOLUTION,
        height=RESOLUTION,
        num_inference_steps=STEPS,
        guidance_scale=CFG_SCALE,
        generator=generator,
    ).images[0]
    if seamless and tile_class.name in CENTER_CLASSES:
        image = center_on_subject(image)
    return image


def generate_for_class(pipe: StableDiffusionXLPipeline, tile_class: TileClass,
                        num_images: int, seed_start: int, out_dir: Path) -> None:
    class_dir = out_dir / tile_class.name
    class_dir.mkdir(parents=True, exist_ok=True)

    for i in range(num_images):
        seed = seed_start + i
        image = generate_image(pipe, tile_class, seed)
        out_path = class_dir / image_name(tile_class, seed)
        image.save(out_path)
        print(f"[{tile_class.name}] {i + 1}/{num_images} -> {out_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", nargs="*", default=None,
                         help="Nur diese Klassennamen generieren (z.B. wald haus). "
                              "Standard: alle.")
    parser.add_argument("--num-per-class", type=int, default=NUM_IMAGES_PER_CLASS)
    parser.add_argument("--seed-start", type=int, default=SEED_START)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    selected = CLASSES
    if args.classes:
        wanted = set(args.classes)
        selected = [c for c in CLASSES if c.name in wanted]
        if not selected:
            raise SystemExit(f"Keine passende Klasse gefunden unter: {[c.name for c in CLASSES]}")

    pipe = build_pipeline()

    seed_cursor = args.seed_start
    for tile_class in selected:
        generate_for_class(pipe, tile_class, args.num_per_class, seed_cursor, args.out)
        seed_cursor += args.num_per_class + 1000  # Seed-Bereiche pro Klasse trennen


if __name__ == "__main__":
    main()
