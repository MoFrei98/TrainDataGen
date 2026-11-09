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

# Das fertige Sprite hat 64x64 px, ein Sprite-Pixel entspricht 16x16 px des Rohbilds.
# Details müssen also groß genug sein, um ein paar Sprite-Pixel zu füllen, und alles
# Wichtige gehört in die Mitte: Die Wabe schneidet links, rechts und an den Ecken ab.
# Lichtstimmung neutral halten: Juggernaut XL macht aus "sunlight" oder "shadows" sonst dunkle
# Bilder mit Lichtstrahlen. Pflanzen im Feld nicht als "weeds" beschreiben, das LoRA setzt sie
# sonst als rechteckige Rasenstücke ins Feld. Keine Mohnblumen im Feld, das LoRA übertreibt sie.
# Gemeinsamer Negativprompt für alle Klassen. Was nur eine Klasse betrifft (z.B. "path" beim Wald,
# das bei Häusern stören würde), steht im Negativteil der Klasse. Zusammen höchstens 77 Tokens.
NEGATIVE_PROMPT = (
    "blurry, smooth shading, photo, photorealistic, 3d render, isometric, "
    "watermark, low quality, character, person, cartoon, flat colors, "
    "dramatic lighting, light rays, dark"
)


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
CLASSES: list[TileClass] = [
    TileClass("wiese", "Wiese", [
        "sometile, top-down rpg terrain, seamless, lush grass meadow continuing past the edges, small clusters of wildflowers, clover patches, a few small stones",
        "sometile, top-down rpg terrain, seamless, short green grass with darker tufts and small daisies, natural light",
        "sometile, top-down rpg terrain, seamless, meadow with tall grass patches and a few red poppies, soft shadows",
        "sometile, top-down rpg terrain, seamless, grassy meadow with worn grass patches and scattered pebbles",
    ],
        negative="frame, border, stones along the edge, grid, checkerboard, square plots"),
    TileClass("wald", "Wald", [
        "sometile, top-down rpg terrain, seamless, natural forest, two large oak trees with round leafy crowns, moss and fallen leaves on the ground",
        "sometile, top-down rpg terrain, seamless, natural forest, several deciduous trees with overlapping irregular crowns, undergrowth and ferns",
        "sometile, top-down rpg terrain, seamless, natural forest, one big old oak tree, bushes and moss around it, leaf litter",
        "sometile, top-down rpg terrain, seamless, natural mixed forest, birch and oak crowns seen from above, organic shapes, forest floor",
    ],
        negative="path, trail, road, fallen log, tree stumps, blocky shapes, square hedges, maze, minecraft, terraria"),
    TileClass("feld", "Feld", [
        "sometile, top-down rpg terrain, seamless, farmland with soft curved furrows and young green crop plants growing in them",
        "sometile, top-down rpg terrain, seamless, golden wheat field seen from high above, rows of wheat plants",
        "sometile, top-down rpg terrain, seamless, vegetable field with leafy cabbages and carrot greens in gently curved rows, dark soil",
        "sometile, top-down rpg terrain, seamless, harvested field with short stubble rows and a few scattered hay bales",
    ],
        negative="poppies, red flowers, red dots, grid, checkerboard, square plots, frame, border"),
    TileClass("haus", "Haus", [
        "sometile, top-down rpg terrain, seamless, one small cottage, thatched roof, wooden walls, door and window, surrounded by open meadow",
        "sometile, top-down rpg terrain, seamless, single stone house, red tiled roof, chimney, a few flowers in the surrounding grass",
        "sometile, top-down rpg terrain, seamless, one wooden house, shingle roof, stacked firewood beside it, open meadow",
        "sometile, top-down rpg terrain, seamless, small half-timbered house, slate roof, flower boxes, open grass",
    ],
        negative="fence, wall, fenced yard, enclosure, property border, square plot, frame, border, grid"),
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


def generate_image(pipe: StableDiffusionXLPipeline, tile_class: TileClass, seed: int) -> Image.Image:
    """Ein Bild für eine Klasse und einen Seed. Dieselbe Funktion für Notebook, Skript und full_run.py."""
    seamless = tile_class.name in SEAMLESS_CLASSES
    set_seamless(pipe, seamless)
    prompt = random.Random(seed).choice(tile_class.prompts)
    device = getattr(getattr(pipe, "device", None), "type", "cuda")   # "cuda" im echten Lauf
    generator = torch.Generator(device=device).manual_seed(seed)

    image = pipe(
        prompt=prompt,
        negative_prompt=tile_class.negative_prompt(),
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
