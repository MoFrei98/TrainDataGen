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

import torch
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler


# ---------------------------------------------------------------------------
# Konfiguration – hier anpassen
# ---------------------------------------------------------------------------

CHECKPOINT_PATH = "models/juggernautXL.safetensors"   # lokaler Pfad, .safetensors
LORA_PATH = "models/SomeTile_Tile-set.safetensors"    # lokaler Pfad, .safetensors
LORA_TRIGGER_WORD = "sometile"
LORA_SCALE = 0.85  # 0.7-0.9 laut Modellkarte; 1.0 ist oft zu stark/eintönig

OUTPUT_DIR = Path("dataset_raw")

RESOLUTION = 1024      # von der LoRA-Karte empfohlen
STEPS = 30             # Modellkarte empfiehlt 25-40
CFG_SCALE = 5.5        # Modellkarte empfiehlt 3-7

NUM_IMAGES_PER_CLASS = 220   # etwas Puffer über dem Zielwert 150-300,
                             # da beim Kuratieren erfahrungsgemäß 15-30% rausfallen
SEED_START = 1000           # fortlaufende Seeds -> reproduzierbar, pro Bild += 1

NEGATIVE_PROMPT = (
    "blurry, smooth shading, anti-aliased, soft gradient, photo, photorealistic, "
    "3d render, isometric, text, watermark, signature, low quality, jpeg artifacts, "
    "character, creature, person, UI, border, frame"
)


@dataclass
class TileClass:
    name: str                 # interner Klassenname (Ordnername), z.B. "wald"
    label_de: str              # für Logging / spätere Captions
    prompts: list[str] = field(default_factory=list)


# Mehrere Prompt-Varianten pro Klasse sorgen für Variation innerhalb der
# Kategorie (unterschiedliche Sub-Motive), während der Trigger-Word + die
# gemeinsamen Stil-Tags für Konsistenz über alle Klassen hinweg sorgen.
CLASSES: list[TileClass] = [
    TileClass("wald", "Wald", [
        "sometile, top-down rpg tile, dense forest tile, pine trees, game asset, seamless",
        "sometile, top-down rpg tile, forest edge tile with bushes and undergrowth, game asset",
        "sometile, top-down rpg tile, mixed forest floor tile, fallen leaves, game asset",
        "sometile, top-down rpg tile, dark forest tile, thick tree canopy, game asset",
    ]),
    TileClass("dorf", "Dorf", [
        "sometile, top-down rpg tile, village path tile, cobblestone, game asset",
        "sometile, top-down rpg tile, village square tile, dirt ground with fences, game asset",
        "sometile, top-down rpg tile, rural settlement ground tile, wooden fence, game asset",
        "sometile, top-down rpg tile, village garden plot tile, game asset",
    ]),
    TileClass("wasser", "Wasser", [
        "sometile, top-down rpg tile, calm water tile, pond surface, game asset",
        "sometile, top-down rpg tile, river water tile, gentle waves, game asset",
        "sometile, top-down rpg tile, shallow water tile with pebbles, game asset",
        "sometile, top-down rpg tile, lake water tile, reflections, game asset",
    ]),
    TileClass("wiese", "Wiese", [
        "sometile, top-down rpg tile, grass meadow tile, wildflowers, game asset",
        "sometile, top-down rpg tile, short grass tile, game asset",
        "sometile, top-down rpg tile, meadow tile with clover, game asset",
        "sometile, top-down rpg tile, grassy hill tile, game asset",
    ]),
    TileClass("feld", "Feld", [
        "sometile, top-down rpg tile, farmland tile, plowed soil rows, game asset",
        "sometile, top-down rpg tile, wheat field tile, game asset",
        "sometile, top-down rpg tile, crop field tile, vegetable rows, game asset",
        "sometile, top-down rpg tile, harvested field tile, game asset",
    ]),
    TileClass("haus", "Haus", [
        "sometile, top-down rpg tile, small house roof tile, thatched roof, game asset",
        "sometile, top-down rpg tile, cottage rooftop tile, wooden walls, game asset",
        "sometile, top-down rpg tile, stone house tile, rpgm style, game asset",
        "sometile, top-down rpg tile, farmhouse tile, chimney, game asset",
    ]),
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
    pipe.enable_vae_slicing()
    return pipe


def generate_for_class(pipe: StableDiffusionXLPipeline, tile_class: TileClass,
                        num_images: int, seed_start: int, out_dir: Path) -> None:
    class_dir = out_dir / tile_class.name
    class_dir.mkdir(parents=True, exist_ok=True)

    for i in range(num_images):
        seed = seed_start + i
        prompt = random.Random(seed).choice(tile_class.prompts)
        generator = torch.Generator(device="cuda").manual_seed(seed)

        image = pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            width=RESOLUTION,
            height=RESOLUTION,
            num_inference_steps=STEPS,
            guidance_scale=CFG_SCALE,
            generator=generator,
        ).images[0]

        out_path = class_dir / f"{tile_class.name}_{seed:05d}.png"
        image.save(out_path)
        print(f"[{tile_class.name}] {i + 1}/{num_images} -> {out_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", nargs="*", default=None,
                         help="Nur diese Klassennamen generieren (z.B. wald wasser). "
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
