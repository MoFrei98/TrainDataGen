"""
prompt_preview.py
-----------------
Probelauf für Prompts, bevor der volle Lauf (full_run.py) startet: Jede Prompt-Variante einer Klasse
wird mit ein paar festen Seeds erzeugt. Alle Einstellungen (Prompts, Modell, CFG, Schritte,
Negativprompt, Nahtlos-Modus) kommen aus der Parameterzelle des Notebooks wie bei full_run.py. Der
Rohordner bleibt unberührt, und das Skript zählt die CLIP-Tokens jedes Prompts (über 77 schneidet SDXL ab).

Wer Varianten ausprobieren will, ohne das Notebook zu ändern, gibt sie als JSON mit, je Klasse eine
Liste von [Boden, Akzent] und optional eigene Negativbegriffe. Die Prompts baut dann build_prompt aus
dem Notebook, also mit denselben Licht-, Farb- und Stil-Ankern:

    {"wald": {"variants": [["dense forest canopy seen from directly above", "many round tree crowns"]],
              "negative": "path, road, ..."}}

Aufruf im Projektordner (vorher den Notebook-Kernel beenden, sonst ist der Grafikspeicher belegt):
    .venv\\Scripts\\python.exe pipeline\\prompt_preview.py --classes wald feld
    .venv\\Scripts\\python.exe pipeline\\prompt_preview.py --seeds 2                       alle Klassen
    .venv\\Scripts\\python.exe pipeline\\prompt_preview.py --candidates kandidaten.json --name wald_test

Ergebnis unter <WORK_DIR>/preview/<Zeit>_<Name>/: Rohbilder je Klasse, params.json und je Klasse ein
Bogen vorschau_<klasse>.png. Jede Zeile ist eine Variante, links die Rohbilder, rechts je ein
Viertel als 64-px-Wabe (so grob, wie es im Spiel landet).
"""

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from full_run import git_commit, gpu_memory_gb, load_notebook_params, package_versions, MIN_FREE_VRAM_GB  # noqa: E402

PREVIEW_SEED = 90000      # eigener Seed-Bereich, kollidiert nicht mit dem Datensatz (1000 bis ~8000)
MAX_TOKENS = 77           # CLIP schneidet danach ab


def token_count(tokenizer, text: str) -> int:
    return len(tokenizer(text).input_ids)          # mit Start- und Endtoken, wie CLIP zählt


def ground_and_accent(build_prompt, prompt: str) -> str:
    """Nur Boden und Akzent eines Prompts, egal wo build_prompt Stil, Licht und Farben einsetzt."""
    parts = build_prompt("\x00ground", "\x00accent").split(", ")
    head, tail = parts.index("\x00ground"), len(parts) - parts.index("\x00accent") - 1
    words = prompt.split(", ")
    return ", ".join(words[head:len(words) - tail])


def sheet(rows, thumb_raw=192, thumb_hex=128):
    """Je Variante eine Zeile: Rohbilder verkleinert, daneben das linke obere Viertel als 64-px-Wabe."""
    from PIL import Image, ImageDraw
    from postprocess_tiles import apply_hex

    cols = max(len(images) for _, images in rows)
    label_h, gap = 16, 4
    width = cols * (thumb_raw + gap) + cols * (thumb_hex + gap) + 2 * gap
    out = Image.new("RGB", (width, len(rows) * (thumb_raw + label_h + gap)), (30, 30, 30))
    draw = ImageDraw.Draw(out)
    y = 0
    for text, images in rows:
        draw.text((gap, y + 2), text[:150], fill=(240, 240, 240))
        for i, img in enumerate(images):
            out.paste(img.resize((thumb_raw, thumb_raw), Image.BOX), (gap + i * (thumb_raw + gap), y + label_h))
            quarter = img.crop((0, 0, img.width // 2, img.height // 2))
            sprite = apply_hex(quarter.resize((64, 64), Image.BOX), (30, 30, 30)).convert("RGB")
            x = gap + cols * (thumb_raw + gap) + i * (thumb_hex + gap)
            out.paste(sprite.resize((thumb_hex, thumb_hex), Image.NEAREST), (x, y + label_h + (thumb_raw - thumb_hex) // 2))
        y += thumb_raw + label_h + gap
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", nargs="+", default=None, help="nur diese Klassen, Standard alle aus CLASS_PROMPTS")
    ap.add_argument("--candidates", type=Path, default=None,
                    help="JSON mit eigenen Varianten je Klasse statt der Prompts aus dem Notebook")
    ap.add_argument("--seeds", type=int, default=3, help="Bilder je Variante (Seeds ab 90000)")
    ap.add_argument("--name", default="prompts", help="Zusatz im Ordnernamen")
    ap.add_argument("--notebook", type=Path, default=PROJECT_DIR / "workflow.ipynb")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    p = load_notebook_params(args.notebook)
    work_dir = Path(p["WORK_DIR"])
    if Path(p["HF_HOME"]).drive.upper() == "C:" or work_dir.drive.upper() == "C:":
        raise SystemExit("WORK_DIR und HF_HOME gehören auf F:, nicht auf C:.")
    os.environ["HF_HOME"] = str(p["HF_HOME"])
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if args.candidates:
        candidates = json.loads(args.candidates.read_text(encoding="utf-8"))
        specs = {name: ([p["build_prompt"](ground, accent) for ground, accent in spec["variants"]],
                        spec.get("negative", p["CLASS_NEGATIVE"].get(name, "")),
                        [", ".join(v) for v in spec["variants"]])
                 for name, spec in candidates.items()}
    else:
        specs = {name: (list(prompts), p["CLASS_NEGATIVE"].get(name, ""), [None] * len(prompts))
                 for name, prompts in p["CLASS_PROMPTS"].items()}
    if args.classes:
        unknown = set(args.classes) - set(specs)
        if unknown:
            raise SystemExit(f"Unbekannte Klasse(n) {sorted(unknown)}, verfügbar: {list(specs)}")
        specs = {name: spec for name, spec in specs.items() if name in args.classes}

    import generate_tiles as gt
    gt.CHECKPOINT_PATH, gt.LORA_PATH = p["CHECKPOINT_PATH"], p["LORA_PATH"]
    gt.LORA_SCALE, gt.RESOLUTION, gt.STEPS, gt.CFG_SCALE = p["LORA_SCALE"], p["RESOLUTION"], p["STEPS"], p["CFG_SCALE"]
    gt.NEGATIVE_PROMPT = p["NEGATIVE_PROMPT"]
    gt.SEAMLESS_CLASSES, gt.CENTER_CLASSES = list(p["SEAMLESS_CLASSES"]), list(p["CENTER_CLASSES"])

    classes = {name: gt.TileClass(name, name.capitalize(), prompts, negative)
               for name, (prompts, negative, _) in specs.items()}

    memory = gpu_memory_gb()
    if memory and memory[1] - memory[0] < MIN_FREE_VRAM_GB:
        raise SystemExit(f"Nur {memory[1] - memory[0]:.1f} GB Grafikspeicher frei, gebraucht etwa {MIN_FREE_VRAM_GB} GB. "
                         f"Läuft noch der Notebook-Kernel?")

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = work_dir / "preview" / f"{stamp}_{args.name}"
    run_dir.mkdir(parents=True)
    print(f"Lade SDXL ({Path(gt.CHECKPOINT_PATH).name}) ...")
    pipe = gt.build_pipeline()

    problems = []
    for name, cls in classes.items():
        negative = cls.negative_prompt()
        n_neg = token_count(pipe.tokenizer, negative)
        print(f"[{name}] Negativprompt {n_neg} Tokens")
        if n_neg > MAX_TOKENS:
            problems.append(f"{name}: Negativprompt hat {n_neg} Tokens, über {MAX_TOKENS} fällt weg")
        for v, prompt in enumerate(cls.prompts):
            n = token_count(pipe.tokenizer, prompt)
            print(f"[{name}] Variante {v}: {n} Tokens")
            if n > MAX_TOKENS:
                problems.append(f"{name} Variante {v}: {n} Tokens, der Stil-Anker am Ende fällt weg")
    for line in problems:
        print("WARNUNG", line)

    log = {"tool": "prompt_preview.py", "start": datetime.datetime.now().isoformat(timespec="seconds"),
           "git_commit": git_commit(), "checkpoint": gt.CHECKPOINT_PATH, "lora": gt.LORA_PATH,
           "lora_scale": gt.LORA_SCALE, "resolution": gt.RESOLUTION, "steps": gt.STEPS, "cfg_scale": gt.CFG_SCALE,
           "negative_prompt": gt.NEGATIVE_PROMPT, "seamless_classes": gt.SEAMLESS_CLASSES,
           "center_classes": gt.CENTER_CLASSES, "seed_start": PREVIEW_SEED, "seeds_per_variant": args.seeds,
           "source": str(args.candidates) if args.candidates else f"{args.notebook.name}, CLASS_PROMPTS",
           "classes": {n: {"prompts": c.prompts, "class_negative": c.negative} for n, c in classes.items()},
           "token_warnings": problems, "versions": package_versions()}
    (run_dir / "params.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")

    start = time.time()
    total = sum(len(c.prompts) for c in classes.values()) * args.seeds
    done = 0
    for name, cls in classes.items():
        (run_dir / name).mkdir()
        rows = []
        for v, prompt in enumerate(cls.prompts):
            single = gt.TileClass(name, cls.label_de, [prompt], cls.negative)   # genau diese Variante
            images = []
            for k in range(args.seeds):
                seed = PREVIEW_SEED + 100 * v + k
                image = gt.generate_image(pipe, single, seed)
                image.save(run_dir / name / f"{name}_v{v}_{seed}.png")
                images.append(image)
                done += 1
                print(f"[{name}] Variante {v}, Seed {seed} ({done}/{total}, {time.time() - start:.0f} s)")
            short = specs[name][2][v] or ground_and_accent(p["build_prompt"], prompt)
            rows.append((f"{name} {v}: {short}", images))
        sheet(rows).save(run_dir / f"vorschau_{name}.png")
    print(f"Fertig in {time.time() - start:.0f} s: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
