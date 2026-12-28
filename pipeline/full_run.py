"""
full_run.py
-----------
Der volle Lauf (Abschnitt 2b des Notebooks) als Skript für die Kommandozeile, pausier- und fortsetzbar.

Die Einstellungen kommen aus der Parameterzelle von workflow.ipynb (Abschnitt 0), also genau die, die
im Probelauf getestet wurden. Ausgabe wie im Notebook: <WORK_DIR>/dataset_raw/<klasse>/*.png und je
Start ein Protokoll generation_params_<Zeit>.json.

Aufruf im Projektordner (vorher den Notebook-Kernel beenden, sonst ist der Grafikspeicher belegt):
    .venv\\Scripts\\python.exe pipeline\\full_run.py --dry-run      nur den Plan zeigen: Seeds, schon fertig, Restzeit
    .venv\\Scripts\\python.exe pipeline\\full_run.py                starten oder fortsetzen
    .venv\\Scripts\\python.exe pipeline\\full_run.py --only wald    nur bestimmte Klassen (die Seeds bleiben gleich)
    .venv\\Scripts\\python.exe pipeline\\full_run.py --only wald --count 50
                                                        nur die ersten 50 Wald-Bilder (dieselben Seeds wie im
                                                        vollen Lauf, vorhandene zählen mit)

Pausieren:   Datei PAUSE im Datenordner anlegen (z.B. F:\\ML\\train_data_gen\\PAUSE). Das Skript hält nach
             dem aktuellen Bild an, das Modell bleibt geladen. Datei löschen, dann geht es weiter.
Beenden:     Strg+C. Das angefangene Bild wird verworfen, alle fertigen bleiben.
Fortsetzen:  Einfach wieder starten. Jedes Bild, das schon da ist (auch in _rejected/), wird
             übersprungen. Dank fester Seeds kommt derselbe Datensatz heraus wie ohne Unterbrechung.
             Nach einem Lauf mit --count geht ein größeres --count (oder keins) bei denselben Seeds weiter.

Eine Klasse mit neuen Prompts erzeugen: Prompts im Notebook ändern, die alten Bilder der Klasse wegräumen
(z.B. dataset_raw\\wald nach _archiv\\), dann --only wald. Prompts prüft der Mischschutz je Klasse, die
übrigen Einstellungen für den ganzen Rohordner.
"""

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

DEFAULT_SECONDS_PER_IMAGE = 7.5   # gemessen am 09.11.2026 auf der RTX 5070 Ti (1024 px, 30 Schritte)
MIN_FREE_VRAM_GB = 10
# Diese Einstellungen müssen zwischen allen Läufen in einem dataset_raw gleich sein
COMPARE_KEYS = ("checkpoint", "lora", "lora_scale", "resolution", "steps", "cfg_scale", "negative_prompt",
                "seamless_classes", "center_classes", "num_images_per_class", "seed_start")


def load_notebook_params(nb_path: Path) -> dict:
    """Führt die Parameterzelle (Abschnitt 0) des Notebooks aus und gibt ihre Variablen zurück."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code" and "CLASS_PROMPTS = {" in "".join(c["source"])]
    if len(cells) != 1:
        raise SystemExit(f"Parameterzelle in {nb_path} nicht eindeutig gefunden.")
    params: dict = {}
    exec(compile("".join(cells[0]["source"]), f"{nb_path.name}, Parameterzelle", "exec"), params)
    return params


def fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d} h" if seconds >= 3600 else f"{seconds // 60}:{seconds % 60:02d} min"


def package_versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in ["torch", "diffusers", "transformers", "peft", "accelerate", "safetensors", "Pillow", "numpy"]:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_DIR,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def gpu_memory_gb() -> tuple[float, float] | None:
    """(belegt, gesamt) in GB laut nvidia-smi, über alle Prozesse.

    torch.cuda.mem_get_info taugt dafür unter Windows nicht: Im WDDM-Treibermodell meldet es pro
    Prozess fast den ganzen Speicher als frei, auch wenn z.B. der Notebook-Kernel 15,9 GB belegt
    (gemessen am 09.11.2026: torch 14,3 GB frei, nvidia-smi 90 MB frei).
    """
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, timeout=30).stdout
        used, total = (float(x) / 1024 for x in out.splitlines()[0].split(","))
        return used, total
    except Exception:
        return None


def free_gpu_cache() -> None:
    """Den von PyTorch zurückgehaltenen, freien Grafikspeicher nach jedem Bild zurückgeben.

    diffusers schaltet den VAE bei jedem Bild für die Umwandlung auf fp32 und danach zurück auf fp16
    (force_upcast, sonst drohen schwarze Bilder). Die großen fp32-Blöcke wechseln sich mit den fp16-Blöcken
    des UNet ab, der Speichervorrat von PyTorch zerstückelt und wächst. Im vollen Lauf am 08.12.2026 waren
    nach gut 600 Bildern 15,4 GB belegt und 1,4 GB in den Arbeitsspeicher ausgelagert (der Windows-Treiber
    lagert aus, statt abzubrechen), ein Bild brauchte 19 statt 7,4 s. Ändert die Bilder nicht.
    """
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(argv=None, pipe=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--notebook", type=Path, default=PROJECT_DIR / "workflow.ipynb",
                    help="Notebook, aus dessen Parameterzelle die Einstellungen kommen")
    ap.add_argument("--work-dir", type=Path, default=None, help="anderer Datenordner als WORK_DIR im Notebook")
    ap.add_argument("--only", nargs="+", default=None, help="nur diese Klassen erzeugen, Seeds bleiben gleich")
    ap.add_argument("--count", type=int, default=None, metavar="N",
                    help="nur die ersten N Bilder je Klasse (dieselben Seeds wie im vollen Lauf, vorhandene zählen "
                         "mit). Standard: NUM_IMAGES_PER_CLASS aus dem Notebook")
    ap.add_argument("--dry-run", action="store_true", help="nur den Plan zeigen, nichts erzeugen")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    # --- Einstellungen aus dem Notebook ------------------------------------------------
    p = load_notebook_params(args.notebook)
    work_dir = Path(args.work_dir or p["WORK_DIR"])
    for label, path in [("WORK_DIR", work_dir), ("HF_HOME", p.get("HF_HOME"))]:
        if not path or Path(path).drive.upper() == "C:":
            raise SystemExit(f"{label} liegt auf C: ({path}). Daten und Caches gehören auf F:.")
    os.environ["HF_HOME"] = str(p["HF_HOME"])            # vor dem Import von diffusers
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    import generate_tiles as gt

    def project_path(x) -> str:
        x = Path(x)
        return str(x if x.is_absolute() else PROJECT_DIR / x)

    gt.CHECKPOINT_PATH, gt.LORA_PATH = project_path(p["CHECKPOINT_PATH"]), project_path(p["LORA_PATH"])
    gt.LORA_SCALE, gt.RESOLUTION, gt.STEPS, gt.CFG_SCALE = p["LORA_SCALE"], p["RESOLUTION"], p["STEPS"], p["CFG_SCALE"]
    gt.NEGATIVE_PROMPT = p["NEGATIVE_PROMPT"]
    gt.SEAMLESS_CLASSES, gt.CENTER_CLASSES = list(p["SEAMLESS_CLASSES"]), list(p["CENTER_CLASSES"])
    gt.CLASSES = [gt.TileClass(n, n.capitalize(), list(pr), p["CLASS_NEGATIVE"].get(n, ""))
                  for n, pr in p["CLASS_PROMPTS"].items()]
    by_name = {c.name: c for c in gt.CLASSES}

    # Seed-Bereiche wie im Notebook: Reihenfolge aus CLASS_PROMPTS, Auswahl aus SELECTED_CLASSES
    selected = p["SELECTED_CLASSES"]
    classes = [n for n in p["CLASS_PROMPTS"] if selected is None or n in selected]
    n_per_class, ranges, cursor = p["NUM_IMAGES_PER_CLASS"], {}, p["SEED_START"]
    for name in classes:
        ranges[name] = [cursor, cursor + n_per_class - 1]
        cursor += n_per_class + 1000
    now_classes = [n for n in classes if not args.only or n in args.only]
    if args.only and set(args.only) - set(classes):
        raise SystemExit(f"Unbekannte Klasse(n) {sorted(set(args.only) - set(classes))}, verfügbar: {classes}")
    if args.count is not None and not 1 <= args.count <= n_per_class:
        raise SystemExit(f"--count muss zwischen 1 und {n_per_class} liegen (NUM_IMAGES_PER_CLASS im Notebook). "
                         f"Mehr Bilder je Klasse gehen nur über NUM_IMAGES_PER_CLASS, das verschiebt aber die Seeds.")
    target = args.count or n_per_class                      # Bilder je Klasse in diesem Lauf: die ersten Seeds

    raw_dir = work_dir / "dataset_raw"
    pause_file = work_dir / "PAUSE"
    run_log = {
        "tool": "full_run.py",
        "start": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "checkpoint": gt.CHECKPOINT_PATH, "lora": gt.LORA_PATH, "lora_scale": gt.LORA_SCALE,
        "scheduler": None, "resolution": gt.RESOLUTION, "steps": gt.STEPS, "cfg_scale": gt.CFG_SCALE,
        "negative_prompt": gt.NEGATIVE_PROMPT,
        "seamless_classes": gt.SEAMLESS_CLASSES, "center_classes": gt.CENTER_CLASSES,
        "class_negative": {n: by_name[n].negative for n in classes},
        "num_images_per_class": n_per_class, "seed_start": p["SEED_START"], "seed_ranges": ranges,
        "only": now_classes, "count": target,
        "prompts": {n: by_name[n].prompts for n in classes},
        "versions": package_versions(), "status": "läuft", "classes": {},
    }

    # --- Schutz: nichts mit Bildern aus anderen Einstellungen mischen -------------------
    existing = {}
    for name in classes:
        d = raw_dir / name
        for stale in d.glob("*.png.part") if d.exists() else []:
            stale.unlink()                                  # Rest eines abgebrochenen Speicherns
        existing[name] = {f.name for f in d.glob("*.png")} | {f.name for f in (d / "_rejected").glob("*.png")}
    if any(existing.values()):
        old_logs = [(path, json.loads(path.read_text(encoding="utf-8")))
                    for path in sorted(raw_dir.glob("generation_params_*.json"))]   # Zeitstempel im Namen: alt -> neu
        # Modell, Auflösung, CFG usw. gelten für den ganzen Rohordner, alle Klassen sollen gleich entstehen
        for old_log, old in old_logs:
            changed = [k for k in COMPARE_KEYS if old.get(k) != run_log[k]]
            if changed:
                raise SystemExit(f"{raw_dir} enthält Bilder aus einem Lauf mit anderen Einstellungen "
                                 f"({', '.join(changed)}, siehe {old_log.name}). Die alten Bilder erst "
                                 f"wegräumen, z.B. nach {work_dir / '_archiv'}.")
        # Prompts gelten je Klasse. Geprüft wird nur, wo noch Bilder liegen, gegen den jüngsten Lauf, der Bilder
        # dieser Klasse erzeugt hat. So lässt sich eine Klasse mit neuen Prompts neu erzeugen, sobald ihre alten
        # Bilder weggeräumt sind, ohne die übrigen Klassen anzufassen. Protokolle ohne Zählung je Klasse (aus dem
        # Notebook) zählen nur, solange es keinen jüngeren Lauf mit Zählung gibt.
        for n in classes:
            if not existing[n]:
                continue
            producers = [(path, old) for path, old in old_logs
                         if (old.get("classes") or {}).get(n, {}).get("erzeugt", 0) > 0]
            for old_log, old in producers[-1:] or old_logs:
                changed = [f"{key}[{n}]" for key in ("prompts", "class_negative")
                           if n in old.get(key, {}) and old[key][n] != run_log[key][n]]
                if changed:
                    raise SystemExit(f"{raw_dir / n} enthält Bilder mit anderen Einstellungen ({', '.join(changed)}, "
                                     f"siehe {old_log.name}). Die alten {n}-Bilder erst wegräumen, z.B. nach "
                                     f"{work_dir / '_archiv'}.")

    # --- Plan ----------------------------------------------------------------------------
    todo = {n: [s for s in range(ranges[n][0], ranges[n][0] + target)
                if gt.image_name(by_name[n], s) not in existing[n]] for n in now_classes}
    total_todo = sum(len(v) for v in todo.values())
    print(f"Einstellungen aus {args.notebook.name}: CFG {gt.CFG_SCALE}, {gt.STEPS} Schritte, LoRA {gt.LORA_SCALE}, "
          f"{gt.RESOLUTION} px, nahtlos {gt.SEAMLESS_CLASSES}, zentriert {gt.CENTER_CLASSES}")
    print(f"Daten: {raw_dir}")
    if target < n_per_class:
        print(f"Nur die ersten {target} von {n_per_class} Bildern je Klasse (--count).")
    for n in classes:
        if n in todo:
            print(f"  {n:<6} Seeds {ranges[n][0]}-{ranges[n][0] + target - 1}: {target - len(todo[n]):>5} fertig, "
                  f"{len(todo[n]):>5} offen")
        else:
            print(f"  {n:<6} Seeds {ranges[n][0]}-{ranges[n][1]}: {len(existing[n]):>5} da  (diesmal nicht dabei)")
    print(f"Offen: {total_todo} Bilder, bei {DEFAULT_SECONDS_PER_IMAGE} s pro Bild etwa "
          f"{fmt_duration(total_todo * DEFAULT_SECONDS_PER_IMAGE)}")
    if args.dry_run or total_todo == 0:
        if total_todo == 0:
            print("Nichts zu tun, alle Bilder sind da.")
        return 0

    # --- Pipeline ------------------------------------------------------------------------
    if pipe is None:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("Keine CUDA-GPU gefunden (CPU-Version von torch?). Siehe docs/anleitung.md, Installation.")
        mem = gpu_memory_gb()
        if mem is None:
            print("WARNUNG: nvidia-smi nicht gefunden, freier Grafikspeicher ungeprüft.")
        elif mem[1] - mem[0] < MIN_FREE_VRAM_GB:
            raise SystemExit(f"Nur {mem[1] - mem[0]:.1f} von {mem[1]:.1f} GB Grafikspeicher frei (laut nvidia-smi). "
                             f"Läuft noch der Notebook-Kernel? Im Notebook Kernel -> Shut Down, dann neu starten.")
        else:
            print(f"Grafikspeicher: {mem[1] - mem[0]:.1f} von {mem[1]:.1f} GB frei")
        for path in (gt.CHECKPOINT_PATH, gt.LORA_PATH):
            if not Path(path).exists():
                raise SystemExit(f"Modell fehlt: {path}")
        print("Lade Pipeline ...")
        t0 = time.time()
        pipe = gt.build_pipeline()
        print(f"Pipeline geladen in {time.time() - t0:.0f} s")
        embeds = gt.encode_prompts(pipe, [by_name[n] for n in now_classes])
        gt.slim_down(pipe)
        print(f"{len(embeds)} Prompts vorab übersetzt, Text-Encoder auf der CPU, LoRA-Schichten entladen")
    else:
        embeds = None       # übergebene Pipeline (Tests): pipe() übersetzt selbst
    run_log["scheduler"] = type(getattr(pipe, "scheduler", None)).__name__
    tok = getattr(pipe, "tokenizer", None)
    if tok is not None:
        for n in now_classes:
            for label, text in [(f"Negativprompt {n}", by_name[n].negative_prompt())] + \
                               [(f"{n}[{i}]", x) for i, x in enumerate(by_name[n].prompts)]:
                if len(tok(text).input_ids) > tok.model_max_length:
                    print(f"WARNUNG: {label} ist länger als {tok.model_max_length} Tokens und wird abgeschnitten")

    raw_dir.mkdir(parents=True, exist_ok=True)
    log_path = raw_dir / f"generation_params_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"

    def save_log() -> None:
        log_path.write_text(json.dumps(run_log, indent=2, ensure_ascii=False), encoding="utf-8")

    for n in now_classes:
        run_log["classes"][n] = {"schon_da": target - len(todo[n]), "erzeugt": 0, "sekunden": 0}
    save_log()
    print(f"Protokoll: {log_path}")
    print(f"Pausieren: Datei {pause_file} anlegen. Beenden: Strg+C. Fortsetzen: einfach neu starten.\n")

    durations: list[float] = []
    remaining = total_todo
    try:
        for n in now_classes:
            cls, class_dir = by_name[n], raw_dir / n
            class_dir.mkdir(parents=True, exist_ok=True)
            for seed in todo[n]:
                if pause_file.exists():
                    print(f"Pausiert. Zum Weitermachen {pause_file} löschen.", flush=True)
                    run_log["status"] = "pausiert"
                    save_log()
                    while pause_file.exists():
                        time.sleep(2)
                    print("Geht weiter.", flush=True)
                    run_log["status"] = "läuft"

                t0 = time.time()
                image = gt.generate_image(pipe, cls, seed, embeds=embeds)
                final = class_dir / gt.image_name(cls, seed)
                tmp = final.with_name(final.name + ".part")
                image.save(tmp, format="PNG")
                os.replace(tmp, final)                      # nie ein halb geschriebenes PNG
                del image
                free_gpu_cache()

                dt = time.time() - t0
                durations = (durations + [dt])[-20:]
                remaining -= 1
                stats = run_log["classes"][n]
                stats["erzeugt"] += 1
                stats["sekunden"] = round(stats["sekunden"] + dt)
                done = stats["schon_da"] + stats["erzeugt"]
                avg = sum(durations) / len(durations)
                print(f"[{n}] {done}/{target} {final.name}  {avg:.1f} s/Bild  "
                      f"Rest {n}: {fmt_duration((target - done) * avg)}, gesamt: {fmt_duration(remaining * avg)}",
                      flush=True)
                save_log()
    except KeyboardInterrupt:
        for stale in raw_dir.glob("*/*.png.part"):
            stale.unlink()
        run_log["status"] = "abgebrochen"
        run_log["end"] = datetime.datetime.now().isoformat(timespec="seconds")
        save_log()
        print(f"\nAbgebrochen. Noch {remaining} Bilder offen. Zum Fortsetzen einfach neu starten.")
        return 130

    run_log["status"] = "fertig"
    run_log["end"] = datetime.datetime.now().isoformat(timespec="seconds")
    save_log()
    print(f"\nFertig. Weiter im Notebook mit Abschnitt 3 (Nachbearbeiten).")
    if target < n_per_class:
        print(f"Das waren die ersten {target} Bilder je Klasse. Ein größeres --count (oder keins) macht bei "
              f"denselben Seeds weiter.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
