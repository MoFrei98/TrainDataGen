"""
paths.py
---------
Zentrale Speicherorte. Alle erzeugten Daten liegen auf F: (Laufwerk "Dev"),
nicht auf C:, weil C: fast voll ist.

Andere Orte per Umgebungsvariable, ohne Code zu ändern:
  TRAIN_DATA_DIR   Datenordner (Standard F:\\ML\\train_data_gen)
  HF_HOME          Hugging-Face-Cache (Standard F:\\ML\\hf-cache)

Wird von allen Skripten als Erstes importiert, damit HF_HOME gesetzt ist,
bevor diffusers/transformers geladen werden.
"""

import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("TRAIN_DATA_DIR", r"F:\ML\train_data_gen"))
MODELS_DIR = Path(r"F:\ML\models")

os.environ.setdefault("HF_HOME", r"F:\ML\hf-cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
