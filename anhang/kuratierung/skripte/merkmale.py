"""Fehlermerkmale je Bild für das Kuratieren, gemessen auf einer 256-px-Verkleinerung.

streifen   Streuung der Zeilen- bzw. Spaltenmittel der Helligkeit nach Abzug des gleitenden Mittels
           (durchgehende waagrechte/senkrechte Bänder). Größer = streifiger.
braun      Anteil brauner Pixel (Farbton 10-45°, Sättigung >= 0.3, Helligkeit 0.15-0.7)
rotstamm   Anteil rot-magenta Pixel (Farbton >= 320° oder <= 8°, Sättigung >= 0.35, Helligkeit <= 0.75)
vlinie     längster senkrechter Lauf brauner oder rot-magenta Pixel, Anteil der Bildhöhe (Stämme, Rohre)
hlinie     dasselbe waagrecht
dunkel     Anteil dunkler Grünpixel (Baumkronen): L* mindestens 12 unter dem Median, Farbton 60-180°
dunkel_min derselbe Anteil im leersten der vier Viertel
farbton    mittlerer Farbton (Median, Grad): Gras liegt nach der Angleichung bei etwa 78
gelb       Anteil goldener Pixel (Farbton 35-58°, Sättigung >= 0.3, Helligkeit >= 0.45): Getreide
grau       Anteil entsättigter Pixel (Sättigung < 0.25, nicht heller als Median + 0.05): Rohre, Mauern, Stein
glinie     längster gerader Lauf solcher Pixel, senkrecht oder waagrecht, Anteil der Bildlänge
raster     stärkste Spitze im 2D-Spektrum der Helligkeit (ohne tiefe Frequenzen) relativ zum Mittel

Aufruf: python merkmale.py <dataset_graded> <out.csv>
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

N = 256


def runs(mask: np.ndarray, axis: int) -> float:
    """Längster zusammenhängender Lauf von True entlang axis (0 = senkrecht), als Anteil der Länge."""
    m = mask if axis == 0 else mask.T
    best = 0
    cur = np.zeros(m.shape[1], dtype=np.int32)
    for row in m:
        cur = np.where(row, cur + 1, 0)
        best = max(best, int(cur.max()))
    return best / m.shape[0]


def detrended_std(profile: np.ndarray, win: int = 33) -> float:
    pad = np.pad(profile, win // 2, mode="wrap")
    smooth = np.convolve(pad, np.ones(win) / win, mode="valid")
    return float((profile - smooth).std())


def features(path: Path) -> dict:
    img = Image.open(path).convert("RGB").resize((N, N), Image.BOX)
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
    h, s, v = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    rgb = np.asarray(img, dtype=np.float32)
    L = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    L = L / 255 * 100

    brown = (h >= 10) & (h <= 45) & (s >= 0.3) & (v >= 0.15) & (v <= 0.7)
    red = ((h >= 320) | (h <= 8)) & (s >= 0.35) & (v <= 0.75)
    line_mask = brown | red
    golden = (h >= 35) & (h <= 58) & (s >= 0.3) & (v >= 0.45)
    grey = (s < 0.25) & (v < np.median(v) + 0.05)
    green = (h >= 60) & (h <= 180)
    dark = green & (L <= np.median(L) - 12)
    quads = [dark[:N // 2, :N // 2], dark[:N // 2, N // 2:], dark[N // 2:, :N // 2], dark[N // 2:, N // 2:]]

    spec = np.abs(np.fft.fft2(L - L.mean()))
    fy, fx = np.meshgrid(np.fft.fftfreq(N) * N, np.fft.fftfreq(N) * N, indexing="ij")
    spec[np.hypot(fy, fx) < 6] = 0
    raster = float(spec.max() / (spec.mean() + 1e-6))

    return {"datei": f"{path.parent.name}/{path.name}",
            "streifen_h": round(detrended_std(L.mean(axis=1)), 3),
            "streifen_v": round(detrended_std(L.mean(axis=0)), 3),
            "braun": round(float(brown.mean()), 4),
            "rotstamm": round(float(red.mean()), 4),
            "vlinie": round(runs(line_mask, 0), 3),
            "hlinie": round(runs(line_mask, 1), 3),
            "farbton": round(float(np.median(h)), 1),
            "gelb": round(float(golden.mean()), 4),
            "grau": round(float(grey.mean()), 4),
            "glinie": round(max(runs(grey, 0), runs(grey, 1)), 3),
            "dunkel": round(float(dark.mean()), 4),
            "dunkel_min": round(float(min(q.mean() for q in quads)), 4),
            "raster": round(raster, 2)}


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted(p for d in src.iterdir() if d.is_dir() and not d.name.startswith("_") for p in d.glob("*.png"))
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(features, files, chunksize=16))
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(out, len(rows))
