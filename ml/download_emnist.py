"""Carga EMNIST desde el zip oficial local de NIST, corrige la orientación y verifica.

Uso:
    .venv/bin/python ml/download_emnist.py [--split balanced|letters|digits]

Entrada (sin red): data/nist/gzip.zip  (https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip)
Salida:  data/emnist_<split>.npz  (X_train, y_train, X_test, y_test; uint8, N x 28 x 28)
         ml/orientation_check.png (grilla 4x4 de muestras aleatorias)

Orientación: el IDX crudo de NIST guarda cada imagen transpuesta (equivale a rotada 90°
y espejada). `fix_orientation` la corrige para que los caracteres queden derechos como
en MNIST. Imprime una sola línea de resumen.
"""
from __future__ import annotations

import argparse
import gzip
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = ROOT / "data" / "nist" / "gzip.zip"
CHECK_PNG = Path(__file__).resolve().parent / "orientation_check.png"
SPLITS = ("balanced", "letters", "digits")
PARTS = ("train-images-idx3", "train-labels-idx1", "test-images-idx3", "test-labels-idx1")


def fix_orientation(x: np.ndarray) -> np.ndarray:
    """N x 28 x 28 en formato NIST crudo -> orientación MNIST (caracteres derechos)."""
    return np.ascontiguousarray(np.swapaxes(x, 1, 2))


def read_idx(buf: bytes) -> np.ndarray:
    _, dtype, ndim = struct.unpack(">HBB", buf[:4])
    if dtype != 0x08:
        raise ValueError("IDX no es uint8")
    shape = struct.unpack(">" + "I" * ndim, buf[4:4 + 4 * ndim])
    return np.frombuffer(buf, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def load_from_zip(split: str):
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Falta {ZIP_PATH.relative_to(ROOT)} (descárgalo manualmente de NIST)")
    with zipfile.ZipFile(ZIP_PATH) as z:
        return tuple(read_idx(gzip.decompress(z.read(f"gzip/emnist-{split}-{p}-ubyte.gz")))
                     for p in PARTS)


def save_orientation_grid(x: np.ndarray, y: np.ndarray, seed: int = 0) -> None:
    from PIL import Image, ImageDraw
    idx = np.random.default_rng(seed).choice(len(x), 16, replace=False)
    cell, pad = 112, 8
    side = 4 * cell + 5 * pad
    canvas = Image.new("L", (side, side), 255)
    d = ImageDraw.Draw(canvas)
    for n, i in enumerate(idx):
        r, c = divmod(n, 4)
        ox, oy = pad + c * (cell + pad), pad + r * (cell + pad)
        canvas.paste(Image.fromarray(255 - x[i]).resize((cell, cell), Image.NEAREST), (ox, oy))
        d.rectangle([ox, oy, ox + cell - 1, oy + cell - 1], outline=170)
        d.text((ox + 3, oy + 2), f"y={int(y[i])}", fill=0)
    canvas.save(CHECK_PNG)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", choices=SPLITS, default="balanced")
    args = ap.parse_args()
    try:
        xtr, ytr, xte, yte = load_from_zip(args.split)
    except (FileNotFoundError, KeyError, zipfile.BadZipFile, ValueError) as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    xtr, xte = fix_orientation(xtr), fix_orientation(xte)
    ytr, yte = ytr.astype(np.int64), yte.astype(np.int64)
    out = ROOT / "data" / f"emnist_{args.split}.npz"
    np.savez_compressed(out, X_train=xtr, y_train=ytr, X_test=xte, y_test=yte)
    save_orientation_grid(xtr, ytr)
    print(f"OK split={args.split} X_train={xtr.shape} y_train={ytr.shape} "
          f"X_test={xte.shape} y_test={yte.shape} dtype={xtr.dtype} "
          f"rango=[{xtr.min()},{xtr.max()}] clases={len(np.unique(ytr))} -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
