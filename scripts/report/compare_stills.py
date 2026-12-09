"""PSNR between two images of the same size (a Mac render against the server's).

    python scripts/report/compare_stills.py A.png B.png
"""

import sys

import cv2
import numpy as np

a, b = (cv2.imread(path).astype(float) for path in sys.argv[1:3])
if a.shape != b.shape:
    raise SystemExit(f"different sizes: {a.shape} and {b.shape}")
print(f"PSNR {10 * np.log10(255**2 / ((a - b) ** 2).mean()):.1f} dB between {sys.argv[1]} and {sys.argv[2]}")
