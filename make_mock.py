"""Generate a mock ECG report PDF with synthetic data, for testing the parser.

The layout mimics what garmin_ecg.py expects. Nothing is taken from a real
recording: the waveform is a sum of Gaussians plus seeded noise.

Usage:
    python make_mock.py [sample/mock_ecg.pdf]

Requires: numpy, reportlab.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from reportlab.pdfgen.canvas import Canvas

FloatArray = NDArray[np.float64]

PAGE_W, PAGE_H = 792.0, 612.0
LEFT, WIDTH = 33.0, 708.5  # one strip spans 10 s
FS = 128
PT_PER_MV = 10.0 * 72.0 / 25.4
TOPS = (152.756, 263.256, 373.756)  # strip tops, measured from page top
HEIGHT = 85.0

# Wave name: (offset from R in s, width in s, amplitude in mV)
WAVES = {
    "P": (-0.17, 0.025, 0.10),
    "Q": (-0.035, 0.010, -0.12),
    "R": (0.0, 0.012, 0.90),
    "S": (0.035, 0.010, -0.25),
    "T": (0.25, 0.045, 0.28),
}


def synth_ecg(seconds: float = 30.0, bpm: float = 70.0, seed: int = 1) -> FloatArray:
    """Return a synthetic ECG in mV, sampled at FS, with slight RR jitter."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    mv = rng.normal(0.0, 0.008, t.size)
    beat = 0.4
    while beat < seconds + 0.5:
        for offset, width, amp in WAVES.values():
            mv += amp * np.exp(-0.5 * ((t - beat - offset) / width) ** 2)
        beat += 60.0 / bpm * rng.uniform(0.97, 1.03)
    return mv


def polyline(canvas: Canvas, x: FloatArray, y: FloatArray) -> None:
    """Stroke a path through points given with y measured from the page top."""
    path = canvas.beginPath()
    path.moveTo(x[0], PAGE_H - y[0])
    for px, py in zip(x[1:], y[1:]):
        path.lineTo(px, PAGE_H - py)
    canvas.drawPath(path, stroke=1, fill=0)


def draw_grid(canvas: Canvas, top: float) -> None:
    """Draw the 1 mm / 5 mm paper grid for one strip."""
    mm = 72.0 / 25.4
    canvas.setLineWidth(0.75)
    for i in range(int(WIDTH / mm) + 1):
        canvas.setStrokeGray(0.83 if i % 5 == 0 else 0.925)
        canvas.line(LEFT + i * mm, PAGE_H - top, LEFT + i * mm, PAGE_H - top - HEIGHT)
    for i in range(int(HEIGHT / mm) + 1):
        canvas.setStrokeGray(0.83 if i % 5 == 0 else 0.925)
        y = PAGE_H - top - i * mm
        canvas.line(LEFT, y, LEFT + WIDTH, y)


def write_pdf(path: Path, mv: FloatArray) -> None:
    """Write the mock report: header, three strips and calibration pulse."""
    canvas = Canvas(str(path), pagesize=(PAGE_W, PAGE_H), invariant=1)
    canvas.setTitle("Mock ECG report (synthetic data)")
    canvas.setFont("Helvetica-Bold", 16)
    canvas.drawString(LEFT, PAGE_H - 45, "MOCK ECG Recording - synthetic data")
    canvas.setFont("Helvetica", 9)
    canvas.drawString(LEFT, PAGE_H - 62, "Name: [snip]   Birthday: [snip]")
    canvas.drawString(LEFT, PAGE_H - 485, "25mm/s, 10mm/mV. Not a real recording.")

    for row, top in enumerate(TOPS):
        draw_grid(canvas, top)
        # The first 0.5 s is left blank for the calibration pulse.
        first = int(0.5 * FS) if row == 0 else row * 10 * FS
        last = min((row + 1) * 10 * FS, mv.size - 1)
        index = np.arange(first, last + 1)
        x = LEFT + (index / FS - row * 10) * WIDTH / 10.0
        y = top + HEIGHT / 2 - mv[index] * PT_PER_MV
        canvas.setStrokeColorRGB(1, 0, 0)
        canvas.setLineWidth(1.25)
        polyline(canvas, x, y)

    zero = TOPS[0] + HEIGHT / 2
    px = LEFT + np.array([0.0, 5.67, 5.67, 19.84, 19.84, 25.51])
    py = zero - PT_PER_MV * np.array([0, 0, 1, 1, 0, 0])
    canvas.setStrokeColorRGB(0, 0, 0)
    canvas.setLineWidth(1.25)
    polyline(canvas, px, py)
    canvas.save()


def main() -> None:
    """Write the mock PDF to the path given on the command line."""
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "sample/mock_ecg.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_pdf(out, synth_ecg())


if __name__ == "__main__":
    main()
