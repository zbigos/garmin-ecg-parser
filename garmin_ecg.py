"""Convert a Garmin Connect ECG PDF to CSV and plot it with matplotlib.

Usage:
    python garmin_ecg.py recording.pdf [--csv out.csv] [--png out.png] [--show]

Requires: pdfplumber, numpy, matplotlib.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pdfplumber
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

PT_PER_MM = 72.0 / 25.4
PT_PER_S = 708.5 / 10.0  # drawn strip width per 10 s (~25 mm/s)
PT_PER_MV = 10.0 * PT_PER_MM  # gain 10 mm/mV
STRIP_SECONDS = 10.0


@dataclass
class Recording:
    """An ECG trace with time in seconds and amplitude in millivolts."""

    t: FloatArray
    mv: FloatArray

    @property
    def fs(self) -> float:
        """Sample rate in Hz, derived from the sample spacing."""
        return float(1.0 / np.median(np.diff(self.t)))


def _is_colour(obj: dict, rgb: tuple[float, float, float]) -> bool:
    """Return True if a PDF path is stroked in roughly the given RGB colour."""
    colour = obj.get("stroking_color")
    if not isinstance(colour, (tuple, list)) or len(colour) != 3:
        return False
    return all(abs(a - b) < 0.1 for a, b in zip(colour, rgb))


def parse_pdf(path: Path) -> Recording:
    """Read the red waveform strips out of a single-page Garmin ECG PDF.

    The black 1 mV calibration pulse checks the vertical scale and marks
    t = 0; later strips are offset vertically by the strip pitch.
    """
    with pdfplumber.open(path) as pdf:
        page = pdf.pages[0]
        paths = page.curves + page.lines
        traces = sorted(
            (p for p in paths if _is_colour(p, (1, 0, 0)) and len(p["pts"]) > 100),
            key=lambda p: p["top"],
        )
        pulse = [
            p for p in paths
            if _is_colour(p, (0, 0, 0)) and p["linewidth"] > 1 and p["top"] < 242
        ]
        # Tall thin grid lines mark where each strip starts vertically.
        tops = sorted({round(p["top"], 2) for p in page.lines if p["height"] > 80})

    if not traces or not pulse or len(tops) < len(traces):
        raise ValueError("Layout not recognised: is this a Garmin ECG PDF?")

    zero = max(p["bottom"] for p in pulse)
    height = max(p["bottom"] for p in pulse) - min(p["top"] for p in pulse)
    if abs(height - PT_PER_MV) > 0.5:
        raise ValueError("Calibration pulse does not match 10 mm/mV.")
    left = min(p["x0"] for p in pulse)  # x position of t = 0

    times: list[FloatArray] = []
    volts: list[FloatArray] = []
    for row, trace in enumerate(traces):
        pts = np.asarray(trace["pts"], dtype=float)
        baseline = zero + (tops[row] - tops[0])
        times.append((pts[:, 0] - left) / PT_PER_S + row * STRIP_SECONDS)
        volts.append((baseline - pts[:, 1]) / PT_PER_MV)  # PDF y points down

    t = np.concatenate(times)
    mv = np.concatenate(volts)
    # Neighbouring strips share their boundary sample: keep one copy.
    keep = np.concatenate(([True], np.diff(t) > 0.5 * np.median(np.diff(t))))
    t, mv = t[keep], mv[keep]
    # Snap to the sample grid to remove PDF coordinate rounding.
    fs = round(1.0 / float(np.median(np.diff(t))))
    # The trace is drawn about 0.5 mV below the pulse foot; an ECG has no
    # meaningful DC level, so centre it on its median.
    return Recording(np.round(t * fs) / fs, mv - np.median(mv))


def write_csv(path: Path, rec: Recording) -> None:
    """Write the trace as two columns: time in seconds and millivolts."""
    np.savetxt(path, np.column_stack([rec.t, rec.mv]), fmt=["%.6f", "%.4f"],
               delimiter=",", header="time_s,mv", comments="")


def plot(rec: Recording, png: Path) -> None:
    """Draw the trace as stacked 10 s strips and save it as an image."""
    rows = int(np.ceil((rec.t[-1] + 1e-9) / STRIP_SECONDS))
    fig, axes = plt.subplots(rows, 1, figsize=(16, 3 * rows), sharey=True,
                             squeeze=False)
    for row, ax in enumerate(axes[:, 0]):
        start = row * STRIP_SECONDS
        sel = (rec.t >= start) & (rec.t <= start + STRIP_SECONDS)
        ax.plot(rec.t[sel], rec.mv[sel], color="crimson", lw=0.9)
        ax.set_xlim(start, start + STRIP_SECONDS)
        ax.set_xticks(np.arange(start, start + STRIP_SECONDS + 0.1, 1.0))
        ax.set_ylabel("mV")
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(png, dpi=130)


def main() -> None:
    """Parse arguments, convert the PDF and render the plot."""
    ap = argparse.ArgumentParser(description="Garmin ECG PDF to CSV and plot.")
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--csv", type=Path, default=Path("ecg.csv"))
    ap.add_argument("--png", type=Path, default=Path("ecg.png"))
    ap.add_argument("--show", action="store_true", help="open the plot window")
    args = ap.parse_args()

    rec = parse_pdf(args.pdf)
    write_csv(args.csv, rec)
    plot(rec, args.png)
    print(f"{rec.t.size} samples at {rec.fs:.0f} Hz, "
          f"{rec.t[0]:.2f} to {rec.t[-1]:.2f} s")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
