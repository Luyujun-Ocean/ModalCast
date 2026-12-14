"""Shared figure style for the paper: Times New Roman text, editable embedded fonts, PNG/PDF/SVG output.

    from coral.plotstyle import apply, save
    apply()                       # before creating figures
    save(fig, OUT / "fig1_motivation")
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

FONT = "Times New Roman"


def apply(base_size: float = 9.0) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [FONT, "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",          # Times-compatible maths
        "font.size": base_size,
        "axes.titlesize": base_size + 1,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,                  # embed TrueType, text stays editable
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def save(fig, stem: Path, dpi: int = 300, formats=("png", "pdf", "svg"), **kw) -> None:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    kw = {"bbox_inches": "tight", "facecolor": "white", **kw}
    for ext in formats:
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=dpi, **kw)
