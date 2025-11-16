# src/depressor/figures/style.py
from __future__ import annotations
import matplotlib as mpl

PAPER_FONTSIZE = 11

def use_paper_style(fontsize: int = PAPER_FONTSIZE) -> None:
    """
    Set a clean, journal-friendly matplotlib style.
    """
    mpl.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": fontsize,
        "axes.titlesize": fontsize + 1,
        "axes.labelsize": fontsize,
        "legend.fontsize": fontsize - 1,
        "xtick.labelsize": fontsize - 1,
        "ytick.labelsize": fontsize - 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,   # editable text in Illustrator
        "ps.fonttype": 42,
    })
