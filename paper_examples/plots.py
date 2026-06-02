"""Shared plotting helpers for the example notebooks."""

from __future__ import annotations

from pathlib import Path


PAPER_TEXT_WIDTH_IN = 5.5
PAPER_LATEX_PREAMBLE = "\n".join(
    [
        r"\usepackage[T1]{fontenc}",
        r"\renewcommand{\rmdefault}{ptm}",
        r"\renewcommand{\sfdefault}{phv}",
    ]
)


def apply_plot_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "text.usetex": True,
            "text.latex.preamble": PAPER_LATEX_PREAMBLE,
            "font.family": "serif",
            "font.serif": ["ptm"],
            "font.sans-serif": ["phv"],
            "mathtext.fontset": "cm",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.65,
            "grid.linewidth": 0.45,
            "lines.linewidth": 1.2,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def multiplier_palette(count: int) -> list[str]:
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex

    cmap = plt.get_cmap("tab10")
    return [to_hex(cmap(index % cmap.N)) for index in range(count)]


def save_pdf_and_png(fig, pdf_path: str | Path) -> None:
    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(pdf_path.with_suffix(".png"), bbox_inches="tight", pad_inches=0.02)


def style_shared_legend(legend) -> None:
    frame = legend.get_frame()
    frame.set_linewidth(0.5)
    frame.set_edgecolor("#D1D5DB")
    frame.set_facecolor("white")
    frame.set_alpha(0.92)
