"""Draw the paper's three figures and render its tables of active hypotheses.

Run ``uv run python -m paper_examples.figures`` to redraw the figures from the saved
results in generated/ and write them to figures/ as PDF and PNG.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

PAPER_TEXT_WIDTH_IN = 5.5
BLUE, VERMILION, PINK, GREEN, GRAY, ORANGE = "#0072B2", "#D55E00", "#CC79A7", "#009E73", "#666666", "#E69F00"
INK = "#222222"
MULTIPLIER_COLORS = (BLUE, VERMILION, PINK, GREEN, GRAY, ORANGE)
GD_MARKERS = ("o", "s", "v", "^", "x", "D")
# Each GD curve marks every third step size from its own start, which staggers the markers
# so that overlapping curves do not hide each other.
GD_MARKER_PHASES = (0, 1, 2, 2, 1, 0)
METHODS = ("raw", "plain_l1", "log_sum", "normalized_log_sum", "capped_l1")
METHOD_LABELS = ("Raw", r"$\ell_1$", "Log-sum", "Norm. log-sum", r"Capped $\ell_1$")
METHOD_COLORS = (GRAY, PINK, BLUE, VERMILION, GREEN)
METHOD_MARKERS = ("v", "x", "o", "s", "^")
# Center of a one-row legend 7 pt below the top edge of a 2-inch figure.
TOP_LEGEND_ANCHOR = (0.52, 1 - 7 / 144)


def apply_plot_style() -> None:
    """Set matplotlib to typeset all text with LaTeX in Times at the paper's point sizes."""
    plt.rcParams.update(
        {
            "text.usetex": True,
            "text.latex.preamble": (
                r"\usepackage[T1]{fontenc}\renewcommand{\rmdefault}{ptm}\renewcommand{\sfdefault}{phv}"
            ),
            "font.family": "serif",
            "font.serif": ["ptm"],
            "font.sans-serif": ["phv"],
            "mathtext.fontset": "cm",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 10,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "grid.linewidth": 0.4,
            "lines.linewidth": 1.2,
            "lines.markersize": 3.6,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": None,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def paper_figure(height: float) -> Figure:
    """Apply the paper style and create a figure of the text width and the given height in inches."""
    apply_plot_style()
    return plt.figure(figsize=(PAPER_TEXT_WIDTH_IN, height))


def add_panels(fig: Figure, *, right: float, gutter: float, top: float) -> list[Axes]:
    """Add two equal axes side by side, with the right and top margins and the gutter in points."""
    width, height = 72 * fig.get_figwidth(), 72 * fig.get_figheight()
    left, bottom = 35, 27
    panel = (width - left - right - gutter) / 2
    return [
        fig.add_axes(
            (
                (left + index * (panel + gutter)) / width,
                bottom / height,
                panel / width,
                (height - bottom - top) / height,
            )
        )
        for index in range(2)
    ]


def style_axes(ax: Axes) -> None:
    """Keep only the left and bottom spines, in gray, and add light horizontal grid lines."""
    ax.grid(visible=True, axis="y", color="#E3E3E3")
    ax.set_axisbelow(True)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color(GRAY)
    ax.tick_params(color=GRAY, labelcolor=INK)


def save_figure(fig: Figure, pdf_path: Path) -> None:
    """Save the figure uncropped as PDF and as PNG next to it, then close it.

    Raises ValueError if the axes, their labels or a legend reach past the figure edge.
    """
    for artist in [*fig.axes, *fig.legends]:
        bounds = artist.get_tightbbox()
        if bounds is not None and not (
            fig.bbox.contains(bounds.x0, bounds.y0) and fig.bbox.contains(bounds.x1, bounds.y1)
        ):
            msg = f"Plot text extends beyond the figure: {bounds}"
            raise ValueError(msg)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path)
    fig.savefig(pdf_path.with_suffix(".png"))
    plt.close(fig)


def multiplier_label(pair: str) -> str:
    r"""Turn a point pair such as "xs->x0" into the multiplier symbol $\lambda_{\star,0}$."""
    tokens = {"xs": r"\star", "x0": "0", "x1": "1"}
    source, target = pair.split("->")
    return rf"$\lambda_{{{tokens[source]},{tokens[target]}}}$"


def plot_gd_multipliers(data: dict, pdf_path: Path) -> None:
    """Plot the GD hypothesis multipliers against the step size (Figure 1).

    The left panel shows all multipliers of the SDP solution and the right panel those kept by
    exhaustive sparsification. The legend is a single column to the right of the panels.
    """
    fig = paper_figure(1.7)
    # The legend ends 3 pt from the right edge and the panels end 9 pt left of the legend.
    legend = fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=MULTIPLIER_COLORS[index],
                marker=GD_MARKERS[index],
                markerfacecolor="white",
                markeredgewidth=0.8,
                label=multiplier_label(pair),
            )
            for index, pair in enumerate(data["labels"])
        ],
        loc="center right",
        bbox_to_anchor=(1 - 3 / 396, 0.53),
        frameon=False,
        borderpad=0,
        borderaxespad=0,
        labelspacing=0.1,
        handlelength=1.2,
        handletextpad=0.35,
    )
    legend_width = legend.get_window_extent().width * 72 / fig.dpi
    axes = add_panels(fig, right=3 + legend_width + 9, gutter=35, top=13)
    gamma = np.asarray(data["gamma"])
    raw, sparse = np.asarray(data["raw"]), np.asarray(data["sparse"])
    upper = 1.04 * float(max(raw.max(), sparse.max()))
    for ax, values, indices, title in zip(
        axes,
        (raw, sparse),
        (range(len(data["labels"])), data["retained_indices"]),
        ("Raw hypothesis multipliers", "Exhaustive sparsification"),
        strict=True,
    ):
        for index in indices:
            marked = list(range(GD_MARKER_PHASES[index], len(gamma), 3))
            # lambda_{0,star} hides under other curves at zero, so also mark it where it rises.
            if index == 2:
                marked.append(len(gamma) - 2)
            ax.plot(
                gamma,
                values[:, index],
                color=MULTIPLIER_COLORS[index],
                marker=GD_MARKERS[index],
                markerfacecolor="white",
                markeredgewidth=0.8,
                markevery=sorted(marked),
                zorder=3 + index / 10,
            )
        ax.set_title(title, pad=3)
        ax.set_xlabel(r"Step size $\gamma$", labelpad=2)
        ax.set_xlim(0, 2.05)
        ax.set_ylim(-0.02 * upper, upper)
        ax.set_xticks([0.5, 1, 1.5, 2])
        ax.set_yticks([0, 0.5, 1, 1.5])
        style_axes(ax)
    axes[0].set_ylabel(r"Multiplier $\lambda_{i,j}$", labelpad=2)
    save_figure(fig, pdf_path)


def draw_curvatures(ax: Axes, data: dict, panel: int) -> None:
    """Draw L_gamma (panel 0) or mu_gamma (panel 1) against the step size.

    The analytical curve is a solid line and the SDP values are hollow circles. A dotted line
    marks the original constant, dashed lines mark the step sizes 2/(L+mu) and 2/L, and the
    step sizes beyond 2/L are shaded.
    """
    original = (data["L"], data["mu"])[panel]
    curve = (data["curve_L"], data["curve_mu"])[panel]
    samples = (data["L_gamma"], data["mu_gamma"])[panel]
    ax.plot(data["curve_gamma"], curve, color=BLUE, zorder=3)
    ax.plot(
        data["gamma"],
        samples,
        linestyle="none",
        marker="o",
        markersize=2.9,
        markerfacecolor="white",
        markeredgecolor=INK,
        markeredgewidth=0.7,
        zorder=4,
    )
    ax.axhline(original, color=GRAY, linestyle=":", linewidth=0.8, zorder=1)
    ax.axvline(2 / (data["L"] + data["mu"]), color=VERMILION, linestyle="--", linewidth=0.8, zorder=2)
    ax.axvline(2 / data["L"], color=GRAY, linestyle="--", linewidth=0.8, zorder=2)
    ax.axvspan(2 / data["L"], 2.4 / data["L"], color="#F1F1F1", linewidth=0, zorder=0)


def add_curvature_inset(ax: Axes, data: dict) -> None:
    """Add an inset to the L_gamma panel that zooms in on the step sizes near 2/L.

    The inset has y ticks but no x ticks, and one line connects it to the zoomed region.
    """
    frame_color = "#AAAAAA"
    inset = ax.inset_axes((0.22, 0.32, 0.44, 0.42))
    draw_curvatures(inset, data, 0)
    inset.set_xlim(1.64, 2.03)
    inset.set_ylim(0.99, 1.13)
    inset.set_facecolor("white")
    inset.set_xticks([])
    inset.set_yticks([1, 1.1])
    inset.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    inset.tick_params(length=1.5, width=0.4, pad=1, color=GRAY, labelcolor=GRAY)
    for spine in inset.spines.values():
        spine.set_linewidth(0.4)
        spine.set_color(frame_color)
    connectors = ax.indicate_inset_zoom(inset, edgecolor=frame_color, linewidth=0.55, alpha=0.5).connectors
    if connectors is not None:
        for index, connector in enumerate(connectors):
            connector.set_visible(index == 3)


def plot_gd_curvatures(data: dict, pdf_path: Path) -> None:
    """Plot the fitted constants L_gamma and mu_gamma against the step size (Figure 2).

    The left panel shows L_gamma with an inset near 2/L and the right panel shows mu_gamma.
    A one-row legend sits above the panels.
    """
    fig = paper_figure(2.0)
    axes = add_panels(fig, right=5, gutter=40, top=28)
    for panel, ax in enumerate(axes):
        draw_curvatures(ax, data, panel)
        style_axes(ax)
        ax.set_title(("Fitted smoothness constant", "Fitted strong convexity constant")[panel], pad=4)
        ax.set_xlabel(r"Step size $\gamma$", labelpad=2)
        ax.set_ylabel((r"$L_\gamma$", r"$\mu_\gamma$")[panel], labelpad=2)
        ax.set_xlim(0, 2.4)
        ax.set_ylim(((-1, 42), (-0.005, 0.105))[panel])
        ax.set_xticks([0.5, 1, 1.5, 2])
        ax.set_yticks(([0, 20, 40], [0, 0.05, 0.1])[panel])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        for x, text, color, shift, alignment in (
            (2 / (data["L"] + data["mu"]), r"$2/(L+\mu)$", VERMILION, -3, "right"),
            (2 / data["L"], r"$2/L$", GRAY, 3, "left"),
        ):
            ax.annotate(
                text,
                xy=(x, 0.86),
                xycoords=("data", "axes fraction"),
                xytext=(shift, 0),
                textcoords="offset points",
                color=color,
                ha=alignment,
                va="center",
                annotation_clip=False,
            )
    add_curvature_inset(axes[0], data)
    fig.legend(
        handles=[
            Line2D([], [], color=BLUE, label=r"$(L_\gamma,\mu_\gamma)$"),
            Line2D(
                [],
                [],
                color=INK,
                marker="o",
                markerfacecolor="white",
                linestyle="none",
                markersize=2.9,
                markeredgewidth=0.7,
                label="SDP values",
            ),
            Line2D([], [], color=GRAY, linestyle=":", linewidth=0.8, label=r"$(L,\mu)$"),
        ],
        loc="center",
        bbox_to_anchor=TOP_LEGEND_ANCHOR,
        ncol=3,
        frameon=False,
        borderpad=0,
        handlelength=1.6,
        columnspacing=2.0,
        handletextpad=0.35,
    )
    save_figure(fig, pdf_path)


def method_handle(index: int) -> Line2D:
    """Return a legend entry with the color, marker and label of sparsification method `index`."""
    return Line2D(
        [],
        [],
        color=METHOD_COLORS[index],
        marker=METHOD_MARKERS[index],
        markeredgewidth=0.8,
        markerfacecolor="white",
        label=METHOD_LABELS[index],
    )


def draw_fgm_panel(ax: Axes, rows: list, panel: int, minimum: dict[int, int]) -> None:
    """Draw one panel of the FGM hypothesis complexity plot with its method legend.

    Panel 0 shows all five methods and panel 1 only the three concave surrogates. Both show
    the verified minimum for small N and the 2N+1 reference pattern from the largest such N on.
    """
    ns = [row["n"] for row in rows]
    for index in range(5) if panel == 0 else range(2, 5):
        counts = [row["methods"][METHODS[index]]["active_multipliers"] for row in rows]
        # Stagger the markers of the concave surrogates so that their nearly equal curves
        # do not hide each other.
        offset = 0 if index < 2 else index - 2
        ax.plot(
            ns,
            counts,
            color=METHOD_COLORS[index],
            marker=METHOD_MARKERS[index],
            markeredgewidth=0.8,
            markerfacecolor="white",
            markevery=list(range(offset, len(ns), 3)),
            zorder=3 + index / 10,
            solid_capstyle="round",
        )
    ax.plot(
        list(minimum),
        list(minimum.values()),
        color=INK,
        linewidth=0.95,
        zorder=4,
        marker="D",
        markersize=3.4,
        markeredgewidth=0.9,
    )
    reference = [row for row in rows if row["n"] >= max(minimum)]
    ax.plot(
        [row["n"] for row in reference],
        [row["reference_size"] for row in reference],
        color=INK,
        linewidth=1,
        linestyle=(0, (5, 2.5)),
        zorder=2.5,
    )
    style_axes(ax)
    ax.set_title(("All methods", "Concave sparsity surrogates")[panel], pad=3)
    ax.set_xlabel(r"Iteration count $N$", labelpad=2)
    ticks = MaxNLocator(nbins=5, integer=True, steps=[1, 2, 5, 10]).tick_values(0, max(ns))
    ax.set_xticks([1, *(tick for tick in ticks if 1 < tick <= max(ns))])
    ax.set_xlim(0.7, max(ns) + 0.3)
    ax.set_yticks(([0, 50, 100, 150], [0, 10, 20, 30, 40])[panel])
    ax.set_ylim(((-7.5, 172), (-2, 46))[panel])
    ax.legend(
        handles=[method_handle(index) for index in ((0, 1), (2, 3, 4))[panel]],
        loc="upper left",
        frameon=False,
        borderpad=0.15,
        borderaxespad=0.35,
        labelspacing=0.1,
        handlelength=1.2,
        handletextpad=0.35,
    )


def plot_fgm_cardinality(data: dict, pdf_path: Path) -> None:
    """Plot the number of active FGM hypotheses per method against the iteration count (Figure 3).

    The left panel compares all methods and the right panel the three concave surrogates.
    A one-row legend above the panels explains the minimum and the reference pattern.
    """
    fig = paper_figure(2.0)
    axes = add_panels(fig, right=5, gutter=40, top=28)
    minimum = {int(n): count for n, count in data["minimum"].items()}
    for panel, ax in enumerate(axes):
        draw_fgm_panel(ax, data["rows"], panel, minimum)
    axes[0].set_ylabel("Hypothesis complexity", labelpad=2)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=INK,
                linewidth=0.95,
                marker="D",
                markersize=3.4,
                label=rf"Minimum ($N\leq{max(minimum)}$)",
            ),
            Line2D(
                [], [], color=INK, linewidth=1, linestyle=(0, (5, 2.5)), label=r"Reference pattern ($2N+1$)"
            ),
        ],
        loc="center",
        bbox_to_anchor=TOP_LEGEND_ANCHOR,
        ncol=2,
        frameon=False,
        borderpad=0,
        handlelength=1.8,
        columnspacing=1.1,
        handletextpad=0.35,
    )
    save_figure(fig, pdf_path)


def latex_point_label(name: str) -> str:
    r"""Return the LaTeX symbol of a sampled point, such as x_\star for "xs" and y_{1} for "y1"."""
    return r"x_\star" if name == "xs" else rf"{name[0]}_{{{name[1:]}}}"


def render_active_multiplier_tables(
    points: Sequence[str],
    active_sets: Mapping[str, set[str]],
    titles: Mapping[str, str],
    n: int,
    threshold: float,
) -> str:
    """Render the LaTeX tables of active hypotheses, one table per method in ``titles``, two per row.

    ``active_sets`` gives each method's active hypothesis labels, which are the
    hypotheses with a multiplier above ``threshold``.
    """
    column_spec = "@{}l" + "c" * len(points) + "@{}"
    header = " & ".join([""] + [f"${latex_point_label(point)}$" for point in points]) + r" \\"
    method_tables = []
    for name, title in titles.items():
        active_labels = active_sets[name]
        lines = [
            rf"\begin{{tabular}}[t]{{{column_spec}}}",
            rf"\multicolumn{{{len(points) + 1}}}{{c}}{{{title} (total {len(active_labels)})}} \\",
            r"\toprule",
            header,
            r"\midrule",
        ]
        for source in points:
            cells = []
            for target in points:
                if source == target:
                    cells.append("--")
                elif f"{source}->{target}" in active_labels:
                    cells.append(r"$\bullet$")
                else:
                    cells.append("")
            lines.append(" & ".join([f"${latex_point_label(source)}$", *cells]) + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular}"])
        method_tables.append("\n".join(lines))

    rows = []
    for first in range(0, len(method_tables), 2):
        row = r"\hspace{0.6em}".join(method_tables[first : first + 2])
        rows.append(f"\\noindent\\makebox[\\textwidth][c]{{%\n{row}\n}}")
    table_grid = "\n\\par\\vspace{1.6em}\n".join(rows)

    return "\n".join(
        [
            "% Generated by paper_examples.figures.render_active_multiplier_tables. Do not edit by hand.",
            r"\begin{table}[H]",
            r"\centering",
            r"\normalsize",
            r"\renewcommand{\arraystretch}{1.15}",
            r"\setlength{\tabcolsep}{4.0pt}",
            rf"\caption{{Active hypothesis sets for the FGM $N={n}$ example. "
            rf"Rows are sources and columns are targets. A bullet marks "
            rf"$\lambda_{{i,j}}>10^{{{round(np.log10(threshold))}}}$ and dashes mark self-pairs.}}",
            r"\label{tab:fgm-active-multiplier-patterns}",
            table_grid,
            r"\end{table}",
        ]
    )


def main() -> None:
    """Draw the three paper figures from generated/ into figures/."""
    root = Path(__file__).resolve().parent.parent
    for plot, source, target in (
        (plot_gd_multipliers, "gd_plot_multipliers", "gd_functional_residual_combined"),
        (plot_gd_curvatures, "gd_plot_curvatures", "gd_fitted_curvature_scan"),
        (plot_fgm_cardinality, "fgm_paper_cardinality", "fgm_cardinality_combined"),
    ):
        data = json.loads((root / "generated" / f"{source}.json").read_text())
        plot(data, root / "figures" / f"{target}.pdf")


if __name__ == "__main__":
    main()
