import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

FONT = next((f for f in ("Arial", "Liberation Sans", "Helvetica") if f in {x.name for x in font_manager.fontManager.ttflist}), "DejaVu Sans")
NEW, KNOWN, GREY, INK, VIO, LIGHT = "#f47230", "#257de0", "#9a9a9a", "#000000", "#6a4ce2", "#cfcfcf"
CM = 1 / 2.54
mpl.rcParams.update({
    "font.family": FONT, "font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold", "mathtext.cal": FONT, "mathtext.tt": FONT, "mathtext.sf": FONT, "mathtext.bfit": f"{FONT}:bold:italic"})
DOT = dict(mec="white", mew=0.6, ls="none")


def tag(fig, x, y, s):
    """Panel letter, placed in centimeters from the top left corner of the figure."""
    w, h = fig.get_size_inches() / CM
    fig.text(x / w, 1 - y / h, s, fontsize=10, fontweight="bold", va="top", ha="left")


def panel(fig, left, top, width, height, **k):
    """Axes placed in centimeters from the top left corner of the figure."""
    w, h = fig.get_size_inches() / CM
    return fig.add_axes([left / w, 1 - (top + height) / h, width / w, height / h], **k)


def places_axis(ax, levels, label, right=None):
    ax.set_xscale("log", base=2)
    ax.minorticks_off()
    ax.set_xticks(levels, levels)
    ax.set_xlim(0.86, right or levels[-1] * 1.18)
    ax.set_xlabel(label)


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf")
    fig.savefig(folder / f"{name}.png")
    plt.close(fig)
