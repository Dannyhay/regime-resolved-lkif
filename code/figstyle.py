"""Shared matplotlib style for the HESS manuscript figures (Copernicus column widths)."""
import os
import matplotlib as mpl
import matplotlib.pyplot as plt

# categorical palette (fixed order, never cycled): blue, orange, aqua, yellow, magenta, green, violet, red
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948']
GREY = '#52514e'
LIGHT = '#c3c2b7'
# roles used across figures
COL = dict(ctl=C[0], alt=C[1], event=C[7], clim=GREY, law=C[0], occ=C[1], within=C[2], between=C[3],
           ne1=C[0], ne2=C[2], ne3=C[1], dry=C[1], mid=C[3], wet=C[0], fixed=GREY, null=LIGHT)
SEQ = plt.get_cmap('Blues')          # sequential: one hue
DIV = plt.get_cmap('RdBu_r')         # diverging: two hues, neutral midpoint

W1, W2 = 8.3 / 2.54, 17.0 / 2.54     # Copernicus single / double column (inches)


def setup():
    mpl.rcParams.update({
        'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.5,
        'axes.edgecolor': GREY, 'axes.linewidth': 0.6,
        'xtick.color': GREY, 'ytick.color': GREY, 'axes.labelcolor': '#0b0b0b',
        'lines.linewidth': 1.4, 'lines.markersize': 4,
        'legend.frameon': False, 'figure.dpi': 150, 'savefig.dpi': 300,
        'savefig.bbox': 'tight', 'pdf.fonttype': 42,
        'mathtext.default': 'regular',
    })


def panel_label(ax, s, x=-0.12, y=1.04):
    ax.text(x, y, f'({s})', transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')


_FIGDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures')


def save(fig, name, outdir=_FIGDIR):
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(f'{outdir}/{name}.pdf')
    fig.savefig(f'{outdir}/{name}.png')
    print('saved', name)


# ----------------------------------------------------------------------------- clean-layout helpers
# House rule (v2): no text, legends, insets or numeric annotations inside the data area of any axes.
# Legends go above the axes (legend_above) or in a shared strip below the figure (fig_legend);
# numbers belong in captions/summaries; regime labels and sample sizes may go in tick labels.
def legend_above(ax, ncol=3, expand=True, **kw):
    """Legend in a strip just above the axes, outside the data area."""
    kw.setdefault('fontsize', 6.5)
    if expand:
        return ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.02, 1.0, 0.2), mode='expand',
                         ncol=ncol, borderaxespad=0.0, handlelength=1.6, columnspacing=1.0, **kw)
    kw.setdefault('handlelength', 1.3); kw.setdefault('columnspacing', 0.8)
    return ax.legend(loc='lower left', bbox_to_anchor=(-0.02, 1.02), ncol=ncol, borderaxespad=0.0,
                     handletextpad=0.4, **kw)


def fig_legend(fig, handles, labels, ncol=4, y=-0.02, **kw):
    """Shared legend centred below all panels."""
    kw.setdefault('fontsize', 7)
    return fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, y), ncol=ncol,
                      frameon=False, handlelength=1.8, columnspacing=1.4, **kw)
