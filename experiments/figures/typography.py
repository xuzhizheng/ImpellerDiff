"""Use the manuscript typeface when available, otherwise Matplotlib's bundled face."""

from matplotlib.font_manager import FontProperties, findfont

FALLBACK = "DejaVu Sans"


def figure_family():
    """Select one face for all figure labels, including bold and italic annotations."""
    try:
        findfont(FontProperties(family="Arial"), fallback_to_default=False)
    except ValueError:
        return FALLBACK
    return "Arial"
