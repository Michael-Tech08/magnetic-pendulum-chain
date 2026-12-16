"""Apply consistent typography at export while preserving panel geometry."""

from pathlib import Path

from matplotlib.text import Text

from project_config import project_path


def save_figure(figure, filename, *args, **kwargs):
    """Export with shared fonts, axis formatting and a 600 dpi raster default.

    Each original figure keeps its panel arrangement and physical dimensions.
    Explicit development-mode resolution remains available in the source scripts.
    """
    for label in figure.findobj(Text):
        label.set_fontfamily("DejaVu Sans")
    for axis in figure.axes:
        axis.xaxis.label.set_fontsize(9)
        axis.yaxis.label.set_fontsize(9)
        axis.tick_params(labelsize=8, direction="out", width=0.8)
        for spine in axis.spines.values():
            spine.set_linewidth(0.8)
        legend = axis.get_legend()
        if legend:
            for label in legend.get_texts():
                label.set_fontsize(8)
    if isinstance(filename, (str, Path)):
        filename = project_path(filename)
        filename = filename.with_name(filename.name.lower())
        filename.parent.mkdir(parents=True, exist_ok=True)
    kwargs.setdefault("dpi", 600)
    figure.savefig(filename, *args, **kwargs)
