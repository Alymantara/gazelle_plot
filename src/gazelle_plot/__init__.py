"""gazelle_plot: read Gazelle reverberation-mapping output and plot it in the
style of PyROA.

    import gazelle_plot as gp
    res = gp.read_out("fort.42")                   # lags, fluxes, SEDs
    drv = gp.read_driver("gzl_X.txt")              # X(t)
    lcs = gp.read_lclist("lightcurves.lis")
    gp.use_style()
    fig, ax = gp.plot_lag_spectrum(res)
"""

from .io import (GazelleResult, Driver, LightCurveSet, read_out, read_csv,
                 read_driver, read_lclist, extmag, COLUMN_NAMES,
                 LATEX_COLUMNS, LATEX_DEFAULT)
from .model import (model_lightcurve, residuals, fluxflux_points,
                    fluxflux_line, check_consistency, estimate_driver,
                    roa, gazelle_x, rebuild_sys, METHODS)
from .plotting import (use_style, style_path, band_colors, pick_bands,
                       plot_driver, plot_lightcurves, plot_lightcurve, plot_lag_spectrum,
                       plot_lag_distributions, plot_fluxflux, plot_sed,
                       save_figure, COL_W, PAGE_W)
from .demo import make_demo

read = GazelleResult.read
__version__ = "0.1.0"
