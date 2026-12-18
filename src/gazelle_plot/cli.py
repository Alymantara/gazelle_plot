"""Command line: gazelle-plot results.out [--driver X] [--lis L] [--out DIR]"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Convert Gazelle output to CSV and make PyROA-style plots")
    ap.add_argument("results", help="Gazelle results table (fort.42/.out) or CSV")
    ap.add_argument("--driver", help="X(t) file written by Gazelle (gzl_X.txt)")
    ap.add_argument("--lis", help="Gazelle light-curve list (*.lis)")
    ap.add_argument("--ebmv", type=float, default=None,
                    help="Milky Way E(B-V) to deredden the light curves with,"
                         " as Gazelle did (default 0)")
    ap.add_argument("--bands", nargs="*", help="bands for multi-panel plots")
    ap.add_argument("--ref", help="reference band for the lags (e.g. B)")
    ap.add_argument("--no-driver", action="store_true",
                    help="no X(t) panel on the light-curve plot")
    ap.add_argument("--obs", action="store_true", help="observed frame")
    ap.add_argument("--out", default="gazelle_plots", help="output folder")
    ap.add_argument("--formats", nargs="*", default=["pdf", "png"])
    ap.add_argument("--latex", action="store_true",
                    help="also write a LaTeX table (table.tex)")
    a = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import gazelle_plot as gp

    out = Path(a.out)
    res = gp.read(a.results)
    print(res)
    for p in res.to_csv_dir(out / "csv"):
        print("wrote", p)
    if a.latex:
        res.to_latex(out / "table.tex", bands=a.bands, ref=a.ref,
                     rest=not a.obs)
        print("wrote", out / "table.tex")
    gp.use_style()
    rest = not a.obs
    figs = {"lag_spectrum": gp.plot_lag_spectrum(
                res, rest=rest, delta="all" if a.ref is None else None,
                ref=a.ref)[0],
            "lag_distributions": gp.plot_lag_distributions(
                res, bands=a.bands, ref=a.ref)[0]}
    if "disc_faint" in res.table():
        figs["sed"] = gp.plot_sed(res, rest=rest)[0]
        figs["fluxflux"] = gp.plot_fluxflux(res, bands=a.bands)[0]
    drv = gp.read_driver(a.driver) if a.driver else None
    if drv is not None:
        drv.to_csv(out / "csv" / "driver.csv")
        figs["driver"] = gp.plot_driver(drv)[0]
    if a.lis:
        lcs = gp.read_lclist(a.lis, ebmv=a.ebmv)
        lcs.to_csv(out / "csv" / "lightcurves.csv")
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            figs["lightcurves"] = gp.plot_lightcurves(
                res, lcs, drv, bands=a.bands, ref=a.ref,
                show_driver=not a.no_driver)[0]
        if drv is not None:
            figs["fluxflux"] = gp.plot_fluxflux(res, bands=a.bands, lcs=lcs,
                                                driver=drv)[0]
    for name, fig in figs.items():
        for p in gp.save_figure(fig, out / name, a.formats):
            print("wrote", p)


if __name__ == "__main__":
    main()
