"""
Quick start: simulate a Gazelle run, read it, write CSVs, a LaTeX table and
every figure.

    python examples/quickstart.py [outdir]

Replace the three paths in ``demo`` with your own Gazelle files
(fort.42 from the O command, gzl_X.txt from the X command, and the .lis list
you ran Gazelle on) to do the same for real data.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import gazelle_plot as gp

out = Path(sys.argv[1] if len(sys.argv) > 1 else "quickstart_output")
demo = gp.make_demo(out / "demo_run")                 # simulated data
gap = gp.make_demo(out / "demo_run_gap", gap=(70, 95))

res = gp.read(demo["results"])
drv = gp.read_driver(demo["driver"])
lcs = gp.read_lclist(demo["lis"], ebmv=0)   # the demo has no extinction
print(res)
res.to_csv_dir(out / "csv")
res.to_latex(out / "table.tex", bands=res.photometric().band, ref="B")

gp.use_style()
bands = ["c1197", "c1785", "u", "B", "r", "z"]
figs = {
    "lightcurves": gp.plot_lightcurves(res, lcs, drv, bands=bands, ref="B")[0],
    "lightcurve_single": gp.plot_lightcurve(res, lcs, "z", drv, ref="B")[0],
    "lag_spectrum": gp.plot_lag_spectrum(res, ref="B", color_by_band=True)[0],
    "lag_distributions": gp.plot_lag_distributions(
        res, bands=res.photometric().band, ref="B")[0],
    "fluxflux": gp.plot_fluxflux(res, bands=["c1197", "c1785", "u", "B", "V",
                                             "r", "i", "z"],
                                 lcs=lcs, driver=drv)[0],
    "sed": gp.plot_sed(res)[0],
    "gap": gp.plot_lightcurves(gp.read(gap["results"]),
                               gp.read_lclist(gap["lis"], ebmv=0),
                               gp.read_driver(gap["driver"]),
                               bands=["c1197", "B", "z"], ref="B",
                               mjd=(60050, 60115))[0],
}
for name, fig in figs.items():
    for p in gp.save_figure(fig, out / name, formats=("png",)):
        print("wrote", p)
