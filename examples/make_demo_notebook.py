"""Write gazelle_plot_demo.ipynb: every option of gazelle_plot, on simulated data.

    python examples/make_demo_notebook.py
    jupyter nbconvert --to notebook --execute --inplace examples/gazelle_plot_demo.ipynb
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# gazelle_plot: a tour of every option

This notebook reads the output of **Gazelle** (K. Horne's reverberation-mapping
code) into pandas, rebuilds its model light curves and makes PyROA-style
figures and a publication table.

It needs no real data: `gp.make_demo()` writes a **simulated** Gazelle run of
a made-up AGN in Gazelle's own file formats. The files are a results table
`fort.42`, the driving light curve `gzl_X.txt`, a light-curve list and 20
light curves (12 UV spectral bins and 8 filters). Replace the paths with
your own run to use the notebook on real data.
""")
code("""
%matplotlib inline
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gazelle_plot as gp

demo = gp.make_demo("demo_run")                    # full data
gap = gp.make_demo("demo_run_gap", gap=(70, 95))   # same AGN, 25 days missing
OUT = Path("demo_output"); OUT.mkdir(exist_ok=True)

gp.use_style()                  # bundled style: 8 pt serif, inward ticks
plt.rcParams["figure.dpi"] = 150
demo
""")

md("""
## 1. Reading

### 1.1 The results table
`gp.read` takes Gazelle's results table (`fort.42`, or a renamed `.out`) or a
CSV written by `to_csv`. Every block is parsed: mean/rms fluxes, the SED at
X_f, X_b and X_g, and one lag block per ROA timescale.
""")
code("""
res = gp.read(demo["results"])
res
""")
code("""
res.meta
""")
code("""
res.fluxes.head()   # faint / bright = total model flux at X_f / X_b; mean; rms
""")
code("""
res.sed.head()      # disc_faint / disc_bright = rms (X - X_g); const; sys
""")
code("""
res.lags.head()     # long format: one row per (band, ROA Delta)
""")
md("""
### 1.2 Lags and the reference band
Gazelle writes every lag relative to the driving light curve **X(t)**.
`ref=` measures the lags from a band instead: that band's lag is subtracted
from every band. Every error is kept as Gazelle gives it, the reference
band's included, since each is that band's uncertainty relative to X(t).
""")
code("""
pd.concat({"vs X(t)": res.lags_at().set_index("band")[["lag", "lag_err"]],
           "vs B": res.lags_at(ref="B").set_index("band")[["lag", "lag_err"]]},
          axis=1).tail(8)
""")
code("""
res.table(ref="B").head(3)       # one wide table: fluxes + SED + lags
""")
code("""
res.spectral().band.tolist()[:4], res.photometric().band.tolist(), res.row("z")[["mean", "rms", "lag"]]
""")
md("### 1.3 CSV export")
code("""
p = res.to_csv(OUT / "demo.csv")            # one CSV, metadata as '# key = value'
print(gp.read(p))
res.to_csv_dir(OUT / "demo_csv")            # fluxes / sed / lags .csv + meta.json
""")
md("""
### 1.4 X(t) and the input light curves
`read_lclist` reads the list Gazelle was run on (pivot, FWHM, name, file,
scale, flux type) and every light curve it names. Fluxes come out in mJy.
Pass `ebmv=` to deredden as Gazelle does.
""")
code("""
drv = gp.read_driver(demo["driver"])
lcs = gp.read_lclist(demo["lis"], ebmv=0)   # the demo has no extinction
print(drv); print(lcs)
lcs.info.head()
""")

md("""
## 2. The model
Gazelle's model is F(λ, t) = mean(λ) + rms(λ) · X(t − τ). Gazelle doesn't
write it to disk; `model_lightcurve` rebuilds it with its 1σ envelope.
`residuals` returns χ with Gazelle's extra error `sys` added in quadrature.
`check_consistency` checks that X(t) comes from the same run as the table.
`estimate_driver` rebuilds an approximate X(t) when you have only the table
and the data.
""")
code("""
print(gp.check_consistency(res, drv))
gp.model_lightcurve(res, "B", drv).head()
""")
code("""
gp.residuals(res, "B", drv, lcs["B"]).head()
""")
code("""
approx = gp.estimate_driver(res, lcs)
fig, ax = plt.subplots(figsize=(gp.PAGE_W, 1.6))
gp.plot_driver(drv, ax=ax)
ax.plot(approx.t, approx.X, color="#e2533a", lw=0.7)
ax.set_title("X(t) from Gazelle (black) and from estimate_driver (red)");
""")

md("""
## 3. Light curves
### 3.1 `plot_lightcurves`
The layout of PyROA's `Lightcurves`: X(t) on top, then for each band the
data, the model with its 1σ envelope, χ residuals, and the lag distribution
on the right.
""")
b = '["c1197", "c1785", "u", "B", "r", "z"]'
code(f"""
bands = {b}
fig, axes = gp.plot_lightcurves(res, lcs, drv, bands=bands)
""")
md("""
### 3.2 Reference band
With `ref="B"`, B's histogram is its Gaussian moved to 0, and X(t) is shifted
to B's lag.
""")
code("""
fig, axes = gp.plot_lightcurves(res, lcs, drv, bands=bands, ref="B")
""")
md("""
### 3.3 Switches
`show_driver`, `show_residuals`, `show_lags`, `show_values` (lag ± error on
the histogram) and `label_bands`.
""")
code("""
fig, axes = gp.plot_lightcurves(res, lcs, drv, bands=["u", "B", "z"], ref="B",
                                show_driver=False)
""")
code("""
fig, axes = gp.plot_lightcurves(res, lcs, drv, bands=["u", "B", "z"], ref="B",
                                show_residuals=False, show_values=True)
""")
code("""
fig, axes = gp.plot_lightcurves(res, lcs, drv, bands=["u", "B", "z"],
                                show_lags=False, label_bands=False)
""")
md("""
### 3.4 A time window: `mjd=(start, end)`
The y ranges follow the data and model inside the window. (`xlim=` sets the
axis only.)
""")
code("""
fig, axes = gp.plot_lightcurves(res, lcs, drv, bands=["c1197", "B", "z"], ref="B",
                                mjd=(60030, 60060))
""")
md("""
### 3.5 One band: `plot_lightcurve`
One journal column wide by default. It takes every option of
`plot_lightcurves`, and the light curve may be a bare DataFrame
(t, flux, err).
""")
code("""
fig, axes = gp.plot_lightcurve(res, lcs, "z", drv, ref="B")
""")
code("""
fig, axes = gp.plot_lightcurve(res, lcs["u"], "u", drv, show_driver=False,
                               mjd=(60100, 60150))
""")
md("""
### 3.6 The X(t) envelope across a gap
In the second run, 25 days have no data. X(t) and every model widen across
the gap.
""")
code("""
res_g, drv_g = gp.read(gap["results"]), gp.read_driver(gap["driver"])
lcs_g = gp.read_lclist(gap["lis"], ebmv=0)
fig, axes = gp.plot_lightcurves(res_g, lcs_g, drv_g, bands=["c1197", "B", "z"],
                                ref="B", mjd=(60050, 60115))
""")
code("""
fig, ax = plt.subplots(figsize=(gp.PAGE_W, 1.6))
ax.axvspan(60070, 60095, color="0.92", lw=0)
gp.plot_driver(drv_g, ax=ax)
gp.plot_driver(drv, ax=ax, color="#2f6fdb")      # shift= moves X(t) in time
""")

md("""
## 4. Lag spectrum: `plot_lag_spectrum`
Spectral bins are filled circles and filters open squares, as in PyROA's
`LagSpectrum`.
""")
code("""
fig, axs = plt.subplots(1, 2, figsize=(gp.PAGE_W, 2.4))
gp.plot_lag_spectrum(res, ax=axs[0])                         # vs X(t), rest frame
gp.plot_lag_spectrum(res, ax=axs[1], ref="B", color_by_band=True)
fig.subplots_adjust(wspace=0.35)
""")
code("""
fig, axs = plt.subplots(1, 2, figsize=(gp.PAGE_W, 2.4))
gp.plot_lag_spectrum(res, ax=axs[0], ref="B", rest=False, include_phot=False)
gp.plot_lag_spectrum(res, ax=axs[1], ref="B", label_bands=False, legend=False,
                     logx=False)
fig.subplots_adjust(wspace=0.35)
""")
md("""
`others=` overlays lags from any other method, such as PyROA or the CCF. Pass
a dict with `wave` (observed Å), `lag` (observed days), `err` or
`err_lo`/`err_hi`, and optionally `label`, `color`, `marker` and `mfc`.
Its lags are divided by (1 + z) when `rest=True`, and they are not shifted
by `ref`. If a table holds several ROA timescales, `delta="all"` draws one
series per timescale.
""")
code("""
phot = res.photometric()
L = res.lags_at(ref="B").set_index("band").loc[phot.band]
rng = np.random.default_rng(0)
other = dict(wave=phot["pivot"].to_numpy() * 1.02, lag=L["lag"] + rng.normal(0, 0.3, len(L)),
             err=np.full(len(L), 0.35), label="another method",
             color="#e2533a", marker="D", mfc="white")
fig, ax = plt.subplots(figsize=(gp.PAGE_W, 2.4))
gp.plot_lag_spectrum(res, ax=ax, ref="B", others=[other])
""")

md("""
## 5. Lag distributions: `plot_lag_distributions`
Each Gazelle lag ± error is drawn as a PyROA-like histogram, with the median
(solid line) and 16/84 % (dashed lines). `samples=` overlays MCMC chains,
e.g. PyROA's, as black outlines.
""")
code("""
fig, axs = gp.plot_lag_distributions(res, bands=res.photometric().band, ref="B")
""")
code("""
chains = {b: rng.normal(L.loc[b, "lag"] + 0.1, 0.8 * L.loc[b, "lag_err"], 20000)
          for b in ["u", "g", "V", "r", "i", "z"]}           # stand-in for a chain
fig, axs = gp.plot_lag_distributions(res, bands=list(chains), ref="B", ncols=3,
                                     samples=chains, samples_label="MCMC chain",
                                     show_values=True)
""")

md("""
## 6. Flux–flux: `plot_fluxflux`
F against X, as in PyROA's `FluxFlux`. The data are plotted at X(t − τ), and
lines mark X_g, X_f and X_b. Band names are off by default. Gazelle sets
X_g at the largest X where a band's flux reaches zero, so the bluest band's
line passes through zero at X_g. Each band's flux there is its constant
(host-galaxy) component.
""")
code("""
ffb = ["c1197", "c1785", "u", "B", "V", "r", "i", "z"]
fig, axs = plt.subplots(1, 2, figsize=(gp.PAGE_W, 2.8))
gp.plot_fluxflux(res, bands=ffb, lcs=lcs, driver=drv, ax=axs[0])
gp.plot_fluxflux(res, bands=ffb, ax=axs[1], label_bands=True,
                 legend=False)                          # model only, names on
fig.subplots_adjust(wspace=0.45)
""")

md("""
## 7. SED: `plot_sed`
The variable spectrum between its faint and bright states, bright − faint,
rms and the constant component. On a log scale the lowest point stays in
view, and an error bar that reaches zero runs off the bottom edge.
`total=True` shows the total model fluxes instead.
""")
code("""
fig, axs = plt.subplots(1, 3, figsize=(gp.PAGE_W, 2.4))
gp.plot_sed(res, ax=axs[0])
gp.plot_sed(res, ax=axs[1], total=True)
gp.plot_sed(res, ax=axs[2], logy=False, legend=False, rest=False)
fig.subplots_adjust(wspace=0.45)
""")

md("""
## 8. Publication table: `to_latex`
An MNRAS-ready `table` (or `table*`, or a bare `tabular`) with every value as
$v \\pm e$, rounded to the error. Choose columns from `gp.LATEX_COLUMNS`, and
set `ref=`, `rest=`, `caption=`, `label=`, `band_names=` and `sig=` as needed.
Pass `path=` to write the table to a file.
""")
code("""
print(res.to_latex(bands=res.photometric().band, ref="B",
                   path=OUT / "gazelle_table.tex"))
""")
code("""
print(list(gp.LATEX_COLUMNS))
print(res.to_latex(bands=["c1197", "c1785", "c2457", "u", "B"],
                   columns=("band", "pivot", "faint", "bright", "disc_bright", "lag"),
                   env="table*", rest=False, label="tab:uv",
                   band_names={"c1197": r"1197\\,\\AA", "c1785": r"1785\\,\\AA",
                               "c2457": r"2457\\,\\AA"}))
""")

md("""
## 9. Colours, style, saving
- `band_colors(result)` maps each band to a colour along a ramp through
  PyROA's example colours. Pass `colors=` to any plot to override it.
- `use_style(usetex=True)` switches to LaTeX text rendering.
- `save_figure(fig, stem)` writes `.pdf` and `.png`.
- `gp.COL_W` and `gp.PAGE_W` are the one-column and full-page widths, in
  inches.
- Every plot takes `ax=` or returns its axes, so it can sit in your own
  figure.
""")
code("""
cols = gp.band_colors(res)
fig, ax = plt.subplots(figsize=(gp.COL_W, 2.4))
gp.plot_lag_spectrum(res, ax=ax, ref="B", color_by_band=True,
                     colors={**cols, "z": "k"})
gp.save_figure(fig, OUT / "lag_spectrum_custom_colour", close=False)
""")
md("""
## 10. Command line
```bash
gazelle-plot demo_run/fort.42 --driver demo_run/gzl_X.txt --lis demo_run/demo.lis \\
    --ref B --latex --out demo_plots          # --no-driver drops the X(t) panel
```
""")

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                "language": "python"}
out = HERE / "gazelle_plot_demo.ipynb"
nbf.write(nb, out)
print(out)
