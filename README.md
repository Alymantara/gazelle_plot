# gazelle_plot

**Read Gazelle reverberation-mapping output into Python, and plot it in the
style of PyROA.**

[Gazelle](#acknowledgements) (Keith Horne's Fortran code) fits AGN
continuum light curves with a lamp-post-like model,
F(λ, t) = F̄(λ) + ΔF(λ) X(t − τ(λ)). It writes its results as fixed-format
text tables. `gazelle_plot`:

- reads every Gazelle output file into **pandas** DataFrames: the results
  table, the driving light curve X(t), and the light-curve list it was run
  on;
- rebuilds the **model light curves**, their 1σ envelopes and χ
  residuals, which Gazelle does not write to disk;
- makes **publication figures** in the style of
  [PyROA](https://github.com/FergusDonnan/PyROA)'s `Utils` module: light
  curves with residuals and lag distributions, lag spectrum, lag histograms,
  flux–flux diagram and SED;
- writes **CSV** files and an MNRAS-ready **LaTeX table**;
- can measure lags **relative to any band**;
- includes a **simulator** that writes a fake Gazelle run, so everything can
  be tried without data.

![light curves](docs/images/lightcurves.png)

---

## Contents

1. [Install](#install)
2. [Quick start](#quick-start)
3. [Gazelle's files and how they are read](#gazelles-files-and-how-they-are-read)
4. [Lags and the reference band](#lags-and-the-reference-band)
5. [The model, residuals and the extra variance](#the-model-residuals-and-the-extra-variance)
6. [Plots](#plots)
7. [Publication table](#publication-table)
8. [Command line](#command-line)
9. [Simulated data](#simulated-data)
10. [Style and conventions](#style-and-conventions)
11. [API reference](#api-reference)
12. [Caveats](#caveats)
13. [Tests](#tests)
14. [Acknowledgements](#acknowledgements)
15. [License](#license)

---

## Install

```bash
git clone <this repository>
cd gazelle_plot
pip install .            # or: pip install -e .  for development
```

It needs Python ≥ 3.9, numpy, pandas and matplotlib. Optional extras: pytest
for the tests, jupyter for the demo notebook, h5py to read PyROA chains.

## Quick start

```python
import gazelle_plot as gp

res = gp.read("fort.42")                    # results table (menu command O)
drv = gp.read_driver("gzl_X.txt")           # X(t) (menu command X)
lcs = gp.read_lclist("lightcurves.lis", ebmv=0.011)  # list + Gazelle's E(B-V)

res.table(ref="B")                          # one row per band, lags vs B
res.to_csv_dir("csv/")                      # fluxes / sed / lags .csv + meta.json
res.to_latex("table.tex", ref="B")          # publication table

gp.use_style()
fig, axes = gp.plot_lightcurves(res, lcs, drv, bands=["u", "B", "z"], ref="B")
gp.save_figure(fig, "lightcurves")          # lightcurves.pdf + .png
```

No Gazelle run at hand? `gp.make_demo("demo_run")` writes a simulated one;
see [Simulated data](#simulated-data).

- [`examples/gazelle_plot_demo.ipynb`](examples/gazelle_plot_demo.ipynb)
  goes through **every option**, on simulated data.
- [`examples/quickstart.py`](examples/quickstart.py) makes every figure and
  the table in one run.

---

## Gazelle's files and how they are read

| File | Written by | Reader | Returns |
|---|---|---|---|
| results table: `fort.42` (unit 42), often renamed `*.out` | menu command `O` | `gp.read` / `gp.read_out` | `GazelleResult` |
| driving light curve `gzl_X.txt` | menu command `X` | `gp.read_driver` | `Driver` |
| light-curve list `*.lis` and the light curves it names (Gazelle's *input*) | you | `gp.read_lclist(path, ebmv=0)` | `LightCurveSet` |

### The results table → `GazelleResult`

The table has three kinds of block. Some of Gazelle's column headers are
misleading, so the columns are renamed:

| block | Gazelle header | column here | meaning |
|---|---|---|---|
| fluxes | `fmn`, `fmx` | `faint`, `bright` | **total** model flux in the faint and bright states, F̄ + ΔF·X_f and F̄ + ΔF·X_b. The header says min/max, but the code writes these. |
| | `avg`, `rms` | `mean`, `rms` | F̄ and ΔF of the model F = F̄ + ΔF·X |
| SED (`Disk Xf … Xb … Xg …`) | `fnt`, `brt` | `disc_faint`, `disc_bright` | the **variable** (disc) spectrum, ΔF·(X_f − X_g) and ΔF·(X_b − X_g) |
| | `gal` | `const` | the **constant** component, F̄ + ΔF·X_g (PyROA calls it "Galaxy") |
| | `sys` | `sys` | extra error added to each band (see [below](#the-model-residuals-and-the-extra-variance)) |
| lags (`Disk lags ROA(…)`; one block per ROA timescale Δ) | `lag`, `lag/(1+z)` | `lag`, `lag_rest` | observed- and rest-frame lag in days, relative to X(t) |

> **All fluxes in the table are dereddened.** Gazelle corrects every light
> curve for Milky Way extinction when it loads them, using the E(B−V) in its
> AGN table and its own law (Seaton 1979 UV, Nandy 1975 optical, R = 3.2),
> and only then fits. So `mean` (B(λ), the mean SED), `rms` (A(λ)),
> `faint`/`bright`, `disc_faint`/`disc_bright`, `const` and `sys` are all
> in dereddened flux. X(t), X_f, X_b, X_g and the lags are unaffected,
> because the correction is a constant factor per band. To compare with
> observed photometry (e.g. the constant component against a host-galaxy
> measurement), multiply by 10^(−0.4·A_λ), with
> `A_λ = gp.extmag(pivot, ebmv)`. Data plotted against the model must be
> read with the same `ebmv` (see [below](#the-light-curve-list--lightcurveset)).

Every value column has an `_err` companion. Every table also has `band`,
`kind` (`spec` for spectral bins named `c<wavelength>`, otherwise `phot`),
`pivot`, `pivot_rest` (Å) and `fwhm` (Å). X_f, X_b and X_g are stored in
`meta`.

```python
res = gp.read("fort.42")
res                       # GazelleResult(Demo AGN, z=0.03, ROA(C 2.0), 20 bands, lags at Delta = [2.0])
res.meta                  # agn, z, roa_shape, roa_delta, Xf, Xb, Xg, deltas, source_file
res.fluxes, res.sed       # DataFrames, one row per band
res.lags                  # long format: one row per (band, Delta)
res.deltas, res.bands     # ROA timescales present, band names
res.lags_at(delta=None, ref=None)   # lags at one Delta (default: the run's own)
res.table(delta=None, ref=None)     # everything in one wide table
res.row("B")              # one band as a Series
res.spectral(), res.photometric()   # table split by kind
res.to_csv("gazelle.csv")           # one wide CSV, metadata as '# key = value'
res.to_csv_dir("csv/")              # fluxes.csv, sed.csv, lags.csv, meta.json
gp.read("gazelle.csv")              # reads either format back
```

### X(t) → `Driver`

```python
drv = gp.read_driver("gzl_X.txt")
drv.t, drv.X, drv.X_err   # numpy arrays; drv.data is the DataFrame
drv(t, lag)               # X(t - lag), interpolated
drv.to_csv("driver.csv")
```

X(t) is normalised to mean 0 and rms 1 over the data. `X_err` is its 1σ
uncertainty. It is small where the data constrain X(t) and grows across
gaps ([figure](#plots)).

### The light-curve list → `LightCurveSet`

Each line of a `.lis` list is
`pivot(Å) bandwidth(Å) name file [scale] [type]`. The file path is relative
to the list. `type` is `MJY`, `FNU`, `FLAM` or `ABMAG`, and every flux is
converted to mJy. Each light-curve file has columns time, flux and error;
`#` and `!` start comments.

```python
lcs = gp.read_lclist("lightcurves.lis", ebmv=0.011, bands=None)   # Gazelle's E(B-V)
lcs["B"]                  # DataFrame t, flux, err (mJy)
lcs.info                  # pivot, fwhm, band, file, scale, ftype
lcs.curves                # dict band -> DataFrame
lcs.to_csv("lightcurves.csv")
```

Gazelle dereddens the data for Milky Way extinction with its own law
(Seaton 1979 in the UV, Nandy 1975 table in the optical, R = 3.2), using the
E(B−V) in its AGN table. Pass the same `ebmv=` so the data match the fitted
fluxes. `gp.extmag(wave, ebmv)` is that law.

> **Bandwidth.** Gazelle's prompt calls column 2 an rms width, but the code
> uses it as a FWHM (σ = FWHM / √(8 ln 2)). It is kept as `fwhm` here.

---

## Lags and the reference band

Gazelle writes every lag **relative to the driving light curve X(t)**. The
zero point of X(t) is arbitrary. Gazelle's `0` menu command ("lag-0
reference band") changes only the lags shown in the menu, not the table it
writes.

Any function that shows lags takes `ref=`:

```python
res.lags_at(ref="B")      # lag - lag(B) for every band
res.table(ref="B")
gp.plot_lightcurves(res, lcs, drv, ref="B")
gp.plot_lightcurve(res, lcs, "z", drv, ref="B")
gp.plot_lag_spectrum(res, ref="B")
gp.plot_lag_distributions(res, ref="B")
res.to_latex(ref="B")
```

The reference band's lag is subtracted from every band. **Every error is
kept as Gazelle gives it, the reference band's included.** Each is that
band's uncertainty relative to X(t), and Gazelle writes no covariances.
The reference band therefore appears at τ = 0 with its own error: a
Gaussian centred on 0 in the histograms, and a point at 0 with its error bar
in the lag spectrum.

In the light-curve figure, `ref=` also shifts the X(t) panel by the reference
band's lag, so X(t) lines up with that band ("Driver X(t), at the lag of B").
The model curves use the absolute lags, so they don't change.

---

## The model, residuals and the extra variance

```python
m   = gp.model_lightcurve(res, "B", drv)          # t, model, err
r   = gp.residuals(res, "B", drv, lcs["B"])       # t, flux, err (inflated), model, chi
ff  = gp.fluxflux_points(res, "B", drv, lcs["B"]) # X at the data times, flux, err
ok  = gp.check_consistency(res, drv)              # same run? (ROA, time range)
est = gp.estimate_driver(res, lcs)                # approximate X(t) from table + data
```

**How Gazelle evaluates its model, and how it is rebuilt here.** The
light-curve model, the χ residuals and the flux–flux points follow
`gazelle.for` step by step. Gazelle's model changed on 2026-04-24 (its
`xtmt` switch), so `gazelle_plot` rebuilds either version:

| `method=` | Gazelle version | model at a data time t | X(t) built from |
|---|---|---|---|
| `"gazelle"` (default) | current, 2026-04-24 on | F̄ + ΔF·x̃(t − τ) | data at t − τ |
| `"gazelle_dxdt"` | before 2026-04-24 | F̄ + ΔF·[x̃(t) − τ·dX/dt] | data at t (no shift) |
| `"shift"` | neither | F̄ + ΔF·X(t − τ), interpolated | — |

In both Gazelle versions:
- x̃ is not an interpolation of the X file. Gazelle smooths the X(t) grid
  once more with the ROA window (same shape and Δ) at the time where the
  model is evaluated.
- Times are single precision, as in Gazelle.
- σ_sys is the maximum-likelihood excess rms of the residuals. The current
  version fits it about the full model; the older one fits it about the
  zero-lag model F̄ + ΔF·x̃(t).

**Which version made my run?** The output files don't say. Use
`gp.rebuild_sys(res, band, drv, lcs[band], method=…)`: the right method
reproduces the table's `sys` to its printed precision in every band, and the
wrong one doesn't. On the same NGC 4051 data, each method matched its own
Gazelle version exactly. `method="shift"` doesn't match either version: its
σ_sys comes out 10–25 % low and χ²/N ≈ 0.75.

`gp.roa(t, d, s, tf, shape, delta)` is Gazelle's running optimal average,
and `gp.gazelle_x` returns x̃(t), σ_X and dX/dt.

**Model envelope.** The 1σ envelope combines the X(t) uncertainty with the
errors on F̄ and ΔF: σ² = (ΔF·σ_X)² + σ_F̄² + (X·σ_ΔF)².

**Dereddening matters for χ.** Gazelle dereddens the data with the E(B−V)
in its AGN table, so the light curves must be read with the same value:
`read_lclist(path, ebmv=…)`. If `ebmv` is left out, the data are not
dereddened and the plots warn. For NGC 4051 (E(B−V) = 0.011) that offset
alone moves every χ by −1 to −2.5. Pass `ebmv=0` when Gazelle used none.

**Extra variance (`sys`).** Gazelle fits an extra error σ_sys for each band,
added in quadrature to the data errors. It is the `sys` column. In
`gazelle_plot` it is used as follows:

- **Light-curve plots:** each data error bar is √(σ_i² + σ_sys²).
- **χ residual panels:** χ = (F − model) / √(σ_i² + σ_sys²). Pass
  `residuals(..., add_sys=False)` to get χ from the data errors alone.
- **Flux–flux plot:** the data error bars include σ_sys.
- **Tables:** `sys ± sys_err` appears in `res.sed`, `res.table()`, the CSV
  files and, by default, in the LaTeX table (σ_sys column).

**When X(t) is missing or from another run.** `check_consistency` warns
when X(t) doesn't match the table, for example a different ROA width or
time range. `estimate_driver` then rebuilds an approximate X(t) from the
table and the data: each point gives (F − F̄)/ΔF at t − τ, and these are
averaged with a Gaussian window. For exact models, run the `X` command in
the same Gazelle session as `O`.

---

## Plots

```python
gp.use_style()      # bundled style; gp.use_style(usetex=True) for LaTeX text
```

Every function returns `(fig, axes)` and can draw into an `ax=` you supply,
so Gazelle panels can sit in your own figures (e.g. next to PyROA's).
`gp.save_figure(fig, "name")` writes `name.pdf` and `name.png`.

### Light curves: `plot_lightcurves`, `plot_lightcurve`

The layout of PyROA's `Lightcurves`:
- X(t) on top;
- one row per band: data, model with its grey 1σ envelope, and χ residuals;
- the lag distribution of each band on the right, with the median (solid
  line) and 16/84 % (dashed lines).

| option | default | effect |
|---|---|---|
| `bands` | all | bands and their order |
| `ref` | `None` | lags relative to this band; X(t) shifted to its lag |
| `mjd=(start, end)` | all | time window; y ranges follow the data and model inside it |
| `xlim` | data range | x-axis limits only |
| `show_driver` | `True` | X(t) panel |
| `show_residuals` | `True` | χ panels |
| `show_lags` | `True` | lag histograms on the right |
| `show_values` | `False` | lag ± error printed on each histogram |
| `label_bands` | `True` | band names in the panels |
| `lag_range` | auto | x range of the histograms |
| `colors` | `band_colors(res)` | dict band → colour |
| `delta` | run's own | ROA timescale of the lags |
| `width`, `panel_height`, `width_ratios` | full page | figure size |

`plot_lightcurve(res, lcs, band, drv, ...)` draws **one band**, sized for
one journal column. It takes all the options above, and `lcs` may be a bare
DataFrame (t, flux, err).

<p>
<img src="docs/images/lightcurve_single.png" width="45%">
<img src="docs/images/gap.png" width="53%">
</p>

*Left: one band, lags vs B. Right: the X(t) and model envelopes widen across
a 25-day gap in the data (`mjd=` window).*

### Lag spectrum: `plot_lag_spectrum`

![lag spectrum](docs/images/lag_spectrum.png)

Lag against wavelength, as in PyROA's `LagSpectrum`. Spectral bins are
filled circles, filters open squares named along the top. The zero line is
dashed, and a dotted vertical line marks the reference band.

| option | default | effect |
|---|---|---|
| `ref` | `None` | lags relative to this band |
| `rest` | `True` | rest-frame lags and wavelengths |
| `delta` | run's own | ROA timescale, or `"all"` for one series per timescale |
| `include_phot` | `True` | show filters |
| `color_by_band` | `False` | colour points by band (else black) |
| `others` | `None` | comparison sets (below) |
| `label_bands`, `legend` | `True` | band names, legend |
| `logx`, `xlim`, `ref_wave` | | axis and reference-line options |

`others=` takes a list of dicts, one per comparison set (PyROA, CCF, …).
Each dict has:
- `wave`: observed Å;
- `lag`: observed d;
- `err`, or `err_lo` and `err_hi`;
- optionally `label`, `color`, `marker` and `mfc`.

These lags are divided by (1 + z) when `rest=True`. They are **not** shifted
by `ref`, so give them on the same reference.

### Lag distributions: `plot_lag_distributions`

![lag distributions](docs/images/lag_distributions.png)

Each Gazelle lag ± error is drawn as a PyROA-like histogram, with the median
(solid line) and 16/84 % (dashed lines). `samples={band: array}` overlays
MCMC chains, e.g. PyROA's, as outlines. Options: `ref`, `bands`, `ncols`,
`lag_range`, `rest`, `show_values` (off), `legend`, `samples_label`.

### Flux–flux: `plot_fluxflux`

![flux-flux](docs/images/fluxflux.png)

F against X for each band, as in PyROA's `FluxFlux`, with the model line and
its 1σ band. With `lcs=` and `driver=`, the data are plotted at the driver value Gazelle uses for them
(x̃(t − τ) for the current Gazelle; `method=` as above).
Vertical lines mark X_g, X_f and X_b. As in Gazelle, X_g is the largest X at
which a band's flux reaches zero, so the bluest band's line passes through
zero there; each band's flux at X_g is its constant component. Band names are off by
default: `label_bands=True` turns them on, and `legend=False` drops the
legend.

### SED: `plot_sed`

![SED](docs/images/sed.png)

The variable spectrum between its faint and bright states (grey band),
bright − faint, rms (dashed) and the constant component (red). With
`total=True`, the total model fluxes in the faint, bright and mean states
are shown instead.

On a log scale, the y range always includes the lowest photometric point. An
error bar that reaches zero runs off the bottom edge, and a non-positive
value is drawn as an upper-limit arrow. Other options: `rest`,
`include_phot`, `logx`, `logy`, `xlim`, `ylim`, `legend`.

### X(t): `plot_driver`

`plot_driver(drv, ax=None, color="k", xlim=None, shift=0.0)` draws X(t) with
its 1σ envelope; `shift` moves it in time.

---

## Publication table

```python
tex = res.to_latex(path="table.tex", ref="B")
```

```latex
\begin{table}
  \centering
  \caption{Gazelle results for Demo AGN (ROA C, $\Delta = 2$\,d). ...}
  \label{tab:gazelle}
  \begin{tabular}{lcccccc}
    \hline
    Band & $\lambda_{\rm pivot}$ & $\bar F$ & $\Delta F$ & $F_{\rm const}$ & $\sigma_{\rm sys}$ & $\tau - \tau_{B}$ \\
     & (\AA) & (mJy) & (mJy) & (mJy) & (mJy) & (d) \\
    \hline
      $u$ & 3540 & $13.694 \pm 0.010$ & $2.141 \pm 0.019$ & $2.99 \pm 0.05$ & $0.053 \pm 0.005$ & $-0.53 \pm 0.19$ \\
      ...
```

Each value is rounded to its error: one significant figure, or two when the
error starts with a 1. `sig=2` always keeps two.

| option | default | effect |
|---|---|---|
| `columns` | `band, pivot, mean, rms, const, sys, lag` | any keys of `gp.LATEX_COLUMNS`: `band pivot fwhm faint bright mean rms disc_faint disc_bright const sys lag` |
| `bands` | all, blue to red | rows and their order |
| `ref` | `None` | lags relative to this band (stated in the caption) |
| `rest` | `True` | rest- or observed-frame lags |
| `delta` | run's own | ROA timescale |
| `env` | `"table"` | `"table*"` for full width; `None` for the `tabular` only |
| `caption`, `label` | generated, `tab:gazelle` | |
| `band_names` | | dict band → label, e.g. `{"c1340": r"1340\,\AA"}`; filters are set in italics |
| `notes` | `True` | explain the columns in the generated caption |
| `path` | | also write to this file |
| `ebmv` | `None` | Gazelle's E(B−V), quoted in the caption; the caption always states that the fluxes are dereddened |

The output compiles with plain LaTeX (no extra packages), and works with
the MNRAS class.

---

## Command line

```bash
gazelle-plot fort.42 --driver gzl_X.txt --lis lightcurves.lis --ebmv 0.011 \
    --ref B --latex --out gazelle_plots
```

Without installing, run `PYTHONPATH=src python -m gazelle_plot.cli …`.
This writes `csv/` (fluxes, sed, lags, driver, light curves), `table.tex`
and every figure as PDF and PNG.

With `--lis` and `--driver`, it also prints σ_sys rebuilt from the residuals
next to Gazelle's table value. They match when `--ebmv` and `--method` are
the ones Gazelle used, so a mismatch flags a wrong E(B−V) or the wrong
Gazelle version.

| option | effect |
|---|---|
| `--driver` | X(t) file: adds the X(t), light-curve and flux–flux-with-data figures |
| `--lis` | light-curve list |
| `--ebmv` | Milky Way E(B−V) Gazelle dereddened with (from its AGN table). Gazelle doesn't write it to its output, so give it with `--lis`, or `0` if Gazelle used none. Without it, the plots warn and χ is offset |
| `--method` | `gazelle` (current Gazelle, default), `gazelle_dxdt` (Gazelle before 2026-04-24) or `shift` |
| `--bands` | bands for the multi-panel figures |
| `--ref` | reference band for the lags |
| `--no-driver` | drop the X(t) panel from the light-curve figure |
| `--obs` | observed frame |
| `--latex` | also write `table.tex` |
| `--formats` | default `pdf png` |
| `--out` | output folder |

---

## Simulated data

```python
paths = gp.make_demo("demo_run", gap=None, seed=3)
# {'outdir': ..., 'results': .../fort.42, 'driver': .../gzl_X.txt, 'lis': .../demo.lis}
```

`make_demo` writes a fake Gazelle run of a made-up AGN in Gazelle's own
formats:
- the results table, X(t), a light-curve list, and 20 light curves (12 UV
  spectral bins and 8 filters, u to Y);
- X(t) is a damped random walk;
- lags follow τ = τ₀ (λ/λ₀)^{4/3}, relative to X(t);
- a constant component rises to the red; as in Gazelle, X_g is set where
  the bluest band's flux reaches zero;
- the data have noise plus an extra σ_sys;
- `gap=(start, end)` (days) removes a stretch of data, and X(t) is given a
  wider envelope across it.

Every number is simulated. Use it to try the package, for tests, or as a
template for the file formats.

---

## Style and conventions

- **Style file:** `gazelle_pyroa.mplstyle`, applied with `gp.use_style()`;
  `gp.style_path()` gives its path. It sets serif text, inward ticks on all
  four sides, minor ticks and frameless legends.
- **Text** is 8 pt, the caption size of a journal page, so figures are
  drawn at their printed size: `gp.COL_W` = 3.32 in (one MNRAS column) or
  `gp.PAGE_W` = 6.97 in (full page).
- **Legends** sit above the axes, not on the data.
- **Axis labels** follow ISO "quantity / unit", e.g. `τ / d`,
  `F_ν / mJy`, `Rest wavelength / Å`.
- **Colours:** `gp.band_colors(res)` places the bands along a ramp through
  PyROA's example band colours, blue to brown. Pass `colors={band: colour}`
  to override.
- **Times** are kept exactly as in the files (Gazelle uses the times of the
  input light curves).

---

## API reference

**Reading**
- `read(path)` reads a `.out`/`fort.42` or CSV file into a `GazelleResult`;
  `read_out` and `read_csv` read one format each.
- `read_driver(path)` returns a `Driver`.
- `read_lclist(path, ebmv=0, bands=None)` returns a `LightCurveSet`.
- `extmag(wave, ebmv)` is Gazelle's Milky Way extinction (magnitudes).
- `COLUMN_NAMES` maps Gazelle's headers to the column names used here.

**GazelleResult**
- Attributes: `fluxes`, `sed`, `lags`, `meta`, `z`, `deltas`, `bands`.
- Methods:
  - `lags_at(delta, ref)`, `table(delta, ref)`, `row(band)`, `spectral()`,
    `photometric()`, `lag_reference()`;
  - `to_csv(path)`, `to_csv_dir(dir)`, `to_latex(path, ...)`.

**Model**
- `model_lightcurve(res, band, drv, t=None)` → t, model, err.
- `residuals(res, band, drv, lc, add_sys=True)` → t, flux, err, model, chi.
- `fluxflux_points(res, band, drv, lc)` and `fluxflux_line(res, band, x)`.
- `check_consistency(res, drv)` → bool.
- `estimate_driver(res, lcs, width=None, step=0.5)` → `Driver`.

**Plots**: `plot_lightcurves`, `plot_lightcurve`, `plot_lag_spectrum`,
`plot_lag_distributions`, `plot_fluxflux`, `plot_sed`, `plot_driver`.

**Helpers**: `use_style(usetex=False)`, `style_path()`, `band_colors(res)`,
`pick_bands(res, n)`, `save_figure(fig, stem, formats)`, `COL_W`, `PAGE_W`.

**Demo**: `make_demo(outdir, gap=None, seed=3, ...)`.

---

## Caveats

- **Run X in the same session as O.** If the X(t) file comes from another
  run (different ROA width, data or iteration), the rebuilt models won't
  match the table; `check_consistency` warns about this.
- **The light-curve list must be the one used for the fit.** If a file it
  names has changed since, the data won't sit on the model.
- **Time labels.** Some Gazelle versions label X(t)'s time column
  "MJD − 2400000" even when the input times are MJD. Times are kept as they
  are in the file.
- **No covariances.** Gazelle gives each lag's error relative to X(t) only,
  so a lag difference with error √(σ₁² + σ₂²) is an upper bound when the
  lags are correlated.
- **σ_X across seasonal gaps.** Gazelle's X(t) uncertainty comes from the
  ROA weights. Far from any data it grows roughly as √cosh(gap/Δ), so a
  100-day gap with Δ = 2 d gives σ_X of order 10⁴–10⁵, whereas X(t) itself
  has rms 1 by construction. The panels take their y range from the data,
  X(t) and the model curve, and the envelope is drawn as written. Where
  X(t) is unconstrained it runs off the panel. `plot_driver(ylim=None)`
  autoscales to the envelope instead.
- **Lag histograms** are drawn from Gazelle's lag ± error, since Gazelle
  doesn't sample the lags. They are Gaussians, not posteriors.

## Tests

```bash
pip install pytest
pytest tests
```

## Acknowledgements

- **Gazelle** was written by Keith Horne (University of St Andrews).
  `gazelle_plot` only reads its output; it does not include or replace
  Gazelle.
- The figure layouts follow **PyROA** (Donnan, Horne & Hernández Santisteban
  2021, MNRAS, 508, 5449; https://github.com/FergusDonnan/PyROA).

Please cite these works when you use the figures in a publication.

## License

MIT; see [LICENSE](LICENSE).
