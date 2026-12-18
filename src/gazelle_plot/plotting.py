"""
Plots of Gazelle output in the style of PyROA's ``Utils`` module
(Lightcurves, LagSpectrum, FluxFlux and its SED panel), adapted to caption-size
text (8 pt), legends kept off the data, and ISO "quantity / unit" labels.

Every function returns ``(fig, ax)`` or ``(fig, axes)`` and draws on a
supplied axis where that makes sense, so Gazelle and PyROA results can be put
side by side on one figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib import gridspec

import warnings

from . import model as _model


def _check_ebmv(lcs):
    """Gazelle dereddens the light curves with the E(B-V) of its AGN table;
    data read without it sit below the model and every chi is offset."""
    meta = getattr(lcs, "meta", {})
    if "ebmv" in meta and meta["ebmv"] is None:
        warnings.warn("light curves were read without ebmv=, but Gazelle "
                      "dereddens with its AGN table's E(B-V): read them with "
                      "read_lclist(..., ebmv=<Gazelle's value>) or the data "
                      "and chi residuals are offset from the model.",
                      stacklevel=3)

__all__ = ["use_style", "style_path", "band_colors", "plot_driver",
           "plot_lightcurves", "plot_lightcurve", "plot_lag_spectrum", "plot_lag_distributions",
           "plot_fluxflux", "plot_sed", "save_figure", "pick_bands",
           "COL_W", "PAGE_W"]

COL_W, PAGE_W = 3.32, 6.97                # MNRAS column / page width (in)
_STYLE = Path(__file__).with_name("style") / "gazelle_pyroa.mplstyle"
_AA = r"\mathrm{\AA}"


# ─────────────────────────────────────────────────────────────────────────────
#  Style and colours
# ─────────────────────────────────────────────────────────────────────────────
def style_path() -> str:
    """Path of the bundled matplotlib style file."""
    return str(_STYLE)


def use_style(usetex: bool = False):
    """Apply the PyROA-like style (8 pt serif, inward ticks on all sides).
    ``usetex=True`` switches to LaTeX with Times (newtx), as in the paper."""
    plt.style.use(style_path())
    if usetex:
        plt.rcParams.update({
            "text.usetex": True,
            "text.latex.preamble":
                r"\usepackage[T1]{fontenc}\usepackage{newtxtext,newtxmath}"})


# the band colours of PyROA's Utils examples (u ... z), as a ramp
PYROA_COLORS = ["#0652DD", "#1289A7", "#006266", "#A3CB38", "#F79F1F",
                "#EE5A24", "#8B2500"]


def band_colors(result, cmap=None, lo=0.0, hi=1.0) -> dict:
    """Band -> colour, ordered in log wavelength along ``cmap`` (default: a
    ramp through PyROA's example band colours, blue to brown)."""
    from matplotlib.colors import LinearSegmentedColormap
    if cmap is None:
        cmap = LinearSegmentedColormap.from_list("pyroa", PYROA_COLORS)
    t = result.fluxes if len(result.fluxes) else result.lags
    t = t.drop_duplicates("band")
    lw = np.log10(t["pivot"].to_numpy(float))
    s = (lw - lw.min()) / max(np.ptp(lw), 1e-9)
    cm = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    return {b: cm(lo + (hi - lo) * v) for b, v in zip(t["band"], s)}


def pick_bands(result, n_spec=4, include_phot=True) -> list:
    """A short list of bands for multi-panel plots: ``n_spec`` spectral bins
    spread evenly in log wavelength plus all photometric bands."""
    t = result.table()
    s, p = t[t["kind"] == "spec"], t[t["kind"] == "phot"]
    out = []
    if len(s) and n_spec:
        lw = np.log10(s["pivot"].to_numpy())
        for target in np.linspace(lw.min(), lw.max(), n_spec):
            b = s["band"].iloc[int(np.argmin(np.abs(lw - target)))]
            if b not in out:
                out.append(b)
    if include_phot:
        out += list(p["band"])
    return out


def save_figure(fig, stem, formats=("pdf", "png"), close=True) -> list:
    """Save ``fig`` as <stem>.<fmt> for each format; returns the paths."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in formats:
        p = stem.with_suffix(f".{ext}")
        fig.savefig(p)
        out.append(p)
    if close:
        plt.close(fig)
    return out


def _legend_above(ax, ncol=3, **kw):
    """Legend in the margin above the axes, never on the data."""
    h, l = ax.get_legend_handles_labels()
    if not h:
        return None
    return ax.legend(h, l, loc="lower left", bbox_to_anchor=(0.0, 1.01),
                     ncol=ncol, borderaxespad=0.0, handletextpad=0.4, **kw)


def _spread(y, gap):
    """Shift sorted label positions apart by at least ``gap``."""
    y = np.asarray(y, float)
    o = np.argsort(y)
    ys = y[o].copy()
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    out = np.empty_like(ys)
    out[o] = ys
    return out


def _wave_axis(ax, lo, hi, logx=True):
    if logx:
        ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    cand = [1000, 1200, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 7000,
            8000, 10000, 12000]
    ticks = [c for c in cand if lo <= c <= hi]
    if logx and len(ticks) > 7:
        ticks = [c for c in ticks if c in (1000, 1500, 2000, 3000, 5000,
                                           7000, 10000)]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"{v:.0f}"))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())


def _wlabel(rest):
    return (rf"Rest wavelength / ${_AA}$" if rest
            else rf"Observed wavelength / ${_AA}$")


def _band_tex(b):
    """Band label for text: c1135 -> '1135 Å'; filters in italics."""
    if b.startswith("c") and b[1:].replace(".", "").isdigit():
        return rf"{b[1:]} ${_AA}$"
    return rf"${b}$" if len(b) <= 2 else b


# ─────────────────────────────────────────────────────────────────────────────
#  Driving light curve
# ─────────────────────────────────────────────────────────────────────────────
def _driver_ylim(t, X, xlim=None):
    """y range of the X(t) panel from the X(t) curve itself (not from its
    envelope): where no data constrain X(t), e.g. in seasonal gaps, Gazelle's
    sigma_X grows without bound, and an envelope-based range would squash the
    curve flat. The envelope is drawn as given and runs off the panel there."""
    w = np.ones(len(t), bool) if xlim is None else \
        (t >= xlim[0]) & (t <= xlim[1])
    if not w.any():
        return None
    lo, hi = float(np.min(X[w])), float(np.max(X[w]))
    r = max(hi - lo, 0.5)
    return lo - 0.25 * r, hi + 0.35 * r


def plot_driver(driver, ax=None, color="k", xlim=None, shift=0.0,
                ylim="curve"):
    """X(t) with its 1-sigma envelope (PyROA's grey band and line).
    ``shift`` (d) moves X(t) later in time, e.g. by a reference band's lag.
    ``ylim``: "curve" (default) sets the y range from X(t) itself, so an
    envelope that blows up where no data constrain X(t) (seasonal gaps) runs
    off the panel instead of flattening the curve; None leaves matplotlib's
    autoscale (includes the envelope); or a (lo, hi) tuple."""
    if ax is None:
        _, ax = plt.subplots(figsize=(PAGE_W, 1.4))
    t, X, e = driver.t + shift, driver.X, driver.X_err
    ax.fill_between(t, X - e, X + e, color="0.45", alpha=0.6, lw=0, zorder=1)
    ax.plot(t, X, color=color, lw=0.5, zorder=2)
    ax.axhline(0, color="0.5", ls="--", lw=0.6, zorder=0)
    ax.set_ylabel(r"$X(t)$")
    ax.set_xlabel("MJD")
    if xlim is not None:
        ax.set_xlim(*xlim)
    if isinstance(ylim, str) and ylim == "curve":
        yl = _driver_ylim(t, X, xlim)
        if yl is not None:
            ax.set_ylim(*yl)
    elif ylim is not None:
        ax.set_ylim(*ylim)
    return ax.figure, ax


# ─────────────────────────────────────────────────────────────────────────────
#  Light curves + model + residuals + lag distribution  (PyROA Lightcurves)
# ─────────────────────────────────────────────────────────────────────────────
def _gauss_hist(ax, mu, sig, color, n=20000, bins=50, seed=0, xr=None):
    rng = np.random.default_rng(seed)
    s = rng.normal(mu, sig, n)
    ax.hist(s, bins=bins, range=xr, color=color, histtype="stepfilled",
            density=True, lw=0)
    for q, ls in ((50, "-"), (16, "--"), (84, "--")):
        ax.axvline(np.percentile(s, q), color="k", ls=ls, lw=0.7)


def plot_lightcurves(result, lcs, driver=None, bands=None, delta=None,
                     ref=None, colors=None, show_driver=True,
                     show_residuals=True, show_lags=True, show_values=False,
                     label_bands=True, xlim=None, mjd=None, lag_range=None,
                     width=PAGE_W, panel_height=0.95, width_ratios=(5, 1),
                     method="gazelle"):
    """
    PyROA ``Lightcurves`` figure for Gazelle: one row per band with the data,
    the Gazelle model and its 1-sigma envelope, normalised residuals (chi)
    beneath, and the lag distribution (Gaussian, lag ± error) on the right.
    An X(t) panel goes on top when ``driver`` is given.

    result : GazelleResult; lcs : LightCurveSet (in the same units/dereddening
    as Gazelle used, see ``read_lclist``); driver : Driver or None (without it
    no model is drawn); bands : list (default ``pick_bands``).
    ref : reference band; lags (histograms) are measured from it and the X(t)
        panel is shifted by its lag, so X lines up with that band. The model
        curves do not change. Default: lags as Gazelle wrote them.
    show_driver : draw the X(t) panel (needs ``driver``; the model is still
        drawn when False). show_values : print lag ± error on the histograms.
    label_bands : band names in the panels.
    mjd : (start, end) time window to show; the y ranges follow the data
        and model inside it. ``xlim`` sets the axis alone.
    method : which Gazelle model to rebuild: "gazelle" (current Gazelle,
        x~(t - tau); default), "gazelle_dxdt" (Gazelle before 2026-04-24,
        x~(t) - tau dX/dt) or "shift" (interpolated X(t - tau)); see
        ``model_lightcurve``. ``rebuild_sys`` tells which one made a run.
    """
    bands = list(bands) if bands is not None else [
        b for b in pick_bands(result) if b in lcs.curves]
    colors = colors or band_colors(result)
    if driver is not None:
        _model.check_consistency(result, driver)
    L = result.table(delta, ref).set_index("band")
    shift = 0.0
    if ref is not None:
        shift = float(result.row(ref, delta)["lag"])

    if lag_range is None:
        lo = min(L.loc[b, "lag"] - 4 * L.loc[b, "lag_err"] for b in bands)
        hi = max(L.loc[b, "lag"] + 4 * L.loc[b, "lag_err"] for b in bands)
        lag_range = (min(lo, -0.5), max(hi, 0.5))

    _check_ebmv(lcs)
    if mjd is not None:
        xlim = tuple(mjd)
    if xlim is None:
        ts = np.concatenate([lcs[b]["t"].to_numpy() for b in bands])
        pad = 0.03 * np.ptp(ts)
        xlim = (ts.min() - pad, ts.max() + pad)

    top = show_driver and driver is not None
    nrow = len(bands) + int(top)
    ratios = ([0.7] if top else []) + [1.0] * len(bands)
    fig = plt.figure(figsize=(width, panel_height * sum(ratios) + 0.5))
    outer = gridspec.GridSpec(nrow, 2, figure=fig, hspace=0.0, wspace=0.0,
                              width_ratios=list(width_ratios) if show_lags
                              else [5, 0.001],
                              height_ratios=ratios)
    axes = {"lc": {}, "res": {}, "lag": {}}
    first_lc = None
    if top:
        axd = fig.add_subplot(outer[0, 0])
        plot_driver(driver, ax=axd, xlim=xlim, shift=shift)
        axd.set_xlabel("")
        axd.tick_params(labelbottom=False)
        if label_bands:
            txt = (r"Driver $X(t)$" if ref is None else
                   rf"Driver $X(t)$, at the lag of {_band_tex(ref)}")
            axd.text(0.012, 0.9, txt, transform=axd.transAxes, va="top",
                     ha="left")
        axes["driver"] = axd
        first_lc = axd
        if show_lags:
            axt = fig.add_subplot(outer[0, 1])
            axt.axis("off")
            axt.text(0.5, 0.1, r"Lag $\tau$ / d" if ref is None else
                     rf"Lag vs {_band_tex(ref)} / d", ha="center",
                     va="bottom", transform=axt.transAxes)

    for k, b in enumerate(bands):
        row = k + int(top)
        lc, col = lcs[b], colors.get(b, "k")
        r = L.loc[b]
        if show_residuals and driver is not None:
            sub = gridspec.GridSpecFromSubplotSpec(
                3, 1, subplot_spec=outer[row, 0], hspace=0.0)
            ax1 = fig.add_subplot(sub[:2, 0], sharex=first_lc)
            ax2 = fig.add_subplot(sub[2, 0], sharex=ax1)
        else:
            ax1 = fig.add_subplot(outer[row, 0], sharex=first_lc)
            ax2 = None
        first_lc = first_lc or ax1
        sys = float(r.get("sys", 0.0)) if np.isfinite(r.get("sys", np.nan)) \
            else 0.0
        err = np.sqrt(lc["err"] ** 2 + sys ** 2)
        ax1.errorbar(lc["t"], lc["flux"], yerr=err, ls="none", marker="o",
                     ms=1.6, mfc=col, mec="k", mew=0.25, ecolor=col,
                     elinewidth=0.5, zorder=3)
        inw = (lc["t"] >= xlim[0]) & (lc["t"] <= xlim[1])
        fl = lc["flux"][inw] if mjd is not None and inw.any() else lc["flux"]
        y0, y1 = fl.min(), fl.max()
        if driver is not None:
            m = _model.model_lightcurve(result, b, driver, delta=delta,
                                        method=method)
            ax1.fill_between(m["t"], m["model"] - m["err"],
                             m["model"] + m["err"], color="0.45", alpha=0.6,
                             lw=0, zorder=1)
            ax1.plot(m["t"], m["model"], color="k", lw=0.6, zorder=2)
            if mjd is not None:
                # range from the data and the model curve, not its envelope
                # (which is unbounded where X(t) is unconstrained)
                mw = (m["t"] >= xlim[0]) & (m["t"] <= xlim[1])
                if mw.any():
                    mlo, mhi = m["model"][mw].min(), m["model"][mw].max()
                    y0 = min(y0, mlo) if inw.any() else mlo
                    y1 = max(y1, mhi) if inw.any() else mhi
            if ax2 is not None:
                res = _model.residuals(result, b, driver, lc, delta=delta,
                                       method=method)
                ax2.axhline(0, color="k", ls="--", lw=0.6)
                ax2.errorbar(res["t"], res["chi"], yerr=1, ls="none",
                             marker="o", ms=1.3, mfc=col, mec="k", mew=0.2,
                             ecolor=col, elinewidth=0.4)
                lim = max(4.9, np.nanpercentile(np.abs(res["chi"]), 98) + 1)
                ax2.set_ylim(-lim, lim)
                ax2.set_ylabel(r"$\chi$")
                step = 3 if lim < 7 else 5 * np.ceil(lim / 10)
                ax2.yaxis.set_major_locator(mticker.FixedLocator(
                    [-step, 0, step]))
        rng = y1 - y0
        ax1.set_ylim(y0 - 0.12 * rng, y1 + 0.38 * rng)   # headroom for label
        ya, yb = ax1.get_ylim()
        tk = mticker.MaxNLocator(4).tick_values(ya, yb)
        tk = [v for v in tk if ya + 0.05 * (yb - ya) < v < yb - 0.12 * (yb - ya)]
        ax1.yaxis.set_major_locator(mticker.FixedLocator(tk))
        if label_bands:
            ax1.text(0.012, 0.93, _band_tex(b), transform=ax1.transAxes,
                     ha="left", va="top", color="k")
        ax1.tick_params(labelbottom=False)
        if ax2 is not None and k < len(bands) - 1:
            ax2.tick_params(labelbottom=False)
        axes["lc"][b], axes["res"][b] = ax1, ax2

        if show_lags:
            axl = fig.add_subplot(outer[row, 1])
            axl.axvline(0, color="0.5", lw=0.6)
            _gauss_hist(axl, r["lag"], max(r["lag_err"], 1e-6), col,
                        xr=lag_range, seed=k)
            axl.set_ylim(0, axl.get_ylim()[1] * 1.15)
            axl.set_xlim(*lag_range)
            axl.yaxis.set_visible(False)
            if show_values:
                axl.text(0.5, 0.96,
                         rf"${r['lag']:+.2f}\pm{r['lag_err']:.2f}$",
                         transform=axl.transAxes, ha="center", va="top",
                         fontsize=7, bbox=dict(fc="white", ec="none", pad=0.8),
                         zorder=10)
            if k < len(bands) - 1:
                axl.tick_params(labelbottom=False)
            else:
                axl.set_xlabel(r"$\tau$ / d" if ref is None else
                               rf"$\tau$ vs {_band_tex(ref)} / d")
            axes["lag"][b] = axl

    last = axes["res"][bands[-1]] or axes["lc"][bands[-1]]
    last.tick_params(labelbottom=True)
    last.set_xlabel("MJD")
    if show_lags:   # keep the last MJD label clear of the lag panel's first
        last.xaxis.set_major_locator(mticker.MaxNLocator(
            max(3, int(width * 1.3)), prune="upper"))
    last.set_xlim(*xlim)
    left = max(0.1, 0.62 / width)               # room for ticks + label
    fig.supylabel(r"$F_\nu$ / mJy", x=0.12 / width, fontsize=8)
    fig.subplots_adjust(left=left, right=0.98, top=0.99, bottom=0.5 / (
        panel_height * sum(ratios) + 0.5))
    return fig, axes


def plot_lightcurve(result, lcs, band, driver=None, delta=None, ref=None,
                    width=COL_W, panel_height=1.5, width_ratios=(3, 1),
                    **kw):
    """
    One band on its own: data, model with its 1-sigma envelope, chi
    residuals and the lag histogram, with the X(t) panel on top when
    ``driver`` is given (``show_driver=False`` hides it). Defaults suit one
    MNRAS column; any keyword of ``plot_lightcurves`` can be passed
    (``ref``, ``show_residuals``, ``show_lags``, ``show_values``,
    ``label_bands``, ``xlim``, ``lag_range``, ``colors`` ...).

    ``lcs`` is a LightCurveSet or a single DataFrame with t, flux, err.
    Returns (fig, axes) as ``plot_lightcurves``.
    """
    if isinstance(lcs, pd.DataFrame):
        from .io import LightCurveSet
        lcs = LightCurveSet(pd.DataFrame(), {band: lcs}, {})   # E(B-V) is the caller's
    return plot_lightcurves(result, lcs, driver, bands=[band], delta=delta,
                            ref=ref, width=width, panel_height=panel_height,
                            width_ratios=width_ratios, **kw)


# ─────────────────────────────────────────────────────────────────────────────
#  Lag spectrum  (PyROA LagSpectrum)
# ─────────────────────────────────────────────────────────────────────────────
def plot_lag_spectrum(result, ax=None, delta=None, ref=None, rest=True,
                      include_phot=True, others=None, colors=None,
                      color_by_band=False, logx=True, label="Gazelle",
                      xlim=None, ref_wave=None, label_bands=True, legend=True,
                      figsize=(COL_W, 2.4)):
    """
    Lag against wavelength, PyROA ``LagSpectrum`` style: points with error
    bars and a dashed zero line. Spectral bins are filled circles with
    half-FWHM horizontal bars, photometric bands open squares.

    delta : ROA timescale, ``"all"`` for one series per timescale, or None
        for the run's own timescale.
    others : comparison sets drawn on the same axes, e.g. PyROA lags: a list
        of dicts with keys wave (observed A), lag, err (or err_lo, err_hi),
        label, and optional color, marker. Lags are in the observed frame and
        are divided by (1+z) when rest=True, as for Gazelle.
    ref : reference band: lags are measured from it (it is drawn at 0 without
        an error bar and its wavelength marked by a dotted line). ``others``
        are not shifted, so give them on the same reference.
    ref_wave : observed wavelength of the lag reference, drawn as a dotted
        line (default: the pivot of ``ref``).
    label_bands : filter names along the top edge. legend : legend above.
    """
    if ref is not None and ref_wave is None:
        ref_wave = float(result.row(ref, None if delta == "all" else delta)
                         ["pivot"])
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    f = 1 + result.z if rest else 1.0
    deltas = result.deltas if delta == "all" else [delta]
    colors = colors or band_colors(result)
    series_cols = ["k", "#2f6fdb", "#e2533a", "#3a9a3f", "#8e44ad", "#f39c12"]
    allx = []
    for i, d in enumerate(deltas):
        L = result.lags_at(d, ref)
        dd = d if d is not None else result._default_delta()
        lab = label if len(deltas) == 1 else rf"{label}, $\Delta = {dd:g}$ d"
        c = series_cols[i % len(series_cols)]
        for kind, mk in (("spec", "o"), ("phot", "s")):
            s = L[L["kind"] == kind]
            if kind == "phot" and not include_phot:
                continue
            if not len(s):
                continue
            x = s["pivot"] / f
            allx += list(x)
            kw = dict(ls="none", marker=mk, elinewidth=0.6, zorder=3 + i)
            xerr = 0.5 * s["fwhm"] / f if kind == "spec" else None
            if color_by_band and len(deltas) == 1:
                for (_, r), xx in zip(s.iterrows(), x):
                    cc = colors.get(r["band"], c)
                    ax.errorbar(xx, r["lag"] / f, yerr=r["lag_err"] / f,
                                xerr=None if xerr is None else 0.5 * r["fwhm"] / f,
                                color=cc, ms=2.6 if mk == "o" else 3.4,
                                mfc=cc if mk == "o" else "white", mec=cc, **kw)
            else:
                ax.errorbar(x, s["lag"] / f, yerr=s["lag_err"] / f, xerr=xerr,
                            color=c, ms=2.6 if mk == "o" else 3.4,
                            mfc=c if mk == "o" else "white", mec=c,
                            label=lab if kind == "spec" or not len(
                                L[L["kind"] == "spec"]) else None, **kw)
        if include_phot and label_bands and len(deltas) == 1:
            # filter names along the top edge, above the data
            p = L[L["kind"] == "phot"]
            tr = ax.get_xaxis_transform()
            for _, r in p.iterrows():
                ax.text(r["pivot"] / f, 0.97, _band_tex(r["band"]),
                        transform=tr, ha="center", va="top", fontsize=7)
                ax.plot([r["pivot"] / f] * 2, [0.0, 0.025], transform=tr,
                        color="k", lw=0.5)
    for j, o in enumerate(others or []):
        w = np.asarray(o["wave"], float) / f
        allx += list(w)
        lag = np.asarray(o["lag"], float) / f
        if "err_lo" in o:
            yerr = np.vstack([np.asarray(o["err_lo"], float),
                              np.asarray(o["err_hi"], float)]) / f
        else:
            yerr = np.asarray(o["err"], float) / f
        c = o.get("color", series_cols[(len(deltas) + j) % len(series_cols)])
        ax.errorbar(w, lag, yerr=yerr, ls="none", marker=o.get("marker", "D"),
                    ms=3, color=c, mfc=o.get("mfc", c), mec=c, elinewidth=0.6,
                    label=o.get("label"), zorder=6)
    ax.axhline(0, ls="--", color="k", alpha=0.5, lw=0.7, zorder=1)
    if include_phot and label_bands:       # room for the filter names
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1 + 0.1 * (y1 - y0))
    if ref_wave:
        ax.axvline(ref_wave / f, color="0.5", ls=":", lw=0.7, zorder=1)
    if xlim is None:
        xlim = (min(allx) / 1.07, max(allx) * 1.07)
    _wave_axis(ax, *xlim, logx=logx)
    ax.set_xlabel(_wlabel(rest))
    ax.set_ylabel(r"$\tau_\mathrm{rest}$ / d" if rest else r"$\tau$ / d")
    if legend:
        _legend_above(ax, ncol=min(3, len(deltas) + len(others or [])))
    return ax.figure, ax


# ─────────────────────────────────────────────────────────────────────────────
#  Lag distributions  (PyROA's lag histograms / corner diagonal)
# ─────────────────────────────────────────────────────────────────────────────
def plot_lag_distributions(result, bands=None, delta=None, ref=None,
                           samples=None, colors=None, ncols=4, lag_range=None,
                           width=PAGE_W, row_height=1.05, rest=False,
                           label="Gazelle", samples_label="PyROA",
                           show_values=False, legend=True):
    """
    One panel per band: Gazelle's lag as a Gaussian distribution (lag ± err)
    drawn like a PyROA posterior histogram, with median (solid) and 16/84
    percentiles (dashed). ``samples`` maps band -> array of lag samples
    (e.g. PyROA chains, observed frame) to overlay as a black step outline.
    ref : reference band; lags are measured from it. Its own panel is its
        Gaussian moved to 0, keeping its error (relative to X(t)).
    """
    bands = list(bands) if bands is not None else pick_bands(result)
    colors = colors or band_colors(result)
    L = result.lags_at(delta, ref).set_index("band")
    f = 1 + result.z if rest else 1.0
    if lag_range is None:
        lo = min((L.loc[b, "lag"] - 4 * L.loc[b, "lag_err"]) / f for b in bands)
        hi = max((L.loc[b, "lag"] + 4 * L.loc[b, "lag_err"]) / f for b in bands)
        lag_range = (min(lo, -0.5), max(hi, 0.5))
    nrow = int(np.ceil(len(bands) / ncols))
    fig, axs = plt.subplots(nrow, ncols, figsize=(width, row_height * nrow + 0.4),
                            sharex=True, squeeze=False)
    for k, ax in enumerate(axs.flat):
        if k >= len(bands):
            ax.axis("off")
            continue
        b = bands[k]
        r = L.loc[b]
        _gauss_hist(ax, r["lag"] / f, max(r["lag_err"] / f, 1e-6),
                    colors.get(b, "k"), xr=lag_range, seed=k)
        if samples is not None and b in samples:
            ax.hist(np.asarray(samples[b]) / f, bins=50, range=lag_range,
                    density=True, histtype="step", color="k", lw=0.7)
        ax.axvline(0, color="0.5", lw=0.6)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
        ax.yaxis.set_visible(False)
        ax.text(0.04, 0.95, _band_tex(b), transform=ax.transAxes, ha="left",
                va="top", bbox=dict(fc="white", ec="none", pad=0.8), zorder=10)
        if show_values:
            ax.text(0.96, 0.95,
                    rf"${r['lag'] / f:+.2f}\pm{r['lag_err'] / f:.2f}$",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7,
                    bbox=dict(fc="white", ec="none", pad=0.8), zorder=10)
    xl = r"$\tau_\mathrm{rest}$" if rest else r"$\tau$"
    if ref is not None:
        xl += rf" vs {_band_tex(ref)}"
    for ax in axs[-1]:
        ax.set_xlabel(xl + " / d")
        ax.tick_params(labelbottom=True)
    axs[0, 0].set_xlim(*lag_range)
    from matplotlib.patches import Patch
    h = [Patch(fc="0.6", ec="none", label=rf"{label} (lag $\pm$ error)")]
    if samples is not None:
        h.append(Patch(fc="none", ec="k", lw=0.7, label=samples_label))
    if legend:
        axs[0, 0].legend(handles=h, loc="lower left",
                         bbox_to_anchor=(0.0, 1.02), ncol=2, borderaxespad=0.0)
    fig.subplots_adjust(hspace=0.0, wspace=0.0)
    return fig, axs


# ─────────────────────────────────────────────────────────────────────────────
#  Flux-flux  (PyROA FluxFlux, first figure)
# ─────────────────────────────────────────────────────────────────────────────
def plot_fluxflux(result, bands=None, lcs=None, driver=None, delta=None,
                  ax=None, colors=None, xlim=None, label_bands=False,
                  legend=True, figsize=(COL_W, 2.9), method="gazelle"):
    """
    Flux against the driving light curve X: each band's linear model
    mean + rms X with its 1-sigma band, the data at the driver value Gazelle
    used for them (``method``, as in ``model_lightcurve``) when ``lcs``
    and ``driver`` are given, and vertical lines at the constant-component
    (X_g, red dash-dot), faint (X_f) and bright (X_b) levels.
    label_bands : band names in the right margin. legend : legend above.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    bands = list(bands) if bands is not None else pick_bands(result)
    colors = colors or band_colors(result)
    m = result.meta
    Xg, Xf, Xb = m.get("Xg"), m.get("Xf"), m.get("Xb")
    if xlim is None:
        xs = [v for v in (Xg, Xf, Xb) if v is not None] or [-2, 2]
        xlim = (min(xs) - 0.6, max(xs) + 0.6)
    xx = np.linspace(*xlim, 200)
    ymax, ends = 0.0, []
    for b in bands:
        c = colors.get(b, "k")
        y, e = _model.fluxflux_line(result, b, xx, delta)
        ax.fill_between(xx, y - e, y + e, color=c, alpha=0.3, lw=0)
        ax.plot(xx, y, color=c, lw=1.1)
        ymax = max(ymax, y.max())
        if lcs is not None and driver is not None and b in lcs.curves:
            if b == bands[0]:
                _check_ebmv(lcs)
            p = _model.fluxflux_points(result, b, driver, lcs[b], delta,
                                       method=method)
            ax.errorbar(p["X"], p["flux"], yerr=p["err"], ls="none", marker="o",
                        ms=1.3, color=c, alpha=0.8, elinewidth=0.4)
            ymax = max(ymax, np.nanmax(p["flux"]))
        ends.append((b, c, y[-1]))
    if Xg is not None:
        ax.axvline(Xg, color="r", ls="-.", lw=0.8, label=r"Constant, $X_g$")
    if Xf is not None:
        ax.axvline(Xf, color="k", ls="--", lw=0.8, label=r"Faint, $X_f$")
    if Xb is not None:
        ax.axvline(Xb, color="0.55", ls="--", lw=0.8, label=r"Bright, $X_b$")
    ax.axhline(0, color="0.7", lw=0.5, zorder=0)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.04 * ymax, 1.08 * ymax)
    if label_bands:
        ys = _spread([e[2] for e in ends], 0.045 * 1.12 * ymax)
        for (b, c, _), yl in zip(ends, ys):     # names in the right margin
            ax.text(xlim[1], yl, " " + _band_tex(b), color=c, ha="left",
                    va="center", fontsize=7, clip_on=False)
    ax.set_xlabel(r"Normalised driving flux $X$")
    ax.set_ylabel(r"$F_\nu$ / mJy")
    if legend:
        _legend_above(ax, ncol=3)
    return ax.figure, ax


# ─────────────────────────────────────────────────────────────────────────────
#  SED  (PyROA FluxFlux, second figure)
# ─────────────────────────────────────────────────────────────────────────────
def plot_sed(result, ax=None, rest=True, include_phot=True, total=False,
             logx=True, logy=True, xlim=None, ylim=None, legend=True,
             figsize=(COL_W, 2.6)):
    """
    PyROA SED panel: the variable (disc) spectrum between its faint and
    bright states (grey band), bright - faint (black), the rms spectrum
    (grey dashed) and the constant component (red dash-dot). Spectral bins
    are drawn as lines, photometric bands as markers. ``total=True`` shows
    the total model fluxes instead: faint and bright states (band), mean
    and rms.

    With ``logy`` the y range always includes the lowest photometric point.
    An error bar reaching zero or below is drawn to the bottom edge, so it
    shows as continuing off the plot; a non-positive value is drawn as a
    downward arrow from its upper error.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    t = result.table()
    f = 1 + result.z if rest else 1.0
    if total:
        lo_c, hi_c = "faint", "bright"
        comps = [("mean", "Mean", "k", "-", "o"),
                 ("rms", "rms", "0.45", "--", "o")]
        band_lab = "Faint to bright"
    else:
        lo_c, hi_c = "disc_faint", "disc_bright"
        comps = [("_diff", r"$F_\mathrm{bright} - F_\mathrm{faint}$", "k",
                  "-", "o"),
                 ("rms", "rms", "0.45", "--", "o"),
                 ("const", "Constant", "r", "-.", "s")]
        band_lab = "AGN variability"
        t = t.assign(_diff=t["disc_bright"] - t["disc_faint"],
                     _diff_err=np.hypot(t["disc_bright_err"],
                                        t["disc_faint_err"]))
    spec = t[t["kind"] == "spec"].sort_values("pivot")
    phot = t[t["kind"] == "phot"].sort_values("pivot") if include_phot \
        else t.iloc[:0]
    cols = [lo_c, hi_c] + [c[0] for c in comps]

    # y range first, so error bars can be anchored to it
    if logy and ylim is None:
        sv = spec[cols].to_numpy(float).ravel()
        sv = sv[np.isfinite(sv) & (sv > 0)]
        pv = phot[[c[0] for c in comps]].to_numpy(float).ravel()
        pv = pv[np.isfinite(pv) & (pv > 0)]
        allv = np.concatenate([sv, pv])
        cand = ([np.percentile(sv, 1)] if len(sv) else []) + \
            ([pv.min()] if len(pv) else [])      # always keep the lowest phot
        lo = min(cand)
        ylim = (lo / 2.0, allv.max() * 1.4)
    floor = ylim[0] * 0.5 if (logy and ylim) else -np.inf

    def _clip(y):
        return np.maximum(np.asarray(y, float), floor)

    if len(spec):
        x = spec["pivot"] / f
        ax.fill_between(x, _clip(spec[lo_c]), _clip(spec[hi_c]), color="k",
                        alpha=0.1, lw=0, label=band_lab)
        for col, name, c, ls, mk in comps:
            y = spec[col].to_numpy(float)
            ax.plot(x, np.where(y > 0, y, np.nan) if logy else y, color=c,
                    ls=ls, lw=0.8, label=name)
            e = spec.get(f"{col}_err")
            if e is not None:
                ax.fill_between(x, _clip(y - e), _clip(y + e), color=c,
                                alpha=0.18, lw=0)
    if len(phot):
        x = (phot["pivot"] / f).to_numpy()
        for col, name, c, ls, mk in comps:
            y = phot[col].to_numpy(float)
            e = phot.get(f"{col}_err", pd.Series(0.0, index=phot.index)
                         ).to_numpy(float)
            lab = name if not len(spec) else None
            if logy:
                pos = y > 0
                lo_e = np.where(y - e > ylim[0], e, y - floor)
                ax.errorbar(x[pos], y[pos], yerr=[lo_e[pos], e[pos]],
                            ls="none", marker=mk, ms=3, color=c, mfc="white",
                            mec=c, elinewidth=0.6, label=lab)
                for xx, yy, ee in zip(x[~pos], y[~pos], e[~pos]):
                    if yy + ee > ylim[0]:          # value <= 0: arrow down
                        ax.annotate("", (xx, ylim[0]), (xx, yy + ee),
                                    arrowprops=dict(arrowstyle="-|>", color=c,
                                                    lw=0.6, mutation_scale=5))
            else:
                ax.errorbar(x, y, yerr=e, ls="none", marker=mk, ms=3, color=c,
                            mfc="white", mec=c, elinewidth=0.6, label=lab)
    if xlim is None:
        xx = t["pivot"] / f
        xlim = (xx.min() / 1.07, xx.max() * 1.07)
    _wave_axis(ax, *xlim, logx=logx)
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _: f"{v:g}"))
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel(_wlabel(rest))
    ax.set_ylabel(r"$F_\nu$ / mJy")
    if legend:
        _legend_above(ax, ncol=2)
    return ax.figure, ax
