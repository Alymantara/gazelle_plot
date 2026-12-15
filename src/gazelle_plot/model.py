"""
Gazelle's light-curve model, rebuilt from its output.

Gazelle fits every band with

    F(lambda, t) = avg(lambda) + rms(lambda) * X(t - tau(lambda))

where X(t) is the normalised driving light curve (zero mean, unit rms). The
results table gives avg, rms and tau with errors and the X file gives X(t)
with sigma_X, so the model and its 1-sigma envelope can be rebuilt:

    sigma_F^2 = (rms sigma_X)^2 + sigma_avg^2 + (X sigma_rms)^2.

Gazelle does not write its model light curves to disk, so this is a
reconstruction. It matches Gazelle only when the X file comes from the same
run (same ROA shape and Delta) as the results table; ``check_consistency``
reports the mismatch.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

__all__ = ["model_lightcurve", "fluxflux_points", "fluxflux_line",
           "check_consistency", "residuals", "estimate_driver"]


def check_consistency(result, driver, warn=True) -> bool:
    """True if result and driver come from runs with the same ROA set-up."""
    a = (result.meta.get("roa_shape"), result.meta.get("roa_delta"))
    b = (driver.meta.get("roa_shape"), driver.meta.get("roa_delta"))
    ok = (a[0] == b[0]) and (a[1] is not None and b[1] is not None
                             and np.isclose(a[1], b[1], atol=5e-3))
    if not ok and warn:
        warnings.warn(f"X(t) is from ROA({b[0]} {b[1]}) but the results "
                      f"table is from ROA({a[0]} {a[1]}): the rebuilt model "
                      "light curves are only indicative.", stacklevel=2)
    return ok


def model_lightcurve(result, band, driver, t=None, delta=None,
                     lag_col="lag") -> pd.DataFrame:
    """Model light curve of ``band`` on times ``t`` (default: X(t) grid,
    shifted by the band's lag). Returns DataFrame t, model, err."""
    r = result.row(band, delta)
    lag = float(r.get(lag_col, 0.0)) if np.isfinite(r.get(lag_col, np.nan)) \
        else 0.0
    if t is None:
        t = driver.t + lag
    X, sX = driver(t, lag)
    mean, rms = r["mean"], r["rms"]
    err = np.sqrt((rms * sX) ** 2 + r.get("mean_err", 0.0) ** 2
                  + (X * r.get("rms_err", 0.0)) ** 2)
    return pd.DataFrame(dict(t=np.asarray(t, float), model=mean + rms * X,
                             err=err))


def residuals(result, band, driver, lc, delta=None, add_sys=True):
    """Normalised residuals (data - model) / sigma at the data times, where
    sigma includes Gazelle's extra systematic error ``sys`` (as PyROA adds
    its sigma). Returns DataFrame t, flux, err (inflated), model, chi."""
    m = model_lightcurve(result, band, driver, t=lc["t"].to_numpy(),
                         delta=delta)
    r = result.row(band, delta)
    sys = float(r.get("sys", 0.0)) if add_sys and np.isfinite(
        r.get("sys", np.nan)) else 0.0
    err = np.sqrt(lc["err"].to_numpy() ** 2 + sys ** 2)
    return pd.DataFrame(dict(t=lc["t"].to_numpy(), flux=lc["flux"].to_numpy(),
                             err=err, model=m["model"].to_numpy(),
                             chi=(lc["flux"].to_numpy() - m["model"].to_numpy())
                             / err))


def fluxflux_points(result, band, driver, lc, delta=None) -> pd.DataFrame:
    """Data of ``band`` against X(t - tau): DataFrame X, X_err, flux, err."""
    r = result.row(band, delta)
    lag = float(r.get("lag", 0.0)) if np.isfinite(r.get("lag", np.nan)) else 0.0
    X, sX = driver(lc["t"].to_numpy(), lag)
    sys = float(r.get("sys", 0.0)) if np.isfinite(r.get("sys", np.nan)) else 0.0
    return pd.DataFrame(dict(X=X, X_err=sX, flux=lc["flux"].to_numpy(),
                             err=np.sqrt(lc["err"].to_numpy() ** 2 + sys ** 2)))


def fluxflux_line(result, band, x, delta=None):
    """Linear flux-flux model mean + rms X and its 1-sigma band at ``x``."""
    r = result.row(band, delta)
    x = np.asarray(x, float)
    y = r["mean"] + r["rms"] * x
    e = np.sqrt(r.get("mean_err", 0.0) ** 2 + (x * r.get("rms_err", 0.0)) ** 2)
    return y, e


def estimate_driver(result, lcs, delta=None, width=None, step=0.5, bands=None,
                    tmin=None, tmax=None):
    """
    Rebuild an approximate X(t) from the results table and the light curves,
    for when Gazelle's own X file is missing or from another run.

    Each datum gives x_i = (F_i - mean) / rms at time t_i - tau, with error
    sqrt(sigma_i^2 + sys^2) / rms. These are averaged with a Gaussian window
    of width ``width`` (default: the run's ROA Delta), weighted by 1/error^2:

        X(t) = sum K_i w_i x_i / sum K_i w_i,   sigma_X = (sum K_i w_i)^-1/2.

    This is a running optimal average like Gazelle's ROA but not identical to
    it (Gazelle fits X(t) and the band parameters iteratively); use it for
    display. Returns a ``Driver`` with meta['estimated'] = True.
    """
    from .io import Driver
    L = result.table(delta).set_index("band")
    if width is None:
        width = float(result.meta.get("roa_delta") or 2.0)
    tt, xx, ww = [], [], []
    for b in (bands or list(lcs.curves)):
        if b not in L.index:
            continue
        r, c = L.loc[b], lcs[b]
        lag = float(r["lag"]) if np.isfinite(r.get("lag", np.nan)) else 0.0
        sys = float(r["sys"]) if np.isfinite(r.get("sys", np.nan)) else 0.0
        e = np.sqrt(c["err"].to_numpy() ** 2 + sys ** 2) / r["rms"]
        tt.append(c["t"].to_numpy() - lag)
        xx.append((c["flux"].to_numpy() - r["mean"]) / r["rms"])
        ww.append(1.0 / e ** 2)
    tt, xx, ww = map(np.concatenate, (tt, xx, ww))
    lo = tmin if tmin is not None else tt.min() - 2 * width
    hi = tmax if tmax is not None else tt.max() + 2 * width
    grid = np.arange(lo, hi + step / 2, step)
    K = np.exp(-0.5 * ((grid[:, None] - tt[None, :]) / width) ** 2) * ww
    S = K.sum(axis=1)
    X = (K * xx).sum(axis=1) / S
    data = pd.DataFrame(dict(t=grid, X=X, X_err=1 / np.sqrt(S)))
    meta = dict(agn=result.meta.get("agn"), z=result.meta.get("z"),
                roa_shape=result.meta.get("roa_shape"), roa_delta=width,
                time_label="same as the light curves", estimated=True)
    return Driver(data, meta)
