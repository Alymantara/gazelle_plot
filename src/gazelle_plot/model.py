"""
Gazelle's light-curve model, rebuilt from its output.

Gazelle has evaluated its model at a time t in two ways (gazelle.for, the
"xtmt" switch, changed 2026-04-24):

  current  (2026-04-24 on, xtmt = .true.):
      F(lambda, t) = avg + rms * x~(t - tau)
      X(t) is built from every band's data at its lag-shifted time t - tau.
  earlier  (before 2026-04-24):
      F(lambda, t) = avg + rms * [ x~(t) - tau * dX/dt(t) ]
      X(t) is built from the data at their observed times (no shift); the
      lag is a first-order term with dX/dt the centred grid difference.

In both, x~ is the X(t) grid of the X file smoothed once more by the ROA
window (same shape and half-width Delta), weights win((t_i - t)/Delta) /
sigma_X,i^2: Gazelle evaluates the model at the data times this way, not by
interpolating the grid. ``sys`` is the maximum-likelihood excess rms of the
residuals (current: about the full model; earlier: about the zero-lag model
avg + rms x~(t)). Rebuilding sys this way reproduces the table to its printed
precision, which is how the two versions were checked.

The output files do not say which version wrote them, so the choice is
explicit: ``method="gazelle"`` (default, current Gazelle),
``method="gazelle_dxdt"`` (Gazelle before 2026-04-24), or
``method="shift"`` (plain interpolation of the X file at t - tau, not
Gazelle's own evaluation; its residuals are too small, chi^2/N < 1). A wrong
choice shows as sys rebuilt from the residuals (``rebuild_sys``) not matching
the table.

The 1-sigma envelope is
    sigma_F^2 = (rms sigma_X)^2 + sigma_avg^2 + (X sigma_rms)^2.
The model matches Gazelle only when the X file comes from the same run (same
ROA shape and Delta) as the results table; ``check_consistency`` reports a
mismatch.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

__all__ = ["model_lightcurve", "fluxflux_points", "fluxflux_line",
           "check_consistency", "residuals", "estimate_driver", "roa",
           "gazelle_x", "rebuild_sys", "METHODS"]

METHODS = ("gazelle", "gazelle_dxdt", "shift")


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


_WINDOWS = {
    "B": lambda x: (np.abs(x) <= 1).astype(float),
    "C": lambda x: 1.0 / np.cosh(np.clip(x, -700, 700)),
    "G": lambda x: np.exp(-0.5 * x * x),
    "L": lambda x: 1.0 / (1.0 + x * x),
    "S": lambda x: 1.0 / np.sqrt(1.0 + x * x),
}


def roa(t, d, s, tf, shape="C", delta=2.0, chunk=2000):
    """Gazelle's running optimal average (misc.for ROA/ROAOW): at each tf,
    sum w d / sum w with w = max(win((t - tf)/delta), 1e-15) / s^2.
    Returns (f, sigma_f)."""
    win = _WINDOWS[str(shape).upper()[0]]
    t, d, s = (np.asarray(a, float) for a in (t, d, s))
    ok = s > 0
    t, d, w0 = t[ok], d[ok], 1.0 / s[ok] ** 2
    tf = np.atleast_1d(np.asarray(tf, float))
    f = np.empty(len(tf))
    sf = np.empty(len(tf))
    for i in range(0, len(tf), chunk):
        x = (t[None, :] - tf[i:i + chunk, None]) / delta
        w = np.maximum(win(x), 1e-15) * w0
        sw = w.sum(1)
        f[i:i + chunk] = (w * d).sum(1) / sw
        sf[i:i + chunk] = 1.0 / np.sqrt(sw)
    return f, sf


def _roa_setup(result, driver):
    shape = driver.meta.get("roa_shape") or result.meta.get("roa_shape") or "C"
    delta = driver.meta.get("roa_delta") or result.meta.get("roa_delta") or 2.0
    return shape, float(delta)


def gazelle_x(result, driver, t):
    """x~(t), sigma_X(t) and dX/dt(t) as Gazelle evaluates them at times t
    (times rounded to single precision, as Gazelle stores them)."""
    shape, delta = _roa_setup(result, driver)
    t = np.asarray(t, np.float32).astype(float)
    ut, X, sX = driver.t, driver.X, driver.X_err
    xs, _ = roa(ut, X, sX, t, shape, delta)
    im = np.r_[0, np.arange(len(ut) - 1)]
    ip = np.r_[np.arange(1, len(ut)), len(ut) - 1]
    dX = (X[ip] - X[im]) / (ut[ip] - ut[im])
    kw = dict(left=np.nan, right=np.nan)
    return xs, np.interp(t, ut, sX, **kw), np.interp(t, ut, dX, **kw)


def model_lightcurve(result, band, driver, t=None, delta=None,
                     lag_col="lag", method="gazelle",
                     include_lag=True) -> pd.DataFrame:
    """Model light curve of ``band`` at times ``t`` (default: the X(t) grid).

    method="gazelle" (default): avg + rms x~(t - tau), current Gazelle
        (2026-04-24 on).
    method="gazelle_dxdt": avg + rms [x~(t) - tau dX/dt], Gazelle before
        2026-04-24.
    method="shift": avg + rms X(t - tau), interpolated from the X file.
    include_lag=False sets tau = 0.  See the module docstring.
    Returns DataFrame t, model, err (1 sigma)."""
    r = result.row(band, delta)
    lag = float(r.get(lag_col, 0.0)) if np.isfinite(r.get(lag_col, np.nan)) \
        else 0.0
    if not include_lag:
        lag = 0.0
    X, sX, t = _driver_at(result, driver, t, lag, method)
    mean, rms = r["mean"], r["rms"]
    err = np.sqrt((rms * sX) ** 2 + r.get("mean_err", 0.0) ** 2
                  + (X * r.get("rms_err", 0.0)) ** 2)
    return pd.DataFrame(dict(t=np.asarray(t, float), model=mean + rms * X,
                             err=err))


def _driver_at(result, driver, t, lag, method):
    """X and sigma_X used by ``method`` for data at times t (default: the
    grid, shifted by the lag where the model is X(t - tau))."""
    if method == "gazelle":
        t = driver.t + lag if t is None else np.asarray(t, float)
        tt = np.asarray(t, np.float32).astype(float) - np.float32(lag)
        X, sX, _ = gazelle_x(result, driver, tt)
    elif method == "gazelle_dxdt":
        t = driver.t if t is None else np.asarray(t, float)
        xs, sX, dX = gazelle_x(result, driver, t)
        X = xs - lag * dX
    elif method == "shift":
        t = driver.t + lag if t is None else np.asarray(t, float)
        X, sX = driver(t, lag)
    else:
        raise ValueError(f"method must be one of {METHODS}, not {method!r}")
    return X, sX, np.asarray(t, float)


def rebuild_sys(result, band, driver, lc, delta=None, method="gazelle"):
    """Gazelle's extra error rebuilt from the residuals about the model
    (maximum likelihood, as Gazelle's ARX2). Matching the table's ``sys``
    confirms that ``method`` is the Gazelle version that made the run and
    that ``lc`` was read with Gazelle's E(B-V)."""
    from scipy.optimize import minimize_scalar
    m = model_lightcurve(result, band, driver, t=lc["t"].to_numpy(),
                         delta=delta, method=method,
                         include_lag=(method != "gazelle_dxdt"))
    res = lc["flux"].to_numpy() - m["model"].to_numpy()
    v = lc["err"].to_numpy() ** 2
    f = lambda q: 0.5 * np.sum(res ** 2 / (v + q * q) + np.log(v + q * q))
    hi = 5 * np.std(res) + 1e-12
    return float(minimize_scalar(f, bounds=(0, hi), method="bounded").x)


def residuals(result, band, driver, lc, delta=None, add_sys=True,
              method="gazelle", include_lag=True):
    """Normalised residuals (data - model) / sigma at the data times, with
    sigma^2 = err^2 + sys^2 (Gazelle's extra error; add_sys=False omits it).
    The model is Gazelle's own (``model_lightcurve``; method and include_lag
    are passed on). ``lc`` must be read as Gazelle read it, i.e. with the
    same E(B-V) (``read_lclist(..., ebmv=)``), or chi is offset.
    Returns DataFrame t, flux, err (inflated), model, chi."""
    m = model_lightcurve(result, band, driver, t=lc["t"].to_numpy(),
                         delta=delta, method=method, include_lag=include_lag)
    r = result.row(band, delta)
    sys = float(r.get("sys", 0.0)) if add_sys and np.isfinite(
        r.get("sys", np.nan)) else 0.0
    err = np.sqrt(lc["err"].to_numpy() ** 2 + sys ** 2)
    return pd.DataFrame(dict(t=lc["t"].to_numpy(), flux=lc["flux"].to_numpy(),
                             err=err, model=m["model"].to_numpy(),
                             chi=(lc["flux"].to_numpy() - m["model"].to_numpy())
                             / err))


def fluxflux_points(result, band, driver, lc, delta=None,
                    method="gazelle") -> pd.DataFrame:
    """Data of ``band`` against the driver as Gazelle evaluates it at the data
    times (method as in ``model_lightcurve``).
    Returns DataFrame X, X_err, flux, err."""
    r = result.row(band, delta)
    lag = float(r.get("lag", 0.0)) if np.isfinite(r.get("lag", np.nan)) else 0.0
    X, sX, _ = _driver_at(result, driver, lc["t"].to_numpy(), lag, method)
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
