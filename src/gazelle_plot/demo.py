"""
Synthetic demo data in Gazelle's own file formats.

``make_demo(outdir)`` writes a fake Gazelle run of a made-up AGN: the results
table (``fort.42``), the driving light curve (``gzl_X.txt``), a light-curve
list (``demo.lis``) and one light curve per band (``lc/*.dat``). Every number
is simulated; nothing comes from a real object. Use it to try the package,
or as a template for the formats.

The data follow Gazelle's model as Gazelle evaluates it (see
gazelle_plot.model): F(lam, t) = mean + rms [x~(t) - tau dX/dt], where X(t)
is a smoothed damped random walk normalised to mean 0, rms 1 on a uniform
grid, x~ is X re-smoothed by the ROA window at the observed time, and the
lags tau ~ lam^(4/3) are measured, like Gazelle's, from the composite X(t)
(their mean is 0). There is a constant (host-galaxy)
component that rises to the red. As in Gazelle, Xg is the largest X at which
a band's flux reaches zero, so the constant is 0 in the bluest band.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["make_demo"]

FILTERS = [("u", 3540, 600), ("B", 4400, 900), ("g", 4770, 1300),
           ("V", 5440, 850), ("r", 6230, 1300), ("i", 7620, 1300),
           ("z", 9130, 1000), ("Y", 10200, 1000)]


def _drw(t, tau=40.0, rng=None):
    """Damped random walk on the grid t (unit variance)."""
    x = np.empty_like(t)
    x[0] = rng.normal()
    for k in range(1, len(t)):
        a = np.exp(-(t[k] - t[k - 1]) / tau)
        x[k] = a * x[k - 1] + np.sqrt(1 - a * a) * rng.normal()
    return x


def make_demo(outdir="gazelle_demo", seed=3, z=0.03, agn="Demo AGN",
              t0=60000.0, days=150, gap=None, n_spec=12, tau0=0.5,
              lam0=1500.0, roa=("C", 2.0)) -> dict:
    """
    Write a synthetic Gazelle run to ``outdir`` and return its paths
    (keys: results, driver, lis, outdir).

    gap : optional (start, end) in days from t0 with no data; X(t) and its
        uncertainty then show what an unconstrained stretch looks like.
    n_spec : number of UV spectral bins (1150-3000 A) besides the 8 filters.
    tau0, lam0 : lag at lam0 (observed frame, days) of tau ~ lam^(4/3).
    """
    rng = np.random.default_rng(seed)
    out = Path(outdir)
    (out / "lc").mkdir(parents=True, exist_ok=True)

    # driver: fine grid, smoothed DRW, normalised
    tg = t0 - 10 + np.arange(0, days + 20, 0.25)
    X = _drw(tg, rng=rng)
    X = np.convolve(X, np.ones(9) / 9, mode="same")
    X = (X - X.mean()) / X.std()
    Xe = np.full_like(tg, 0.015)
    if gap is not None:
        g0, g1 = t0 + gap[0], t0 + gap[1]
        mid, half = 0.5 * (g0 + g1), 0.5 * (g1 - g0)
        inside = np.clip(1 - np.abs(tg - mid) / (half + 3), 0, None)
        Xe = Xe + 0.9 * inside ** 2

    # bands
    edges = np.geomspace(1150, 3000, n_spec + 1)
    spec = [(f"c{int(round(np.sqrt(a * b)))}", np.sqrt(a * b), b - a)
            for a, b in zip(edges[:-1], edges[1:])]
    bands = spec + FILTERS
    lam = np.array([b[1] for b in bands], float)
    tau = tau0 * (lam / lam0) ** (4 / 3)
    tau = tau - tau.mean()          # Gazelle's X(t) is a composite of all bands
    rms = 6.0 * (lam / 1500) ** -1.2                       # variable part, mJy
    gal = 0.02 + 18.0 / (1 + np.exp(-(lam - 5000) / 900))  # host, mJy
    mean = gal + 5.0 * rms
    # Gazelle's X_g: the largest X at which some band's model flux reaches
    # zero, so the constant component is 0 there (here the bluest bin) and
    # >= 0 everywhere else
    Xg = float(np.max(-mean / rms))
    gal = mean + rms * Xg
    sys = 0.02 * rms + 0.01

    # light curves: nightly, weather losses, gap
    lcrows, fit = [], []
    tobs = t0 + np.arange(days) + rng.uniform(-0.2, 0.2, days)
    keep = rng.random(days) > 0.2
    if gap is not None:
        keep &= (tobs < t0 + gap[0]) | (tobs > t0 + gap[1])
    tobs = tobs[keep]
    from .model import roa as _roa
    xs_obs, _ = _roa(tg, X, Xe, tobs.astype(np.float32).astype(float),
                     roa[0], roa[1])
    im = np.r_[0, np.arange(len(tg) - 1)]
    ip = np.r_[np.arange(1, len(tg)), len(tg) - 1]
    dX_obs = np.interp(tobs, tg, (X[ip] - X[im]) / (tg[ip] - tg[im]))
    for (name, lp, fw), m, s, tl, sy in zip(bands, mean, rms, tau, sys):
        err = 0.006 * m + 0.01
        x = xs_obs - tl * dX_obs
        f = m + s * x + rng.normal(0, np.hypot(err, sy), len(tobs))
        fn = f"lc/{name}.dat"
        np.savetxt(out / fn, np.c_[tobs, f, np.full_like(f, err)],
                   fmt="%.5f %.5f %.5f",
                   header=f"synthetic {name} light curve (MJD, mJy, mJy)")
        lcrows.append(f"{lp:.1f} {fw:.1f} {name} {fn} 1 MJY")
        fit.append(x)
    Xf = float(np.min([np.min(x) for x in fit]))
    Xb = float(np.max([np.max(x) for x in fit]))
    (out / "demo.lis").write_text("\n".join(lcrows) + "\n")

    # results table in Gazelle's format
    def e(v, frac, floor):
        return np.abs(v) * frac + floor

    L = [f"  AGN {agn} z   {z:.8E}  ROA( {roa[0]}   {roa[1]:.8f}      )",
         " pivot fwhm     fmn   +/-     fmx   +/-     avg   +/-     rms   +/- ",
         "   (A)   (A)   (mJy) (mJy)   (mJy) (mJy)   (mJy) (mJy)   (mJy) (mJy)"]
    for (name, lp, fw), m, s in zip(bands, mean, rms):
        fa, br = m + s * Xf, m + s * Xb
        L.append(f"{lp:6.0f} {fw:5.0f} {fa:7.3f} {e(s, .02, .01):5.3f} "
                 f"{br:7.3f} {e(s, .02, .01):5.3f} {m:7.3f} {e(m, 6e-4, .002):5.3f} "
                 f"{s:7.3f} {e(s, .008, .002):5.3f} {name}")
    L += [f"  Disk Xf  {Xf:.8f}      Xb   {Xb:.8f}      Xg  {Xg:.8f}    ",
          " pivot fwhm     fnt   +/-     brt   +/-     gal   +/-     sys   +/- ",
          "   (A)   (A)   (mJy) (mJy)   (mJy) (mJy)   (mJy) (mJy)   (mJy) (mJy)"]
    for (name, lp, fw), s, g, sy in zip(bands, rms, gal, sys):
        L.append(f"{lp:6.0f} {fw:5.0f} {s * (Xf - Xg):7.3f} {e(s, .03, .01):5.3f} "
                 f"{s * (Xb - Xg):7.3f} {e(s, .03, .01):5.3f} {g:7.3f} "
                 f"{e(g, .01, .02):5.3f} {sy:7.3f} {0.1 * sy:5.3f} {name}")
    L += [f"  Disk lags ROA( {roa[0]} {roa[1]:.2f} )",
          " pivot fwhm      lag  +/- lag/(1+z) +/- ",
          "   (A)   (A)     (d)  (d)      (d)  (d) "]
    for (name, lp, fw), tl in zip(bands, tau):
        te = 0.12 + 0.05 * tl + (0.3 if lp > 9500 else 0)
        to = tl + rng.normal(0, te)
        L.append(f"{lp:6.0f} {fw:5.0f} {to:7.3f} {te:5.3f} "
                 f"{to / (1 + z):7.3f} {te / (1 + z):5.3f} {name}")
    (out / "fort.42").write_text("\n".join(L) + "\n")

    hdr = ["# Gazelle normalised mean light curve shape X(t)  [SYNTHETIC]",
           f"# AGN {agn} z {z} ROA( {roa[0]} {roa[1]:.2f} )",
           "#  Col 1 : MJD", "#  Col 2 : X(t)",
           "#  Col 3 : 1-sigma uncertainty on Col 2"]
    np.savetxt(out / "gzl_X.txt", np.c_[tg, X, Xe], fmt="%.4f %.5f %.5f",
               header="\n".join(h[2:] for h in hdr), comments="# ")
    return dict(outdir=out, results=out / "fort.42", driver=out / "gzl_X.txt",
                lis=out / "demo.lis")
