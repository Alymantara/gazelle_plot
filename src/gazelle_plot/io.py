"""
Readers for everything Gazelle (Keith Horne's Fortran reverberation code) writes.

Gazelle writes two kinds of output file:

1. The results table, written to Fortran unit 42 by the ``O`` command
   (``fort.42``, often renamed ``*.out``). It is a sequence of blocks::

        AGN <name> z <z>  ROA( <shape> <Delta> )
        pivot fwhm  fmn +/-  fmx +/-  avg +/-  rms +/-      <- block "fluxes"
        Disk Xf <Xf>  Xb <Xb>  Xg <Xg>
        pivot fwhm  fnt +/-  brt +/-  gal +/-  sys +/-      <- block "sed"
        Disk lags ROA( <shape> <Delta> )                    <- one block per
        pivot fwhm  lag +/-  lag/(1+z) +/-                     ROA timescale

   The column names Gazelle prints in the first block are misleading: the
   code (gazelle.for, "output table") writes there the *total* model flux in
   the faint and bright states, avg + rms * Xf and avg + rms * Xb, not a
   minimum and maximum. In the second block "fnt" and "brt" are the *disc*
   (variable) spectra rms * (Xf - Xg) and rms * (Xb - Xg), and "gal" is the
   constant component avg + rms * Xg. This reader gives every column a
   descriptive name (see ``COLUMN_NAMES``).

2. The driving light curve X(t), written by the ``X`` command
   (default ``gzl_X.txt``; three columns: time, X, sigma_X, with ``#``
   headers giving the AGN, z, ROA shape and Delta). X(t) is normalised to
   zero mean and unit rms, so that each band's model is

        F(lambda, t) = avg(lambda) + rms(lambda) * X(t - tau(lambda)).

Gazelle's input is a light-curve list (``*.lis``, six columns: pivot
wavelength, rms bandwidth, band name, light-curve file, flux unit, flux
type). ``read_lclist`` reads it and the light curves it points to, with the
same unit conversion and Milky Way dereddening (Seaton 1979 / Nandy 1975,
Gazelle's EXTMAG) that Gazelle applies before fitting.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["GazelleResult", "Driver", "LightCurveSet", "read_out", "read_csv",
           "read_driver", "read_lclist", "extmag", "COLUMN_NAMES",
           "LATEX_COLUMNS", "LATEX_DEFAULT"]

_FLOAT = r"[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?"
_KEYS = ["band", "pivot", "fwhm"]

# Gazelle header name -> descriptive column name, per block
COLUMN_NAMES = {
    "fluxes": {"fmn": "faint", "fmx": "bright", "avg": "mean", "rms": "rms"},
    "sed": {"fnt": "disc_faint", "brt": "disc_bright", "gal": "const",
            "sys": "sys"},
    "lags": {"lag": "lag", "lag/(1+z)": "lag_rest"},
}
# names used by the older scripts/gazelle_io.py CSV -> names used here
_LEGACY = {"fmn": "faint", "fmx": "bright", "avg": "mean",
           "fnt": "disc_faint", "brt": "disc_bright", "gal": "const"}

UNITS = {"pivot": "Angstrom (as in the input list)",
         "pivot_rest": "Angstrom", "fwhm": "Angstrom",
         "faint": "mJy", "bright": "mJy", "mean": "mJy", "rms": "mJy",
         "disc_faint": "mJy", "disc_bright": "mJy", "const": "mJy",
         "sys": "mJy", "lag": "d (observed frame)", "lag_rest": "d (rest frame)"}


def _num(s: str) -> float:
    return float(s.replace("D", "E").replace("d", "e"))


# ─────────────────────────────────────────────────────────────────────────────
#  Results table (fort.42 / .out)
# ─────────────────────────────────────────────────────────────────────────────
LATEX_COLUMNS = {
    "band": dict(key="band", head="Band", unit=""),
    "pivot": dict(key="pivot", head=r"$\lambda_{\rm pivot}$", unit=r"(\AA)",
                  err=False),
    "fwhm": dict(key="fwhm", head="FWHM", unit=r"(\AA)", err=False),
    "faint": dict(key="faint", head=r"$F_{\rm faint}$", unit="(mJy)"),
    "bright": dict(key="bright", head=r"$F_{\rm bright}$", unit="(mJy)"),
    "mean": dict(key="mean", head=r"$\bar F$", unit="(mJy)"),
    "rms": dict(key="rms", head=r"$\Delta F$", unit="(mJy)"),
    "disc_faint": dict(key="disc_faint", head=r"$F_{\rm faint} - F_{\rm const}$",
                       unit="(mJy)"),
    "disc_bright": dict(key="disc_bright",
                        head=r"$F_{\rm bright} - F_{\rm const}$", unit="(mJy)"),
    "const": dict(key="const", head=r"$F_{\rm const}$", unit="(mJy)"),
    "sys": dict(key="sys", head=r"$\sigma_{\rm sys}$", unit="(mJy)"),
    "lag": dict(key="lag_rest", head=r"$\tau$", unit="(d)"),
}
_FLUX_KEYS = {"faint", "bright", "mean", "rms", "disc_faint", "disc_bright",
              "const", "sys"}
LATEX_DEFAULT = ("band", "pivot", "mean", "rms", "const", "sys", "lag")


def _tex_band(b):
    """Filters in italics (u, B, g ...), spectral bins as they are."""
    b = str(b)
    if len(b) <= 2 and b.isalpha():
        return f"${b}$"
    return b.replace("_", r"\_")


def _pm(v, e, sig=1):
    r"""'$v \pm e$' rounded to the error: 1 significant figure, 2 when the
    error's leading digit is 1 (or always when sig=2)."""
    if not np.isfinite(e) or e <= 0:
        return f"${v:.3g}$"
    exp = int(np.floor(np.log10(e)))
    lead = int(e / 10 ** exp + 1e-9)
    n = 2 if (sig >= 2 or lead == 1) else 1
    dec = max(0, n - 1 - exp)
    ef = f"{round(e, dec):.{dec}f}"
    vf = f"{round(v, dec):.{dec}f}"
    if vf.startswith("-") and float(vf) == 0:
        vf = vf[1:]
    return f"${vf} \\pm {ef}$"


class GazelleResult:
    """
    Parsed Gazelle results table.

    Attributes
    ----------
    meta : dict
        agn, z, roa_shape, roa_delta (the timescale of the run), Xf, Xb, Xg,
        deltas (all ROA timescales with lags), source_file.
    fluxes : DataFrame
        One row per band: faint, bright, mean, rms (+ ``_err``), mJy.
    sed : DataFrame
        disc_faint, disc_bright, const, sys (+ ``_err``), mJy.
    lags : DataFrame
        Long format, one row per (band, delta): lag, lag_rest (+ ``_err``), d.

    Every table has ``band``, ``kind`` ('spec' for spectral bins named
    ``c<wave>``, else 'phot'), ``pivot``, ``pivot_rest`` and ``fwhm``.
    """

    def __init__(self, fluxes, sed, lags, meta):
        self.fluxes, self.sed, self.lags, self.meta = fluxes, sed, lags, meta

    # ── construction ─────────────────────────────────────────────────────────
    @classmethod
    def read(cls, path) -> "GazelleResult":
        """Read a Gazelle results file, or a CSV written by ``to_csv``."""
        path = Path(path)
        if path.suffix.lower() == ".csv":
            return read_csv(path)
        return read_out(path)

    # ── basic properties ─────────────────────────────────────────────────────
    @property
    def z(self) -> float:
        return float(self.meta.get("z", 0.0))

    @property
    def deltas(self) -> list:
        """ROA timescales (d) for which lags were written."""
        return sorted(self.lags["delta"].unique()) if len(self.lags) else []

    @property
    def bands(self) -> list:
        return list(self.table()["band"])

    def _default_delta(self):
        d = self.meta.get("roa_delta")
        if d is not None and np.any(np.isclose(self.deltas, d, atol=5e-3)):
            return float(np.asarray(self.deltas)[
                np.argmin(np.abs(np.asarray(self.deltas) - d))])
        return self.deltas[0] if self.deltas else None

    def lags_at(self, delta=None, ref=None) -> pd.DataFrame:
        """Lags for one ROA timescale (default: the run's own Delta).

        Gazelle writes lags relative to the zero point of X(t), not to a band
        (its lag-0 menu choice only changes the menu display). ``ref`` names a
        band to measure the lags from instead: its lag is subtracted from all
        bands, so the reference band sits at lag 0. Every error, the
        reference band's included, is kept as Gazelle gives it: each is the
        uncertainty of that band's lag relative to X(t)."""
        if delta is None:
            delta = self._default_delta()
        sel = np.isclose(self.lags["delta"], delta, atol=5e-3)
        if not sel.any():
            raise KeyError(f"No lags for Delta = {delta}; have {self.deltas}")
        L = self.lags[sel].drop(columns="delta").reset_index(drop=True)
        if ref is not None:
            r = L["band"] == ref
            if not r.any():
                raise KeyError(f"reference band {ref!r} not in the lag table")
            L = L.copy()
            for c in ("lag", "lag_rest"):
                if c in L:
                    L[c] = L[c] - float(L.loc[r, c].iloc[0])
        return L

    def table(self, delta=None, ref=None) -> pd.DataFrame:
        """Wide table: fluxes + SED components + lags (one timescale,
        optionally measured from reference band ``ref``)."""
        t = self.fluxes
        for df in (self.sed,
                   self.lags_at(delta, ref) if len(self.lags) else None):
            if df is None or not len(df):
                continue
            new = [c for c in df.columns if c not in t.columns or c in _KEYS]
            t = t.merge(df[new], on=_KEYS, how="outer", sort=False)
        order = {b: i for i, b in enumerate(self.fluxes["band"])}
        t = t.assign(_o=t["band"].map(order)).sort_values(
            "_o", kind="stable", na_position="last").drop(columns="_o")
        return t.reset_index(drop=True)

    def spectral(self, delta=None) -> pd.DataFrame:
        t = self.table(delta)
        return t[t["kind"] == "spec"].sort_values("pivot")

    def photometric(self, delta=None) -> pd.DataFrame:
        t = self.table(delta)
        return t[t["kind"] == "phot"].sort_values("pivot")

    def row(self, band, delta=None, ref=None) -> pd.Series:
        t = self.table(delta, ref)
        r = t[t["band"] == band]
        if not len(r):
            raise KeyError(f"band {band!r} not in Gazelle output")
        return r.iloc[0]

    def lag_reference(self, delta=None):
        """Band whose lag is closest to zero with the smallest error
        (Gazelle's reference band has lag 0 by construction)."""
        L = self.lags_at(delta)
        return L.loc[(L["lag"].abs() / L["lag_err"].clip(lower=1e-9)
                      + L["lag_err"]).idxmin(), "band"]

    def __repr__(self):
        return (f"GazelleResult({self.meta.get('agn', '?')}, z={self.z:.6f}, "
                f"ROA({self.meta.get('roa_shape', '?')} "
                f"{self.meta.get('roa_delta', '?')}), {len(self.fluxes)} bands, "
                f"lags at Delta = {self.deltas})")

    # ── export ───────────────────────────────────────────────────────────────
    def to_csv(self, path, delta=None, float_format="%.6g") -> Path:
        """Wide table as one CSV with ``# key = value`` metadata lines
        (``pd.read_csv(path, comment='#')`` also works)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        t = self.table(delta)
        meta = dict(self.meta, lag_delta=delta or self._default_delta())
        with open(path, "w") as fh:
            fh.write("# Gazelle output converted by gazelle_plot\n")
            for k, v in meta.items():
                fh.write(f"# {k} = {json.dumps(v)}\n")
            t.to_csv(fh, index=False, float_format=float_format)
        return path

    def to_latex(self, path=None, bands=None, columns=LATEX_DEFAULT,
                 delta=None, ref=None, rest=True, sig=1, caption=None,
                 label="tab:gazelle", env="table", band_names=None,
                 notes=True, ebmv=None) -> str:
        """
        Publication table (MNRAS-ready LaTeX) of the Gazelle results.

        Every value is printed as ``$v \\pm e$``, rounded to ``sig``
        significant figures of its error (1, or 2 when the error starts with
        1, as is usual; ``sig=2`` keeps two always).

        columns : any of ``LATEX_COLUMNS`` keys, in order. Default
            band, pivot, mean, rms, const, sys, lag.
        bands : bands to list, in order (default all, blue to red).
        ref : lags relative to this band (its row then reads 0 with its error;
            the caption says so). ``rest`` gives rest-frame lags.
        env : "table", "table*" (full width) or None (tabular only).
        band_names : dict band -> label, e.g. {"c1340": "1340"}; filters are
            set in italics.
        path : also write the text there.
        ebmv : the Milky Way E(B-V) Gazelle dereddened with (its AGN
            table's value), quoted in the caption. Gazelle corrects the data
            for Galactic extinction before fitting, so every flux in its
            table is dereddened; the generated caption says so whether or
            not the value is given.
        Returns the LaTeX string.
        """
        t = self.table(delta, ref).set_index("band")
        bands = list(bands) if bands is not None else list(
            t.sort_values("pivot").index)
        lagc = "lag_rest" if rest else "lag"
        cols = [LATEX_COLUMNS[c] if c != "lag" else
                dict(LATEX_COLUMNS["lag"], key=lagc) for c in columns]
        if ref is not None:
            for c in cols:
                if c["key"].startswith("lag"):
                    sub = ref if (len(ref) <= 2 and ref.isalpha()) \
                        else rf"\rm {ref}"
                    c["head"] = rf"$\tau - \tau_{{{sub}}}$"
        names = band_names or {}

        def cell(c, b):
            k = c["key"]
            if k == "band":
                return names.get(b, _tex_band(b))
            v = t.loc[b, k]
            if not np.isfinite(v):
                return "--"
            if c.get("err") is False or f"{k}_err" not in t:
                return f"{v:.0f}"
            return _pm(v, t.loc[b, f"{k}_err"], sig)

        head = " & ".join(c["head"] for c in cols) + r" \\"
        unit = " & ".join(c["unit"] for c in cols) + r" \\"
        body = "\n".join("    " + " & ".join(cell(c, b) for c in cols)
                          + r" \\" for b in bands)
        tab = (rf"\begin{{tabular}}{{l{'c' * (len(cols) - 1)}}}" "\n"
               r"  \hline" "\n  " + head + "\n  " + unit + "\n"
               r"  \hline" "\n" + body + "\n" r"  \hline" "\n"
               r"\end{tabular}")
        if env:
            d = delta or self._default_delta()
            cap = caption or (
                rf"Gazelle results for {self.meta.get('agn', 'the AGN')}"
                rf" (ROA {self.meta.get('roa_shape', '')}, $\Delta = {d:g}$\,d)."
                + (r" Mean and rms fluxes of the model"
                   r" $F = \bar F + \Delta F\,X(t-\tau)$;"
                   r" $F_{\rm const}$ is the flux at $X = X_g$; $\sigma_{\rm sys}$ is the"
                   r" extra error added in quadrature to the data."
                   if notes else "")
                + ((r" Fluxes are corrected for Galactic extinction"
                    + (rf" with $E(B-V) = {ebmv:g}$" if ebmv is not None
                       else "")
                    + r" (Seaton 1979; Nandy 1975; $R_V = 3.2$), as Gazelle"
                      r" dereddens the data before fitting.")
                   if any(c["key"] in _FLUX_KEYS for c in cols) else "")
                + (rf" Lags are {'rest-frame, ' if rest else 'observed-frame, '}"
                   + (rf"relative to {_tex_band(ref)}; each error is the"
                      r" uncertainty relative to $X(t)$." if ref else
                      r"relative to the driving light curve $X(t)$.")
                   if any(c["key"].startswith("lag") for c in cols) else ""))
            tab = (rf"\begin{{{env}}}" "\n" r"  \centering" "\n"
                   rf"  \caption{{{cap}}}" "\n" rf"  \label{{{label}}}" "\n"
                   + "\n".join("  " + l for l in tab.splitlines()) + "\n"
                   + rf"\end{{{env}}}")
        tab += "\n"
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(tab)
        return tab

    def to_csv_dir(self, outdir, float_format="%.6g") -> list:
        """Write fluxes.csv, sed.csv, lags.csv (all timescales) and
        meta.json to ``outdir``."""
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        out = []
        for name in ("fluxes", "sed", "lags"):
            p = outdir / f"{name}.csv"
            getattr(self, name).to_csv(p, index=False, float_format=float_format)
            out.append(p)
        p = outdir / "meta.json"
        p.write_text(json.dumps(dict(self.meta, units=UNITS), indent=1))
        out.append(p)
        return out


def _parse_header(line: str, block: str) -> list:
    names = COLUMN_NAMES.get(block, {})
    toks = line.split()
    cols = []
    for tok in toks:
        if tok == "+/-":
            cols.append(f"{cols[-1]}_err")
        else:
            key = tok.lower()
            cols.append(names.get(key, re.sub(r"[^0-9a-z_]+", "_", key).strip("_")))
    return cols


def _block_kind(title: str) -> str:
    t = title.lower()
    if "lags" in t:
        return "lags"
    if "xf" in t and "xg" in t:
        return "sed"
    return "fluxes"


def _title_meta(title: str) -> dict:
    meta = {}
    m = re.search(r"AGN\s+(.*?)\s+z\s+(" + _FLOAT + ")", title)
    if m:
        meta["agn"] = m.group(1).strip()
        meta["z"] = _num(m.group(2))
    m = re.search(r"ROA\(\s*(\w+)\s+(" + _FLOAT + r")", title)
    if m:
        meta["roa_shape"], meta["roa_delta"] = m.group(1), _num(m.group(2))
    for key, val in re.findall(r"\b(X[fbg])\s+(" + _FLOAT + ")", title):
        meta[key] = _num(val)
    return meta


def read_out(path) -> GazelleResult:
    """Parse a Gazelle results table (fort.42 / .out), any number of blocks."""
    path = Path(path)
    lines = path.read_text().splitlines()
    hdr = [i for i, l in enumerate(lines) if l.split()[:1] == ["pivot"]]
    if not hdr:
        raise ValueError(f"{path}: no 'pivot' header line; not a Gazelle table")
    meta = {"source_file": path.name}
    parts = {"fluxes": [], "sed": [], "lags": []}
    for b, h in enumerate(hdr):
        title = lines[h - 1].strip() if h > 0 else ""
        kind = _block_kind(title)
        tmeta = _title_meta(title)
        if kind == "lags":
            delta = tmeta.get("roa_delta", np.nan)
        else:
            # the first title holds the run's AGN, z and ROA timescale
            for k, v in tmeta.items():
                meta.setdefault(k, v)
        cols = _parse_header(lines[h], kind)
        start = h + 1
        if start < len(lines) and lines[start].split()[:1] and \
                lines[start].split()[0].startswith("("):
            start += 1
        stop = hdr[b + 1] - 1 if b + 1 < len(hdr) else len(lines)
        rows = []
        for l in lines[start:stop]:
            toks = l.split()
            if len(toks) <= len(cols):
                continue
            try:
                vals = [_num(t) for t in toks[:len(cols)]]
            except ValueError:
                continue
            rows.append(vals + [" ".join(toks[len(cols):])])
        df = pd.DataFrame(rows, columns=cols + ["band"])
        if kind == "lags":
            df.insert(0, "delta", delta)
        parts[kind].append(df)

    z = meta.get("z", 0.0)

    def finish(dfs):
        if not dfs:
            return pd.DataFrame(columns=["band", "kind", "pivot", "pivot_rest",
                                         "fwhm"])
        df = pd.concat(dfs, ignore_index=True)
        df["pivot_rest"] = df["pivot"] / (1 + z)
        df["kind"] = np.where(df["band"].str.fullmatch(r"c\d+(\.\d+)?"),
                              "spec", "phot")
        first = ["band", "kind", "pivot", "pivot_rest", "fwhm"]
        return df[first + [c for c in df.columns if c not in first]]

    fluxes, sed, lags = (finish(parts[k]) for k in ("fluxes", "sed", "lags"))
    if "lag_rest" not in lags.columns and "lag" in lags.columns:
        lags["lag_rest"] = lags["lag"] / (1 + z)
        lags["lag_rest_err"] = lags["lag_err"] / (1 + z)
    meta["deltas"] = sorted(float(d) for d in lags["delta"].unique()) \
        if len(lags) else []
    return GazelleResult(fluxes, sed, lags, meta)


def read_csv(path) -> GazelleResult:
    """Read a wide CSV written by ``GazelleResult.to_csv`` (or by the older
    ``scripts/gazelle_io.py``; its column names are translated)."""
    path = Path(path)
    meta = {}
    with open(path) as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            if "=" not in line:
                continue
            k, v = (s.strip() for s in line[1:].split("=", 1))
            if k == "units":
                continue
            try:
                meta[k] = json.loads(v)
            except ValueError:
                try:
                    meta[k] = float(v)
                except ValueError:
                    meta[k] = v
    if "roa_model" in meta:                        # gazelle_io.py names
        meta.setdefault("roa_shape", meta.pop("roa_model"))
        meta.setdefault("roa_delta", meta.pop("roa_value", None))
    t = pd.read_csv(path, comment="#")
    ren = {}
    for c in t.columns:
        base, err = (c[:-4], "_err") if c.endswith("_err") else (c, "")
        if base in _LEGACY:
            ren[c] = _LEGACY[base] + err
    t = t.rename(columns=ren)
    z = float(meta.get("z", 0.0))
    if "pivot_rest" not in t:
        t["pivot_rest"] = t["pivot"] / (1 + z)
    if "kind" not in t:
        t["kind"] = np.where(t["band"].astype(str).str.fullmatch(r"c\d+"),
                             "spec", "phot")
    key = ["band", "kind", "pivot", "pivot_rest", "fwhm"]
    pick = lambda cols: t[key + [c for c in cols if c in t.columns]]
    fluxes = pick(["faint", "faint_err", "bright", "bright_err", "mean",
                   "mean_err", "rms", "rms_err"])
    sed = pick(["disc_faint", "disc_faint_err", "disc_bright",
                "disc_bright_err", "const", "const_err", "sys", "sys_err"])
    lags = pick(["lag", "lag_err", "lag_rest", "lag_rest_err"]).copy()
    delta = meta.get("lag_delta", meta.get("roa_delta", np.nan))
    lags.insert(0, "delta", float(delta) if delta is not None else np.nan)
    meta["deltas"] = [float(lags["delta"].iloc[0])] if len(lags) else []
    return GazelleResult(fluxes.reset_index(drop=True),
                         sed.reset_index(drop=True),
                         lags.reset_index(drop=True), meta)


# ─────────────────────────────────────────────────────────────────────────────
#  Driving light curve X(t)
# ─────────────────────────────────────────────────────────────────────────────
class Driver:
    """Gazelle's normalised driving light curve X(t) ± sigma_X.

    ``data`` has columns t, X, X_err; ``t`` is as written in the file
    (``meta['time_label']`` gives Gazelle's description of it).
    """

    def __init__(self, data: pd.DataFrame, meta: dict):
        self.data, self.meta = data, meta

    @property
    def t(self):
        return self.data["t"].to_numpy(float)

    @property
    def X(self):
        return self.data["X"].to_numpy(float)

    @property
    def X_err(self):
        return self.data["X_err"].to_numpy(float)

    def __call__(self, t, lag=0.0):
        """X and sigma_X at times ``t - lag`` (linear interpolation;
        NaN outside the driver's time range)."""
        tt = np.asarray(t, float) - lag
        kw = dict(left=np.nan, right=np.nan)
        return (np.interp(tt, self.t, self.X, **kw),
                np.interp(tt, self.t, self.X_err, **kw))

    def to_csv(self, path) -> Path:
        path = Path(path)
        with open(path, "w") as fh:
            for k, v in self.meta.items():
                fh.write(f"# {k} = {json.dumps(v)}\n")
            self.data.to_csv(fh, index=False, float_format="%.8g")
        return path

    def __repr__(self):
        return (f"Driver({len(self.data)} points, t = {self.t.min():.2f}"
                f"-{self.t.max():.2f}, ROA({self.meta.get('roa_shape', '?')} "
                f"{self.meta.get('roa_delta', '?')}))")


def read_driver(path) -> Driver:
    """Read the X(t) file written by Gazelle's ``X`` command (gzl_X.txt)."""
    path = Path(path)
    meta = {"source_file": path.name}
    for line in path.read_text().splitlines():
        if not line.startswith("#"):
            continue
        meta.update(_title_meta(line))
        m = re.search(r"Col\s*1\s*:\s*(.*)", line)
        if m:
            meta["time_label"] = m.group(1).strip()
    d = np.loadtxt(path, comments="#", ndmin=2)
    data = pd.DataFrame(d[:, :3], columns=["t", "X", "X_err"])
    return Driver(data, meta)


# ─────────────────────────────────────────────────────────────────────────────
#  Input light curves (*.lis + data files)
# ─────────────────────────────────────────────────────────────────────────────
def extmag(wave, ebmv):
    """Milky Way extinction in magnitudes: Gazelle's EXTMAG (Seaton 1979 for
    1000-3704 A, Nandy 1975 table for longer wavelengths, R = 3.2)."""
    wave = np.atleast_1d(np.asarray(wave, float))
    xt = np.array([0., 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0,
                   2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7])
    et = np.array([0., 1.36, 1.64, 1.84, 2.04, 2.24, 2.44, 2.66, 2.88, 3.14,
                   3.36, 3.56, 3.77, 3.96, 4.15, 4.26, 4.40, 4.52, 4.64])
    x = 1e4 / wave
    out = np.empty_like(x)
    ir, opt = x <= 1.0, (x > 1.0) & (x < 2.7)
    uv1, uv2 = (x >= 2.7) & (x < 3.65), (x >= 3.65) & (x < 7.14)
    fuv = x >= 7.14
    out[ir] = et[1] * x[ir] ** 2
    out[opt] = np.interp(x[opt], xt, et)
    out[uv1] = 1.56 + 1.048 * x[uv1] + 1.01 / ((x[uv1] - 4.6) ** 2 + 0.280)
    out[uv2] = 2.29 + 0.848 * x[uv2] + 1.01 / ((x[uv2] - 4.6) ** 2 + 0.280)
    xf = np.minimum(x[fuv], 50.0)
    out[fuv] = 16.17 + xf * (-3.20 + 0.2975 * xf)
    out = ebmv * out
    return out if out.size > 1 else float(out[0])


def _to_mjy(flux, err, scale, ftype, wave):
    ftype = ftype.upper()
    if ftype == "MJY":
        return flux * scale, err * scale
    if ftype == "FNU":                                 # erg/s/cm2/Hz
        return flux * scale * 1e26, err * scale * 1e26
    if ftype == "FLAM":                                # erg/s/cm2/A
        f = scale * (wave ** 2) / 2.99792458e18 * 1e26
        return flux * f, err * f
    if ftype == "ABMAG":
        f = 3.631e6 * 10 ** (-0.4 * flux)
        return f, f * err * 0.4 * np.log(10)
    raise ValueError(f"unknown flux type {ftype!r}")


class LightCurveSet:
    """Gazelle input light curves, in mJy (dereddened like Gazelle does).

    ``info`` is the light-curve list as a DataFrame (pivot, fwhm, band,
    file, scale, ftype); ``curves[band]`` is a DataFrame t, flux, err.
    """

    def __init__(self, info: pd.DataFrame, curves: dict, meta: dict):
        self.info, self.curves, self.meta = info, curves, meta

    def __getitem__(self, band):
        return self.curves[band]

    def __iter__(self):
        return iter(self.curves)

    def __len__(self):
        return len(self.curves)

    def to_csv(self, path) -> Path:
        """All light curves in one long CSV: band, t, flux, err."""
        path = Path(path)
        pd.concat([df.assign(band=b) for b, df in self.curves.items()]
                  )[["band", "t", "flux", "err"]].to_csv(
            path, index=False, float_format="%.8g")
        return path

    def __repr__(self):
        return f"LightCurveSet({len(self)} bands, E(B-V) = {self.meta['ebmv']})"


def read_lclist(path, ebmv=None, bands=None) -> LightCurveSet:
    """
    Read a Gazelle light-curve list and the light curves it names.

    Columns of the list: pivot wavelength (A), bandwidth (A; Gazelle reads it
    as a FWHM although its prompt says rms), band name,
    light-curve file (relative to the list's folder), flux unit, flux type
    (MJY, FNU, FLAM or ABMAG). Each light-curve file has columns time, flux,
    error; ``#`` and ``!`` start comments.

    ebmv : Milky Way E(B-V) to deredden with, as Gazelle does (its AGN table
        lists E(B-V) for each of its AGN). Give the value Gazelle used, or 0
        explicitly if it used none; left as None the data are not dereddened
        and the plots warn, since undereddened data sit below Gazelle's model
        and offset every chi residual.
    bands : optional list of band names to read.
    """
    path = Path(path)
    rows = []
    for line in path.read_text().splitlines():
        line = line.split("!")[0].strip()
        if not line or line.startswith("#"):
            continue
        tok = line.split()
        if len(tok) < 4:
            continue
        rows.append(dict(pivot=float(tok[0]), fwhm=float(tok[1]),
                         band=tok[2], file=tok[3],
                         scale=float(tok[4]) if len(tok) > 4 else 1.0,
                         ftype=tok[5] if len(tok) > 5 else "MJY"))
    info = pd.DataFrame(rows)
    if bands is not None:
        info = info[info["band"].isin(bands)].reset_index(drop=True)
    curves = {}
    for _, r in info.iterrows():
        f = Path(r["file"])
        f = f if f.is_absolute() else path.parent / f
        d = np.loadtxt(f, comments=["#", "!"], ndmin=2, usecols=(0, 1, 2))
        d = d[np.argsort(d[:, 0], kind="stable")]
        flux, err = _to_mjy(d[:, 1], d[:, 2], r["scale"], r["ftype"],
                            r["pivot"])
        if ebmv:   # None or 0: not dereddened
            fac = 10 ** (0.4 * extmag(r["pivot"], ebmv))
            flux, err = flux * fac, err * fac
        curves[r["band"]] = pd.DataFrame(dict(t=d[:, 0], flux=flux, err=err))
    return LightCurveSet(info, curves, {"source_file": path.name,
                                        "ebmv": ebmv})
