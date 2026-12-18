"""Tests for gazelle_plot. Run: pytest tests

Use a small synthetic Gazelle table written in Gazelle's own format, and the
simulated run from gazelle_plot.make_demo."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest

import gazelle_plot as gp

SYNTH = """
  AGN Test AGN z   5.00000000E-02  ROA( G   1.50000000      )
 pivot fwhm     fmn   +/-     fmx   +/-     avg   +/-     rms   +/-
   (A)   (A)   (mJy) (mJy)   (mJy) (mJy)   (mJy) (mJy)   (mJy) (mJy)
  1500    15   4.000 0.300  12.000 0.300   8.000 0.050   2.000 0.050 c1500
  4400    85   9.000 0.100  13.000 0.100  11.000 0.010   1.000 0.010 B
  Disk Xf  -2.00000000      Xb   2.00000000      Xg  -3.50000000
 pivot fwhm     fnt   +/-     brt   +/-     gal   +/-     sys   +/-
   (A)   (A)   (mJy) (mJy)   (mJy) (mJy)   (mJy) (mJy)   (mJy) (mJy)
  1500    15   3.000 0.400  11.000 0.400   1.000 0.300   0.100 0.010 c1500
  4400    85   1.500 0.200   5.500 0.200   7.500 0.100   0.050 0.005 B
  Disk lags ROA( G 3.00 )
 pivot fwhm      lag  +/- lag/(1+z) +/-
   (A)   (A)     (d)  (d)      (d)  (d)
  1500    15  -1.050 0.420  -1.000 0.400 c1500
  4400    85   0.000 0.100   0.000 0.095 B
  Disk lags ROA( G 1.50 )
 pivot fwhm      lag  +/- lag/(1+z) +/-
   (A)   (A)     (d)  (d)      (d)  (d)
  1500    15  -2.100 0.840  -2.000 0.800 c1500
  4400    85   0.000 0.105   0.000 0.100 B
"""


@pytest.fixture
def synth(tmp_path):
    p = tmp_path / "fort.42"
    p.write_text(SYNTH)
    return gp.read_out(p)


def test_blocks_and_meta(synth):
    m = synth.meta
    assert m["agn"] == "Test AGN" and m["z"] == pytest.approx(0.05)
    assert m["roa_shape"] == "G" and m["roa_delta"] == pytest.approx(1.5)
    assert (m["Xf"], m["Xb"], m["Xg"]) == (-2.0, 2.0, -3.5)
    assert synth.deltas == [1.5, 3.0]
    assert list(synth.fluxes["kind"]) == ["spec", "phot"]
    assert synth.fluxes.loc[0, "pivot_rest"] == pytest.approx(1500 / 1.05)


def test_default_lags_are_the_runs_delta(synth):
    L = synth.lags_at()
    assert L.loc[L.band == "c1500", "lag"].item() == pytest.approx(-2.1)
    L3 = synth.lags_at(3.0)
    assert L3.loc[L3.band == "c1500", "lag"].item() == pytest.approx(-1.05)
    with pytest.raises(KeyError):
        synth.lags_at(7.0)


def test_csv_roundtrip(synth, tmp_path):
    p = synth.to_csv(tmp_path / "t.csv")
    back = gp.read(p)
    assert back.meta["agn"] == "Test AGN"
    a, b = synth.table(), back.table()
    for c in ("mean", "rms", "const", "lag", "lag_err"):
        np.testing.assert_allclose(a[c], b[c])
    files = synth.to_csv_dir(tmp_path / "dir")
    assert all(f.exists() for f in files)


def test_model_relations(synth):
    t, m = synth.table(), synth.meta
    np.testing.assert_allclose(t["faint"], t["mean"] + t["rms"] * m["Xf"])
    np.testing.assert_allclose(t["const"], t["mean"] + t["rms"] * m["Xg"])


def test_extmag_matches_gazelle():
    # Seaton (1979) UV formula and Nandy table, E(B-V) = 1
    x = 1e4 / 1500.0
    assert gp.extmag(1500.0, 1.0) == pytest.approx(
        2.29 + 0.848 * x + 1.01 / ((x - 4.6) ** 2 + 0.28))
    assert gp.extmag(5000.0, 1.0) == pytest.approx(3.56)
    assert gp.extmag(5000.0, 0.0) == 0.0


def test_plots_run(synth):
    gp.use_style()
    for fn in (gp.plot_lag_spectrum, gp.plot_sed, gp.plot_fluxflux):
        fig, _ = fn(synth)
        matplotlib.pyplot.close(fig)
    fig, _ = gp.plot_lag_spectrum(synth, delta="all")
    fig, _ = gp.plot_lag_distributions(synth, bands=["c1500", "B"])


def test_reference_band(synth):
    L = synth.lags_at(ref="B")
    assert L.loc[L.band == "B", ["lag", "lag_err"]].values.tolist() == [[0, 0.105]]
    assert L.loc[L.band == "c1500", "lag"].item() == pytest.approx(-2.1)
    L2 = synth.lags_at(ref="c1500").set_index("band")
    assert L2.loc["B", "lag"] == pytest.approx(2.1)
    assert L2.loc["c1500", "lag_err"] == pytest.approx(0.84)   # kept
    with pytest.raises(KeyError):
        synth.lags_at(ref="nope")
    gp.use_style()
    fig, _ = gp.plot_lag_spectrum(synth, ref="c1500", legend=False,
                                  label_bands=False)
    fig, _ = gp.plot_lag_distributions(synth, ref="B")


def test_single_lightcurve(synth):
    import pandas as pd
    t = np.linspace(0, 50, 40)
    lc = pd.DataFrame(dict(t=t, flux=8 + 2 * np.sin(t / 5), err=0.1 + 0 * t))
    drv = gp.Driver(pd.DataFrame(dict(t=t, X=np.sin(t / 5), X_err=0.02 + 0 * t)),
                    dict(roa_shape="G", roa_delta=1.5))
    gp.use_style()
    fig, ax = gp.plot_lightcurve(synth, lc, "c1500", drv, ref="B")
    assert list(ax["lc"]) == ["c1500"] and "driver" in ax
    fig, ax = gp.plot_lightcurve(synth, lc, "c1500", drv, show_driver=False)
    assert "driver" not in ax
    fig, ax = gp.plot_lightcurve(synth, lc, "c1500", drv, mjd=(10, 20))
    assert ax["lc"]["c1500"].get_xlim() == (10, 20)


def test_latex(synth):
    from gazelle_plot.io import _pm
    assert _pm(14.0183, 0.0113) == r"$14.018 \pm 0.011$"
    assert _pm(0.1234, 0.24) == r"$0.1 \pm 0.2$"
    assert _pm(-0.01, 0.2) == r"$0.0 \pm 0.2$"
    tex = synth.to_latex(ref="B")
    assert tex.startswith(r"\begin{table}") and r"\tau_{B}" in tex
    assert tex.count(r"\\") == 2 + len(synth.bands)
    assert synth.to_latex(env=None).startswith(r"\begin{tabular}")


def test_demo_run(tmp_path):
    p = gp.make_demo(tmp_path / "demo", gap=(60, 80))
    r, d = gp.read(p["results"]), gp.read_driver(p["driver"])
    lcs = gp.read_lclist(p["lis"], ebmv=0)
    t, m = r.table(), r.meta
    assert len(t) == 20 and (t["kind"] == "spec").sum() == 12
    assert np.abs(t["faint"] - (t["mean"] + t["rms"] * m["Xf"])).max() < 5e-3
    assert np.abs(t["disc_faint"] - t["rms"] * (m["Xf"] - m["Xg"])).max() < 5e-3
    assert gp.check_consistency(r, d)
    assert set(lcs.curves) == set(r.bands)
    gap = (d.t > 60065) & (d.t < 60075)
    assert d.X_err[gap].min() > 10 * np.median(d.X_err[~gap])
    for b in ("u", "z"):
        chi = gp.residuals(r, b, d, lcs[b])["chi"]
        assert 0.5 < np.std(chi) < 2
    gp.use_style()
    fig, _ = gp.plot_lightcurves(r, lcs, d, bands=["u", "B", "z"], ref="B")
    fig, _ = gp.plot_fluxflux(r, lcs=lcs, driver=d)


def test_driver_ylim_ignores_unbounded_envelope():
    import pandas as pd
    t = np.linspace(0, 300, 601)
    X = np.sin(t / 20)
    e = np.where((t > 100) & (t < 200), 1e5, 0.02)      # seasonal gap
    drv = gp.Driver(pd.DataFrame(dict(t=t, X=X, X_err=e)), {})
    gp.use_style()
    fig, ax = gp.plot_driver(drv)
    lo, hi = ax.get_ylim()
    assert -2 < lo < -1 and 1 < hi < 2


def test_roa_and_gazelle_model(tmp_path):
    # ROA = Gazelle's weighted running average with a 1/cosh window
    t = np.array([0.0, 1.0, 2.0])
    f, sf = gp.roa(t, np.array([1.0, 2.0, 3.0]), np.ones(3), [1.0], "C", 1.0)
    w = 1 / np.cosh(np.array([-1.0, 0.0, 1.0]))
    assert f[0] == pytest.approx(np.sum(w * [1, 2, 3]) / w.sum())
    assert sf[0] == pytest.approx(1 / np.sqrt(w.sum()))
    p = gp.make_demo(tmp_path / "d")
    r, d, l = gp.read(p["results"]), gp.read_driver(p["driver"]), gp.read_lclist(p["lis"], ebmv=0)
    g = gp.residuals(r, "B", d, l["B"])                     # Gazelle's model
    s = gp.residuals(r, "B", d, l["B"], method="shift")     # X(t - tau)
    assert np.isfinite(g.chi).all() and np.isfinite(s.chi).all()
    row = r.row("z")
    z = gp.model_lightcurve(r, "z", d, t=[60050.0], include_lag=False)
    xs, _, _ = gp.gazelle_x(r, d, [60050.0])
    assert z.model[0] == pytest.approx(row["mean"] + row["rms"] * xs[0])
    # current Gazelle: x~ at t - tau; the demo is simulated with it
    z = gp.model_lightcurve(r, "z", d, t=[60050.0])
    xs, _, _ = gp.gazelle_x(r, d, [60050.0 - row["lag"]])
    assert z.model[0] == pytest.approx(row["mean"] + row["rms"] * xs[0],
                                       rel=1e-6)
    for m in gp.METHODS:
        gp.residuals(r, "B", d, l["B"], method=m)
    sys = {m: gp.rebuild_sys(r, "z", d, l["z"], method=m)
           for m in ("gazelle", "gazelle_dxdt")}
    true = r.row("z")["sys"]
    assert abs(sys["gazelle"] - true) < abs(sys["gazelle_dxdt"] - true) + 1e-3
    with pytest.raises(ValueError):
        gp.model_lightcurve(r, "z", d, method="nope")


def test_latex_states_dereddening(synth):
    assert "Galactic extinction" in synth.to_latex()
    assert "E(B-V) = 0.011" in synth.to_latex(ebmv=0.011)
    assert "Galactic extinction" not in synth.to_latex(columns=("band", "lag"))


def test_cli(tmp_path):
    from gazelle_plot.cli import main
    p = gp.make_demo(tmp_path / "d")
    out = tmp_path / "o"
    main([str(p["results"]), "--driver", str(p["driver"]), "--lis",
          str(p["lis"]), "--ebmv", "0", "--ref", "B", "--latex",
          "--formats", "png", "--out", str(out)])
    assert (out / "lightcurves.png").exists() and (out / "table.tex").exists()
