"""Synthetic verification: known affine deformations -> compare DIC vs analytic ground truth.
Run:  python demo_synthetic.py            (writes figures/CSV to output/demo_synthetic/)
"""
import sys, time
from dataclasses import dataclass
import numpy as np
import matplotlib
matplotlib.use("Agg")
from scipy import ndimage as ndi
from dic2d import (DICParams, AnalysisConfig, Calibration, ImageSequence, run_analysis, save_outputs,
                   roi_from_rectangle)
from dic2d.strain import strain_from_gradients


def make_speckle(shape, seed=0):
    rng = np.random.default_rng(seed)
    s = ndi.gaussian_filter(rng.random(shape), 1.8) + 0.5 * ndi.gaussian_filter(rng.random(shape), 4.0)
    return (s - s.min()) / (s.max() - s.min())


@dataclass
class AffineCase:
    name: str
    t: tuple          # translation at image centre (px)
    G: np.ndarray     # displacement gradient [[dudx,dudy],[dvdx,dvdy]]

    def U(self, X, Y, c):
        dx, dy = X - c[0], Y - c[1]
        return (self.t[0] + self.G[0, 0] * dx + self.G[0, 1] * dy,
                self.t[1] + self.G[1, 0] * dx + self.G[1, 1] * dy)


def render_deformed(ref, case, noise=0.0, seed=1):
    """g(x') = f(X) with x' = X + U(X); inverse by fixed-point iteration; cubic interpolation."""
    h, w = ref.shape; c = ((w - 1) / 2, (h - 1) / 2)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    X, Y = xx.copy(), yy.copy()
    for _ in range(25):
        u, v = case.U(X, Y, c); X, Y = xx - u, yy - v
    g = ndi.map_coordinates(ref, [Y, X], order=3, mode="nearest")
    if noise > 0:
        g = g + np.random.default_rng(seed).normal(0, noise, g.shape)
    return g, c


def run_case(case, kind, shape=(320, 320), noise=0.004, params=None):
    ref0 = make_speckle(shape)
    cur, c = render_deformed(ref0, case, noise)
    ref = ref0 + np.random.default_rng(7).normal(0, noise, shape)
    seq = ImageSequence.from_arrays(ref, [cur], [case.name])
    cfg = AnalysisConfig(params or DICParams(subset_radius=15, spacing=12, corr_cutoff=0.9),
                         strain_radius=2, strain_kind=kind)
    t0 = time.time(); res = run_analysis(seq, None, cfg, progress=None); dt = time.time() - t0
    d, s = res.displacements[0], res.strains[0]
    ut, vt = case.U(d.X, d.Y, c)
    m = d.valid
    G = case.G
    exx, eyy, exy, e1, e2, _, _ = strain_from_gradients(G[0, 0], G[0, 1], G[1, 0], G[1, 1], kind)
    ms = s.valid
    return dict(name=case.name, kind=kind, n=int(m.sum()), N=int(d.roi.sum()), time=dt,
                u_rmse=np.sqrt(np.mean((d.u[m] - ut[m]) ** 2)), v_rmse=np.sqrt(np.mean((d.v[m] - vt[m]) ** 2)),
                exx_err=np.mean(np.abs(s.exx[ms] - exx)), eyy_err=np.mean(np.abs(s.eyy[ms] - eyy)),
                exy_err=np.mean(np.abs(s.exy[ms] - exy)), truth=(exx, eyy, exy),
                mean=(np.mean(s.exx[ms]), np.mean(s.eyy[ms]), np.mean(s.exy[ms]))), (seq, res)


def main():
    th = np.deg2rad(1.0)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) - np.eye(2)
    cases = [("engineering", AffineCase("translation", (3.37, -2.21), np.zeros((2, 2)))),
             ("green", AffineCase("rotation_1deg", (0.0, 0.0), R)),
             ("engineering", AffineCase("tension", (0.8, -0.4), np.array([[0.01, 0], [0, -0.003]]))),
             ("engineering", AffineCase("shear", (0.0, 0.0), np.array([[0, 0.02], [0, 0]]))),
             ("green", AffineCase("large_strain_5pct", (1.5, -0.7), np.array([[0.05, 0.01], [-0.01, -0.02]])))]
    ok_all = True
    print(f"{'case':20s}{'kind':12s}{'valid':>10s}{'RMSE u':>9s}{'RMSE v':>9s}{'|dExx|':>10s}{'|dEyy|':>10s}{'|dExy|':>10s}  t(s)  result")
    last = None
    for kind, c in cases:
        r, last = run_case(c, kind)
        ok = (r["u_rmse"] < 0.02 and r["v_rmse"] < 0.02 and max(r["exx_err"], r["eyy_err"], r["exy_err"]) < 5e-4
              and r["n"] > 0.95 * r["N"])
        ok_all &= ok
        print(f"{r['name']:20s}{r['kind']:12s}{r['n']:>5d}/{r['N']:<4d}{r['u_rmse']:9.4f}{r['v_rmse']:9.4f}"
              f"{r['exx_err']:10.2e}{r['eyy_err']:10.2e}{r['exy_err']:10.2e} {r['time']:5.1f}  {'PASS' if ok else 'FAIL'}")
    # multi-step tension ramp with calibration, ROI and exports
    ref0 = make_speckle((360, 360), 3); curs = []
    for k in range(1, 6):
        g, _ = render_deformed(ref0, AffineCase("r", (0, 0), np.array([[0.004 * k, 0], [0, -0.0012 * k]])), 0.003, k)
        curs.append(g)
    seq = ImageSequence.from_arrays(ref0, curs, [f"load_{k:02d}" for k in range(1, 6)], Calibration(0.05, "mm"))
    roi = roi_from_rectangle(seq.shape, 40, 40, 320, 320)
    for mode in ("cumulative", "incremental"):
        res = run_analysis(seq, roi, AnalysisConfig(DICParams(15, 12), mode=mode), progress=None)
        e = [np.nanmean(s.exx) for s in res.strains]
        print(f"ramp [{mode}] mean exx per step:", np.round(e, 5), "(truth 0.004*k)")
    save_outputs(res, seq, "output/demo_synthetic")
    print("Figures/CSV ->", "output/demo_synthetic/")
    print("ALL PASS" if ok_all else "SOME FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
