"""Uji OFFLINE mesin DIC lokal: perpindahan/regangan sintetis yang jawabannya diketahui, lalu ekspor.
    python uji_lokal.py
"""
import tempfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import dic_engine as de
import dic_report as dr

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    W, H = 640, 400
    ref = cv2.GaussianBlur(rng.uniform(0, 255, (H, W)).astype(np.float32), (0, 0), 1.5)
    ref = np.clip((ref - ref.mean()) * 4 + 128, 0, 255)
    ex, tu, tv = 0.01, 3.4, -2.3                       # u = tu + ex*(x-W/2), v = tv
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    cur = cv2.remap(ref, ((X - tu + ex * W / 2) / (1 + ex)).astype(np.float32), (Y - tv).astype(np.float32),
                    cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    d = Path(tempfile.mkdtemp())
    Image.fromarray(ref.round().astype(np.uint8)).save(d / "a.png")
    Image.fromarray(cur.clip(0, 255).round().astype(np.uint8)).save(d / "b.png")
    roi = np.zeros((H, W), bool); roi[40:-40, 40:-40] = True
    res = de.analyze(d / "a.png", [d / "b.png"], de.Config(crack="off", subset_radius=15, spacing=16, search_radius=20), roi)
    f = res.frames[0]
    X, _ = np.meshgrid(res.xs, res.ys)
    eu = np.nanmax(np.abs(f.u - (tu + ex * (X - W / 2)))); ev = np.nanmax(np.abs(f.v - tv))
    print(f"galat maks u={eu:.4f} px, v={ev:.4f} px; exx={np.nanmean(f.exx):.5f}; eyy={np.nanmean(f.eyy):.5f}")
    assert eu < 0.05 and ev < 0.05 and abs(np.nanmean(f.exx) - ex) < 3e-4 and abs(np.nanmean(f.eyy)) < 3e-4
    files = dr.write_all(res, d / "out", 0.2, "mm")
    assert all(p.exists() for p in files)
    print("UJI LOKAL LULUS")
