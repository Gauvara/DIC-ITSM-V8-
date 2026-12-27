"""Uji OFFLINE jalur otomatis: komponen baris-perintah TIRUAN (tanpa akun/internet) + uji penyusun prompt.
    python uji_otomatis.py
"""
import json, os, shlex, sys, tempfile
from pathlib import Path

SHIM = r'''
import json, os, sys
a = sys.argv[1:]
if a[:2] == ["login", "status"]:
    print("Logged in using ChatGPT"); sys.exit(0)
if a and a[0] == "exec":
    val = lambda f: a[a.index(f) + 1]
    assert val("-s") == "workspace-write" and "--skip-git-repo-check" in a
    C, O, I = val("-C"), val("-o"), val("-i").split(",")
    prompt = sys.stdin.read()
    for f in I:
        assert os.path.exists(os.path.join(C, f)), f
    print("membaca %d foto ..." % len(I)); print("menjalankan kode ...")
    from PIL import Image
    Image.new("RGB", (320, 200), (40, 120, 200)).save(os.path.join(C, "peta_u.png"))
    open(os.path.join(C, "data.csv"), "w").write("x_px,y_px,u\n1,2,3.2\n")
    open(os.path.join(C, "analisis.py"), "w").write("import cv2\nprint('DIC')\n")
    open(O, "w", encoding="utf-8").write("Hasil analisis (tiruan): u maks 3.2 px.")
    json.dump({"args": a, "prompt": prompt}, open(os.environ["SHIM_LOG"], "w"))
    sys.exit(0)
sys.exit(2)
'''


def make_shim():
    d = Path(tempfile.mkdtemp())
    (d / "komponen_tiruan.py").write_text(SHIM)
    os.environ["ITSM_CLI"] = f"{shlex.quote(sys.executable)} {shlex.quote(str(d / 'komponen_tiruan.py'))}"
    os.environ["SHIM_LOG"] = str(d / "log.json")
    return d / "log.json"


if __name__ == "__main__":
    here = Path(__file__).resolve().parent; sys.path.insert(0, str(here))
    import pelaksana_lokal as pl, penyusun_prompt as pp
    log = make_shim()
    ok, t = pl.login_status(); assert ok, t
    # --- prompt: semua bawaan
    s = pp.Settings(); txt = pp.build_prompt(s, ["a.jpg", "b.jpg"], "sandbox")
    assert txt.count("pengguna tidak menetapkan") == 7 and "Belum dikalibrasi" in txt and "[DITETAPKAN" not in txt
    # --- prompt: sebagian diubah + kalibrasi
    s = pp.Settings(scale=0.2, unit="mm", height_value=100.0, line_px=500.0)
    s.params.update(subset_radius=20, cutoff=0.9, strain_kind="green", crack="vertical")
    txt = pp.build_prompt(s, ["foto/a.jpg"], "lokal")
    for must in ("1 px = 0.2 mm", "Tinggi spesimen = 100 mm", "terukur 500.0 px", "Subset radius = 20 mm (setara ~100.0 px",
                 "Cutoff korelasi = 0.9  [DITETAPKAN", "Jenis regangan = green", "retak berarah vertical", "subfolder foto/"):
        assert must in txt, must
    assert txt.count("pengguna tidak menetapkan") == 5       # spacing, search, sigma, strain radius, outlier
    # --- pelaksana lokal
    wd = Path(tempfile.mkdtemp()); (wd / "foto").mkdir()
    for n in ("img_00.jpg", "img_01.jpg"):
        (wd / "foto" / n).write_bytes(b"x")
    lines = []
    rc = pl.run_analysis(wd, ["foto/img_00.jpg", "foto/img_01.jpg"], txt, lines.append)
    ans, code, files = pl.collect(wd)
    assert rc == 0 and ans.startswith("Hasil analisis") and code[0][0] == "analisis.py"
    assert sorted(f.name for f in files) == ["data.csv", "peta_u.png"] and any("menjalankan" in l for l in lines)
    assert json.loads(log.read_text())["prompt"] == txt
    print("UJI OTOMATIS LULUS: login, penyusun prompt (bawaan vs ditetapkan, kalibrasi), jalankan, kumpulkan hasil.")
