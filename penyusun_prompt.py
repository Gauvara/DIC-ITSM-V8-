"""Menyusun teks permintaan (prompt) dari pengaturan di GUI.

Aturan:
* Kalibrasi (skala, satuan, tinggi spesimen) dan parameter DIC masuk ke prompt.
* Parameter yang masih bernilai bawaan -> asisten diminta memilih nilai OPTIMAL sendiri.
* Parameter yang diubah pengguna -> DITETAPKAN dan harus dipatuhi persis.
* ROI, seed, dan garis ukur skala TIDAK ikut dikirim (hanya alat bantu di layar).
"""
from __future__ import annotations
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

DEFAULTS: Dict[str, object] = dict(subset_radius=15, spacing=10, search_radius=25, cutoff=0.85, sigma=0.0,
                                   strain_radius=2, outlier_floor=1.0, strain_kind="engineering",
                                   mode="cumulative", crack="auto", min_cod=0.5)


@dataclass
class Settings:
    scale: float = 1.0                        # satuan per piksel
    unit: str = "px"
    height_value: Optional[float] = None      # tinggi spesimen sebenarnya (dalam `unit`)
    line_px: Optional[float] = None           # panjang garis tinggi spesimen pada foto (px)
    params: Dict[str, object] = field(default_factory=lambda: dict(DEFAULTS))

    def changed(self, key) -> bool:
        a, b = self.params[key], DEFAULTS[key]
        return abs(float(a) - float(b)) > 1e-12 if isinstance(b, (int, float)) else str(a) != str(b)

    @property
    def is_px(self) -> bool:
        return self.unit.strip().lower() in ("px", "")

    @property
    def calibrated(self) -> bool:
        return not (self.is_px and abs(self.scale - 1.0) < 1e-12)


def _n(v) -> str:
    return f"{float(v):g}"


def _len(s: Settings, v) -> str:
    if s.is_px or s.scale <= 0:
        return f"{_n(v)} px"
    return f"{_n(v)} {s.unit} (setara ~{float(v) / s.scale:.1f} px pada foto)"


def calibration_text(s: Settings) -> str:
    if not s.calibrated:
        return "Belum dikalibrasi: semua ukuran dalam piksel (px)."
    t = [f"Skala: 1 px = {_n(s.scale)} {s.unit} (satuan hasil: {s.unit})."]
    if s.height_value:
        t.append(f"Tinggi spesimen = {_n(s.height_value)} {s.unit}" +
                 (f" (terukur {s.line_px:.1f} px pada foto)." if s.line_px else "."))
    return " ".join(t)


def parameter_lines(s: Settings) -> List[str]:
    P = s.params
    items = [("subset_radius", "Subset radius", "subset berukuran (2r+1)x(2r+1) piksel", True),
             ("spacing", "Spacing", "jarak antar titik grid evaluasi", True),
             ("search_radius", "Search radius", "jangkauan pencarian awal kasar (+/-)", True),
             ("cutoff", "Cutoff korelasi", "skor minimum C_ZNCC = 1 - ZNSSD/2 (rentang -1..1, tanpa satuan) agar titik dianggap valid", False),
             ("sigma", "Pre-smoothing sigma", "sigma Gaussian pelicin gambar sebelum korelasi (0 = tanpa pelicin)", True),
             ("strain_radius", "Strain radius", "jendela regangan (2R+1)x(2R+1) TITIK GRID, bukan piksel", False),
             ("outlier_floor", "Batas outlier", "lompatan perpindahan maksimum terhadap median tetangga; di atasnya titik dibuang", True)]
    out = []
    for key, name, desc, is_len in items:
        if s.changed(key):
            val = _len(s, P[key]) if is_len else _n(P[key])
            out.append(f"- {name} = {val}  [DITETAPKAN PENGGUNA - wajib dipakai persis] ({desc})")
        else:
            out.append(f"- {name}: pengguna tidak menetapkan -> pilih nilai OPTIMAL sendiri sesuai tekstur dan resolusi foto, "
                       f"lalu laporkan nilainya ({desc})")
    if s.changed("strain_kind"):
        out.append(f"- Jenis regangan = {P['strain_kind']}  [DITETAPKAN PENGGUNA]")
    if s.changed("mode"):
        out.append(f"- Mode step = {P['mode']}  [DITETAPKAN PENGGUNA] (cumulative: tiap foto vs referensi; incremental: antar foto berurutan lalu dijumlahkan)")
    if s.changed("crack") and P["crack"] == "off":
        out.append("- Analisis retak: dimatikan  [DITETAPKAN PENGGUNA]")
    elif s.changed("crack"):
        out.append(f"- Analisis retak: retak berarah {P['crack']}; lompatan minimum deteksi = {_len(s, P['min_cod'])}  [DITETAPKAN PENGGUNA]")
    return out


def build_prompt(s: Settings, names: List[str], mode: str = "sandbox", python_exe: Optional[str] = None) -> str:
    """mode='lokal': dijalankan di komputer pengguna (folder kerja, subfolder foto/). mode='sandbox': foto terlampir di chat/sandbox."""
    py = python_exe or sys.executable
    files = "\n".join(f"  {i}. {n}" for i, n in enumerate(names))
    if mode == "lokal":
        env = (f"Foto ada di subfolder foto/ pada folder kerja saat ini. Gunakan Python di komputer ini ({py}; umumnya tersedia: numpy, scipy, "
               "scikit-image, matplotlib, opencv, pillow - periksa dengan import). Tidak ada internet: JANGAN memasang paket. "
               "Simpan SEMUA keluaran (PNG, CSV, skrip .py) langsung di folder kerja, bukan di foto/.")
    else:
        env = "Foto terlampir dan juga tersedia sebagai berkas di sandbox python (periksa isi /mnt/data dengan python tool)."
    return f"""Anda adalah ahli Digital Image Correlation (DIC) 2D untuk mekanika eksperimental.

DATA (urutan: 0 = REFERENSI/kondisi awal, sisanya foto DEFORMASI berurutan):
{files}
{env}

KALIBRASI
{calibration_text(s)}

PARAMETER DIC
Parameter bertanda DITETAPKAN PENGGUNA wajib dipakai persis dan dicantumkan di laporan. Untuk yang tidak ditetapkan, pilih nilai optimal sendiri.
{chr(10).join(parameter_lines(s))}

TUGAS: lakukan analisis DIC 2D yang SESUNGGUHNYA dengan menjalankan kode (hitung, jangan menaksir secara visual):
1. Baca foto sebagai grayscale float; tentukan ROI yang wajar sendiri (buang cap waktu/teks, alat pembebanan, tepi spesimen).
2. Korelasi berbasis subset (ZNSSD/ZNCC) pada grid reguler, pencarian kasar lalu penyempurnaan sub-piksel (mis. IC-GN atau Lucas-Kanade
   affine berbasis OpenCV/scikit-image/scipy), tiap foto deformasi terhadap referensi sesuai parameter di atas.
3. Hitung medan perpindahan u (x) dan v (y), lalu regangan exx, eyy, exy (plane-fit kuadrat terkecil lokal pada jendela regangan);
   tandai titik tidak valid memakai skor korelasi dan batas outlier. Laporkan dalam satuan kalibrasi (dan piksel).
4. Bila terlihat retak/diskontinuitas: lacak jalurnya dan hitung Crack Opening Displacement (bukaan dan geser) sepanjang retak;
   jangan menghitung regangan melintasi retak.
5. Simpan hasil sebagai berkas: peta berwarna (PNG) untuk u, v, exx, eyy, exy tiap foto deformasi, dan data titik
   (CSV: x_px, y_px, u, v, exx, eyy, exy, corr_score, valid), serta skrip .py yang Anda pakai.

LAPORAN (bahasa Indonesia): parameter yang dipakai (tandai mana yang dipilih sendiri), tabel angka kunci per foto (rentang u, v; regangan
representatif; COD maksimum bila ada), persentase titik valid, interpretasi singkat, dan keterbatasan/ketidakpastian. Jangan mengarang
angka: semua nilai harus berasal dari hasil perhitungan Anda."""
