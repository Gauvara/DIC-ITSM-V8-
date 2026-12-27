"""Klien REST minimal untuk OpenAI (hanya library standar Python + Pillow untuk memperkecil foto pratinjau).

Alur: unggah tiap foto (Files API) -> POST /v1/responses dengan tool `code_interpreter` (ChatGPT menulis & menjalankan
kode Python di sandbox miliknya) -> tunggu selesai (background + polling) -> ambil teks jawaban, kode yang dijalankan,
dan file hasil (PNG/CSV/...) yang dirujuk lewat anotasi `container_file_citation`.

Pengaturan lewat variabel lingkungan (bukan lewat GUI):
  OPENAI_API_KEY   kunci API (boleh juga diketik di aplikasi)
  OPENAI_MODEL     nama model; default di bawah. Ganti bila model tidak tersedia di akun Anda.
  OPENAI_BASE_URL  default https://api.openai.com/v1
"""
from __future__ import annotations
import base64, io, json, mimetypes, os, time, urllib.error, urllib.request, uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

DEFAULT_MODEL = "gpt-6.3-astra"   # sesuai dokumentasi Code Interpreter OpenAI saat aplikasi dibuat; dapat diganti via OPENAI_MODEL

class APIError(Exception):
    pass


def base_url() -> str:
    return os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")


def model_name() -> str:
    return os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)


def _req(method: str, path: str, key: str, body: Optional[bytes] = None, ctype: Optional[str] = None,
         timeout: int = 120):
    h = {"Authorization": f"Bearer {key}"}
    if ctype:
        h["Content-Type"] = ctype
    r = urllib.request.Request(base_url() + path, data=body, method=method, headers=h)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            msg = json.loads(raw)["error"]["message"]
        except Exception:
            msg = raw[:300].decode("utf-8", "replace")
        hint = {401: " (kode akses salah/tidak aktif)", 403: " (akses ditolak)",
                404: " (layanan/model tidak ditemukan; lihat README)",
                429: " (kuota/saldo habis atau terlalu banyak permintaan)"}.get(e.code, "")
        raise APIError(f"HTTP {e.code}{hint}: {msg}") from None
    except urllib.error.URLError as e:
        raise APIError(f"Tidak dapat terhubung ke layanan: {e.reason}") from None


def _json(method, path, key, obj=None, timeout=120):
    data = None if obj is None else json.dumps(obj).encode()
    return json.loads(_req(method, path, key, data, "application/json" if data else None, timeout))


def upload_file(key: str, filename: str, data: bytes, purpose: str = "assistants") -> str:
    b = uuid.uuid4().hex
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    parts = (f"--{b}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\n{purpose}\r\n"
             f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
             f"Content-Type: {mime}\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    return json.loads(_req("POST", "/files", key, parts, f"multipart/form-data; boundary={b}", 600))["id"]


def vision_data_url(data: bytes, max_side: int = 2048) -> str:
    """Perkecil (hanya untuk 'penglihatan' model) agar permintaan tidak terlalu besar; berkas asli tetap diunggah utuh."""
    from PIL import Image
    im = Image.open(io.BytesIO(data)); im.load()
    if max(im.size) > max_side:
        s = max_side / max(im.size); im = im.resize((round(im.width * s), round(im.height * s)))
    if im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@dataclass
class ChatGPTResult:
    text: str = ""
    code: List[str] = field(default_factory=list)
    files: List[Tuple[str, bytes]] = field(default_factory=list)   # (nama, isi)
    response_id: str = ""
    status: str = ""
    usage: dict = field(default_factory=dict)
    cites: List[tuple] = field(default_factory=list, repr=False)   # (container_id, file_id, nama)


def _parse(resp: dict) -> ChatGPTResult:
    r = ChatGPTResult(response_id=resp.get("id", ""), status=resp.get("status", ""), usage=resp.get("usage") or {})
    cites = []
    for it in resp.get("output", []):
        if it.get("type") == "code_interpreter_call" and it.get("code"):
            r.code.append(it["code"])
        if it.get("type") == "message":
            for c in it.get("content", []):
                if c.get("type") == "output_text":
                    r.text += c.get("text", "") + "\n"
                    for a in c.get("annotations", []) or []:
                        if a.get("type") == "container_file_citation":
                            cites.append((a["container_id"], a["file_id"], a.get("filename") or a["file_id"]))
    r.cites = list(dict.fromkeys(cites))
    return r


def run_analysis(key: str, images: List[Tuple[str, bytes]], prompt: str, progress: Callable[[str], None] = print,
                 cancelled: Callable[[], bool] = lambda: False, poll_every: float = 3.0,
                 max_wait: float = 1800.0) -> ChatGPTResult:
    """images: [(nama_berkas_ASCII, bytes), ...]; pertama = referensi. Mengembalikan ChatGPTResult."""
    if len(images) < 2:
        raise APIError("Butuh minimal 1 foto referensi dan 1 foto deformasi.")
    ids = []
    try:
        for i, (name, data) in enumerate(images, 1):
            progress(f"Mengunggah foto {i}/{len(images)}: {name} ({len(data)/1e6:.1f} MB) ...")
            ids.append(upload_file(key, name, data))
        content = [{"type": "input_text", "text": prompt}]
        for name, data in images:
            content.append({"type": "input_text", "text": f"Foto berikut: {name}"})
            content.append({"type": "input_image", "image_url": vision_data_url(data)})
        body = {"model": model_name(), "input": [{"role": "user", "content": content}],
                "tools": [{"type": "code_interpreter", "container": {"type": "auto", "file_ids": ids}}],
                "tool_choice": "required", "store": True}
        progress("Mengirim permintaan ...")
        try:
            resp = _json("POST", "/responses", key, dict(body, background=True), 300)
        except APIError as e:
            if "background" not in str(e).lower():
                raise
            progress("Memakai mode biasa (bisa lama) ...")
            resp = _json("POST", "/responses", key, body, 1800)
        t0 = time.time()
        while resp.get("status") in ("queued", "in_progress"):
            if cancelled():
                try:
                    _json("POST", f"/responses/{resp['id']}/cancel", key, {}, 30)
                except Exception:
                    pass
                raise APIError("Dibatalkan oleh pengguna.")
            if time.time() - t0 > max_wait:
                raise APIError("Waktu tunggu habis (30 menit).")
            progress(f"Analisis sedang berjalan ... {int(time.time()-t0)} dtk")
            time.sleep(poll_every)
            resp = _json("GET", f"/responses/{resp['id']}", key, None, 120)
        if resp.get("status") != "completed":
            err = (resp.get("error") or {}).get("message") or (resp.get("incomplete_details") or {})
            raise APIError(f"Respons berakhir dengan status '{resp.get('status')}': {err}")
        res = _parse(resp)
        files = []
        for cid, fid, name in res.cites:
            progress(f"Mengunduh file hasil: {name}")
            try:
                files.append((Path(name).name, _req("GET", f"/containers/{cid}/files/{fid}/content", key, None, None, 300)))
            except APIError as e:
                progress(f"  gagal mengunduh {name}: {e}")
        res.files = files
        return res
    finally:
        for fid in ids:                           # bersihkan foto yang diunggah (upaya terbaik)
            try:
                _req("DELETE", f"/files/{fid}", key, None, None, 30)
            except Exception:
                pass
