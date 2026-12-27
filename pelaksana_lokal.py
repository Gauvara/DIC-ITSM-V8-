"""Menjalankan analisis secara otomatis lewat komponen baris-perintah yang sudah terpasang di komputer (login akun langganan,
tanpa kunci akses). Komponen: program `codex` (npm install -g @openai/codex). Dapat diganti lewat variabel ITSM_CLI.
Analisis dijalankan di folder kerja terisolasi (sandbox workspace-write, tanpa internet)."""
from __future__ import annotations
import os, queue, shlex, shutil, subprocess, threading, time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def cli_cmd() -> Optional[List[str]]:
    env = os.environ.get("ITSM_CLI")
    if env:
        return shlex.split(env, posix=(os.name != "nt"))
    exe = shutil.which("codex")
    return [exe] if exe else None


def login_status(timeout: int = 40) -> Tuple[bool, str]:
    """(sudah_masuk, teks). Gagal bila komponen tidak ada."""
    cmd = cli_cmd()
    if not cmd:
        return False, "komponen belum terpasang"
    try:
        r = subprocess.run(cmd + ["login", "status"], capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    except Exception as e:
        return False, str(e)
    t = ((r.stdout or "") + (r.stderr or "")).strip()
    low = t.lower()
    return (r.returncode == 0 and "logged in" in low and "not logged in" not in low), t


def start_login(progress: Callable[[str], None] = print) -> int:
    """Membuka login akun di browser; blok sampai selesai."""
    cmd = cli_cmd()
    if not cmd:
        raise RuntimeError("komponen belum terpasang")
    p = subprocess.Popen(cmd + ["login"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    for line in p.stdout:
        progress(line.rstrip())
    return p.wait()


def run_analysis(workdir: Path, image_rels: List[str], prompt: str, progress: Callable[[str], None] = print,
                 cancelled: Callable[[], bool] = lambda: False, timeout: float = 1800.0) -> int:
    """Menjalankan `exec` non-interaktif di workdir. Prompt dikirim lewat stdin; jawaban akhir ditulis ke jawaban.md."""
    cmd = cli_cmd()
    if not cmd:
        raise RuntimeError("Komponen otomatis belum terpasang (lihat README).")
    args = cmd + ["exec", "-C", str(workdir), "-s", "workspace-write", "--skip-git-repo-check",
                  "-o", str(workdir / "jawaban.md"), "-i", ",".join(image_rels)]
    p = subprocess.Popen(args, cwd=str(workdir), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    q: "queue.Queue" = queue.Queue()
    threading.Thread(target=lambda: [q.put(l) for l in p.stdout] and q.put(None), daemon=True).start()
    try:
        p.stdin.write(prompt); p.stdin.close()
    except Exception:
        pass
    t0 = time.time()
    done = False
    while True:
        try:
            line = q.get(timeout=0.5)
            if line is None:
                done = True
            else:
                progress(line.rstrip())
        except queue.Empty:
            pass
        if cancelled() or time.time() - t0 > timeout:
            p.terminate()
            try:
                p.wait(10)
            except Exception:
                p.kill()
            raise RuntimeError("Dibatalkan." if cancelled() else "Waktu tunggu habis (30 menit).")
        if done and p.poll() is not None:
            return p.returncode
        if done:
            p.wait(5)


def collect(workdir: Path):
    """-> (jawaban:str, kode:[(nama,isi)], hasil:[Path]) ; mengabaikan foto/, prompt.txt, jawaban.md."""
    ans = (workdir / "jawaban.md")
    answer = ans.read_text(encoding="utf-8", errors="replace") if ans.exists() else ""
    code, res = [], []
    for p in sorted(workdir.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        rel = p.relative_to(workdir)
        if rel.parts[0] == "foto" or rel.name in ("prompt.txt", "jawaban.md"):
            continue
        if p.suffix.lower() == ".py":
            code.append((str(rel), p.read_text(encoding="utf-8", errors="replace")))
        else:
            res.append(p)
    return answer, code, res
