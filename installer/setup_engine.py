from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

REPO_ZIP_URL = "https://github.com/PratikHackTR/PES-2021-AI-Face-Maker/archive/refs/heads/main.zip"
BLENDER_AIO_URL = "https://github.com/PratikHackTR/PES-2021-AI-Face-Maker/releases/download/v1.0.0/Blender_2.79b_PES_AIO.zip"
PYTHON_311_URL = "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe"
HRN_REPO_URL = "https://github.com/youngLBW/HRN.git"

LogFn = Callable[[str], None]
ProgressFn = Callable[[int, str], None]  # (percent_0_100, status_text)


@dataclass
class SystemCheck:
    windows_ok: bool = False
    windows_label: str = ""
    is_admin: bool = False
    gpu_name: str = ""
    gpu_vram_mb: int = 0
    gpu_tier: str = "unknown"  # "rtx50", "rtx20_40", "gtx16", "none"
    torch_index_url: str = "https://download.pytorch.org/whl/cu118"
    torch_pkg_spec: str = "torch==2.0.1+cu118 torchvision==0.15.2+cu118"
    python_exe: str = ""
    python_version: str = ""
    wsl_installed: bool = False
    wsl_distro: str = ""
    free_disk_gb: float = 0.0


@dataclass
class InstallState:
    install_dir: str = r"C:\PESFaceMaker"
    cpk_dir: str = ""
    create_shortcut: bool = True
    language: str = "tr"
    completed_steps: list[str] = field(default_factory=list)
    needs_reboot: bool = False
    wsl_distro: str = ""

    @staticmethod
    def state_path(install_dir: str | Path) -> Path:
        return Path(install_dir) / "installer_state.json"

    def save(self) -> Path:
        p = self.state_path(self.install_dir)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Path) -> Optional["InstallState"]:
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
            return cls(**valid)
        except Exception:
            return None


def _is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def _run_capture(cmd: list[str], timeout: int = 20) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except Exception as exc:
        return 1, str(exc)


def _select_torch_for_gpu(gpu_name: str) -> tuple[str, str, str]:
    low = gpu_name.lower()
    if re.search(r"rtx\s*50\d\d|blackwell", low):
        return (
            "rtx50",
            "https://download.pytorch.org/whl/cu128",
            "torch torchvision",
        )
    if re.search(r"rtx\s*[234]\d\d\d|ada|ampere|turing", low):
        return (
            "rtx20_40",
            "https://download.pytorch.org/whl/cu118",
            "torch==2.0.1+cu118 torchvision==0.15.2+cu118",
        )
    if re.search(r"gtx\s*16\d\d|gtx\s*10\d\d", low):
        return (
            "gtx16",
            "https://download.pytorch.org/whl/cu118",
            "torch==2.0.1+cu118 torchvision==0.15.2+cu118",
        )
    return (
        "none" if not gpu_name else "rtx20_40",
        "https://download.pytorch.org/whl/cu118",
        "torch==2.0.1+cu118 torchvision==0.15.2+cu118",
    )


def _probe_python_exe(exe_path: str) -> tuple[str, str]:
    if not exe_path or not Path(exe_path).exists():
        return "", ""
    rc, out = _run_capture([exe_path, "-c", "import sys; print(sys.executable); print(sys.version.split()[0])"], timeout=8)
    if rc != 0:
        return "", ""
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if len(lines) < 2:
        return "", ""
    m = re.match(r"^3\.(1[012])\.\d+", lines[1])
    if not m:
        return "", ""
    return lines[0], lines[1]


def _find_python_310_311() -> tuple[str, str]:
    """
    Smart detection for compatible Windows Python (3.10, 3.11, or 3.12; prefers 3.11 > 3.12 > 3.10).
    Checks: (1) py -0p launcher, (2) where python + Windows Registry, (3) common/conda paths.
    """
    candidates: list[str] = []

    # 1) Python Launcher (py -0p)
    rc, out = _run_capture(["py", "-0p"], timeout=10)
    if rc == 0 and out:
        for line in out.splitlines():
            m = re.search(r"([A-Za-z]:\\[^\r\n]+python\.exe)", line, re.IGNORECASE)
            if m:
                candidates.append(m.group(1).strip().strip('"'))

    # 2) where python
    rc, out = _run_capture(["where", "python"], timeout=10)
    if rc == 0 and out:
        for line in out.splitlines():
            p = line.strip()
            if p and "windowsapps" not in p.lower():
                candidates.append(p)

    # 3) Windows Registry (HKCU / HKLM PythonCore)
    try:
        import winreg
        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            for base_key in (r"Software\Python\PythonCore", r"Software\WOW6432Node\Python\PythonCore"):
                try:
                    with winreg.OpenKey(hive, base_key) as root:
                        i = 0
                        while True:
                            try:
                                sub = winreg.EnumKey(root, i)
                                i += 1
                                with winreg.OpenKey(root, f"{sub}\\InstallPath") as ip:
                                    val, _ = winreg.QueryValueEx(ip, "")
                                    if val:
                                        candidates.append(str(Path(val) / "python.exe"))
                            except OSError:
                                break
                except OSError:
                    continue
    except Exception:
        pass

    # 4) Common install directories (official Python, Miniconda3, Anaconda3, Miniforge3)
    user_prof = Path(os.environ.get("USERPROFILE", ""))
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    prog_data = Path(os.environ.get("ProgramData", r"C:\ProgramData"))
    for base in (local_app / "Programs" / "Python", Path("C:\\")):
        if base.is_dir():
            for d in ("Python311", "Python312", "Python310"):
                candidates.append(str(base / d / "python.exe"))
    for root in (user_prof, local_app, prog_data, Path("C:\\")):
        for conda in ("Miniconda3", "miniconda3", "Anaconda3", "anaconda3", "Miniforge3", "miniforge3"):
            candidates.append(str(root / conda / "python.exe"))

    seen: set[str] = set()
    found: list[tuple[int, str, str]] = []
    priority = {"11": 0, "12": 1, "10": 2}
    for cand in candidates:
        norm = cand.strip().strip('"')
        low = norm.lower()
        if not norm or low in seen or "windowsapps" in low:
            continue
        seen.add(low)
        exe, ver = _probe_python_exe(norm)
        if exe and ver:
            minor = ver.split(".")[1]
            found.append((priority.get(minor, 9), exe, ver))

    if not found:
        return "", ""
    found.sort(key=lambda x: x[0])
    return found[0][1], found[0][2]


def _detect_wsl() -> tuple[bool, str]:
    rc, out = _run_capture(["wsl.exe", "-l", "-q"], timeout=10)
    if rc != 0:
        return False, ""
    cleaned = out.replace("\x00", "")
    distros = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not distros:
        return False, ""
    ubuntu = next((d for d in distros if "ubuntu" in d.lower()), distros[0])
    return True, ubuntu


def detect_system(target_drive: str = "C:\\") -> SystemCheck:
    sc = SystemCheck()
    ver = sys.getwindowsversion() if hasattr(sys, "getwindowsversion") else None
    if ver is not None:
        sc.windows_ok = ver.major >= 10
        sc.windows_label = f"Windows {ver.major} (Build {ver.build})"
    else:
        sc.windows_label = os.name
    sc.is_admin = _is_admin()

    rc, out = _run_capture(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        timeout=10,
    )
    if rc == 0 and out.strip():
        first = out.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        sc.gpu_name = parts[0]
        if len(parts) > 1 and parts[1].isdigit():
            sc.gpu_vram_mb = int(parts[1])
        sc.gpu_tier, sc.torch_index_url, sc.torch_pkg_spec = _select_torch_for_gpu(sc.gpu_name)

    sc.python_exe, sc.python_version = _find_python_310_311()
    sc.wsl_installed, sc.wsl_distro = _detect_wsl()

    try:
        anchor = Path(target_drive).anchor or "C:\\"
        usage = shutil.disk_usage(anchor)
        sc.free_disk_gb = round(usage.free / (1024 ** 3), 1)
    except Exception:
        sc.free_disk_gb = 0.0
    return sc


def _download_with_retry(
    url: str,
    dest: Path,
    log: LogFn,
    progress: Optional[Callable[[int], None]] = None,
    retries: int = 3,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PESFaceMaker-Setup/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                with dest.open("wb") as fp:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        fp.write(chunk)
                        downloaded += len(chunk)
                        if progress and total > 0:
                            progress(min(100, int(downloaded * 100 / total)))
            return
        except Exception as exc:
            last_err = exc
            log(f"  [Retry {attempt}/{retries}] Download failed: {exc}")
            time.sleep(2)
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def _to_wsl_path(win_path: Path) -> str:
    s = str(win_path.resolve())
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"
    return s.replace("\\", "/")


def _register_runonce_resume(state_path: Path) -> None:
    try:
        import winreg
        exe = sys.executable if getattr(sys, "frozen", False) else f'"{sys.executable}" "{Path(__file__).with_name("setup_gui.py")}"'
        cmd = f'"{exe}" --resume "{state_path}"' if getattr(sys, "frozen", False) else f'{exe} --resume "{state_path}"'
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\RunOnce", 0, winreg.KEY_SET_VALUE)
        winreg.SetValueEx(key, "PESFaceMakerSetupResume", 0, winreg.REG_SZ, cmd)
        winreg.CloseKey(key)
    except Exception:
        pass


def _create_desktop_shortcut(install_dir: Path, log: LogFn) -> None:
    desktop = Path(os.path.join(os.environ.get("USERPROFILE", ""), "Desktop"))
    if not desktop.is_dir():
        return
    lnk = desktop / "PES 2021 AI Face Maker.lnk"
    target = install_dir / "run_gui.bat"
    icon_ico = install_dir / "assets" / "app_icon.ico"
    icon_line = f"$s.IconLocation = '{icon_ico},0'; " if icon_ico.exists() else ""
    ps = (
        f"$ws = New-Object -ComObject WScript.Shell; "
        f"$s = $ws.CreateShortcut('{lnk}'); "
        f"$s.TargetPath = '{target}'; "
        f"$s.WorkingDirectory = '{install_dir}'; "
        f"{icon_line}"
        f"$s.Description = 'PES 2021 / Football Life AI 3D Face Maker'; "
        f"$s.Save()"
    )
    rc, out = _run_capture(["powershell", "-NoProfile", "-Command", ps], timeout=15)
    if rc == 0:
        log(f"  Desktop shortcut created -> {lnk}")
    else:
        log(f"  Warning: Could not create shortcut: {out.strip()}")


class SetupEngine:
    def __init__(self, state: InstallState, sys_check: SystemCheck, log: LogFn, progress: ProgressFn) -> None:
        self.state = state
        self.sys = sys_check
        self.log = log
        self.progress = progress
        self.install_dir = Path(state.install_dir)
        self.tmp_dir = self.install_dir / "_installer_tmp"

    def _done(self, step: str) -> bool:
        return step in self.state.completed_steps

    def _mark_done(self, step: str) -> None:
        if step not in self.state.completed_steps:
            self.state.completed_steps.append(step)
        self.state.save()

    def _stream_cmd(self, cmd: list[str]) -> int:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.rstrip()
            if s:
                self.log(f"  {s}")
        proc.wait()
        return proc.returncode

    def run_all(self) -> str:
        """
        Runs all 5 idempotent steps.
        Returns: "done" or "reboot_required".
        """
        self.install_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.state.save()

        # STEP 1: Download repo zip (no Git needed)
        if not self._done("repo"):
            self.progress(5, "Downloading PESFaceMaker repository...")
            self.log("[1/5] Downloading PES-2021-AI-Face-Maker (main.zip)...")
            zpath = self.tmp_dir / "repo_main.zip"
            _download_with_retry(
                REPO_ZIP_URL, zpath, self.log,
                progress=lambda p: self.progress(5 + int(p * 0.12), f"Downloading repository... {p}%"),
            )
            self.log("  Extracting repository...")
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(self.tmp_dir / "repo_ext")
            roots = [p for p in (self.tmp_dir / "repo_ext").iterdir() if p.is_dir()]
            src_root = roots[0] if roots else (self.tmp_dir / "repo_ext")
            for item in src_root.iterdir():
                dst = self.install_dir / item.name
                if item.is_dir():
                    shutil.copytree(item, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, dst)
            self._mark_done("repo")
        else:
            self.log("[1/5] Repository already installed (skipped).")

        # STEP 2: Download Blender 2.79b PES AIO
        blender_exe = self.install_dir / "Blender 2.79b PES AIO" / "blender.exe"
        if not self._done("blender") or not blender_exe.exists():
            self.progress(18, "Downloading Blender 2.79b PES AIO...")
            self.log("[2/5] Downloading Blender_2.79b_PES_AIO.zip (~113 MB)...")
            bz = self.tmp_dir / "Blender_2.79b_PES_AIO.zip"
            _download_with_retry(
                BLENDER_AIO_URL, bz, self.log,
                progress=lambda p: self.progress(18 + int(p * 0.22), f"Downloading Blender 2.79b AIO... {p}%"),
            )
            self.log("  Extracting Blender 2.79b PES AIO...")
            with zipfile.ZipFile(bz, "r") as zf:
                zf.extractall(self.install_dir)
            self._mark_done("blender")
        else:
            self.log("[2/5] Blender 2.79b PES AIO already installed (skipped).")

        # STEP 3: Ensure Python 3.10/3.11 & create .venv
        venv_py = self.install_dir / ".venv" / "Scripts" / "python.exe"
        if not self._done("python_venv") or not venv_py.exists():
            self.progress(42, "Setting up Python 3.11 & GUI virtual environment...")
            self.log("[3/5] Checking Windows Python 3.10–3.12...")
            py_exe, py_ver = _find_python_310_311()
            if not py_exe:
                self.log("  Python 3.10/3.11 not found. Downloading official Python 3.11.9 installer...")
                py_inst = self.tmp_dir / "python-3.11.9-amd64.exe"
                _download_with_retry(PYTHON_311_URL, py_inst, self.log)
                self.log("  Installing Python 3.11.9 silently...")
                rc = self._stream_cmd([str(py_inst), "/quiet", "InstallAllUsers=0", "PrependPath=1", "Include_pip=1"])
                if rc != 0:
                    raise RuntimeError(f"Python silent install failed (exit code {rc})")
                py_exe, py_ver = _find_python_310_311()
                if not py_exe:
                    local_py = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python311" / "python.exe"
                    if local_py.exists():
                        py_exe = str(local_py)
            self.log(f"  Using Python: {py_exe} ({py_ver})")
            if not venv_py.exists():
                self.log("  Creating .venv...")
                rc = self._stream_cmd([py_exe, "-m", "venv", str(self.install_dir / ".venv")])
                if rc != 0:
                    raise RuntimeError(f"venv creation failed (exit code {rc})")
            self.log("  Installing GUI & core requirements.txt...")
            self._stream_cmd([str(venv_py), "-m", "pip", "install", "--upgrade", "pip"])
            rc = self._stream_cmd([str(venv_py), "-m", "pip", "install", "-r", str(self.install_dir / "requirements.txt")])
            if rc != 0:
                raise RuntimeError(f"pip install requirements.txt failed (exit code {rc})")
            self._mark_done("python_venv")
        else:
            self.log("[3/5] Python .venv already ready (skipped).")

        # STEP 4: Ensure WSL2 & Ubuntu
        if not self._done("wsl"):
            self.progress(60, "Checking WSL2 & Ubuntu...")
            self.log("[4/5] Checking WSL2 & Ubuntu...")
            ok, distro = _detect_wsl()
            if not ok:
                self.log("  WSL2/Ubuntu not detected. Running: wsl --install -d Ubuntu --no-launch")
                rc = self._stream_cmd(["wsl.exe", "--install", "-d", "Ubuntu", "--no-launch"])
                ok2, distro2 = _detect_wsl()
                if not ok2 or rc == 3010:
                    self.state.needs_reboot = True
                    sp = self.state.save()
                    _register_runonce_resume(sp)
                    self.log("  REBOOT REQUIRED to finish WSL2 installation.")
                    self.log(f"  Saved resume state -> {sp}")
                    return "reboot_required"
                distro = distro2
            self.state.wsl_distro = distro
            self.state.needs_reboot = False
            self._mark_done("wsl")
            self.log(f"  WSL2 ready: distro='{distro}'")
        else:
            self.log(f"[4/5] WSL2 already ready ({self.state.wsl_distro}) (skipped).")

        # STEP 5: WSL2 /opt/hrn_venv + HRN clone + GPU-matched PyTorch + config.json + shortcut
        if not self._done("hrn_wsl"):
            self.progress(72, "Installing HRN & GPU-matched PyTorch in WSL2...")
            distro = self.state.wsl_distro or _detect_wsl()[1]
            wsl_prefix = ["wsl.exe", "-d", distro, "--"] if distro else ["wsl.exe", "--"]
            wsl_root = _to_wsl_path(self.install_dir)
            self.log(f"[5/5] Setting up HRN in WSL2 (distro='{distro}', torch='{self.sys.torch_pkg_spec}')...")

            bash_cmd = (
                "set -e; "
                "export DEBIAN_FRONTEND=noninteractive; "
                "apt-get update -y && apt-get install -y python3-venv python3-pip git libgl1 libglib2.0-0 || true; "
                "if [ ! -d /opt/hrn_venv ]; then python3 -m venv /opt/hrn_venv; fi; "
                "/opt/hrn_venv/bin/pip install --upgrade pip 'setuptools==69.5.1' wheel; "
                f"/opt/hrn_venv/bin/pip install {self.sys.torch_pkg_spec} --index-url {self.sys.torch_index_url}; "
                f"if [ -f '{wsl_root}/requirements_hrn.txt' ]; then /opt/hrn_venv/bin/pip install -r '{wsl_root}/requirements_hrn.txt'; fi; "
                f"mkdir -p '{wsl_root}/third_party'; "
                f"if [ ! -d '{wsl_root}/third_party/HRN/.git' ]; then git clone --depth 1 {HRN_REPO_URL} '{wsl_root}/third_party/HRN'; fi; "
                "/opt/hrn_venv/bin/python -c 'import torch; print(\"CUDA OK:\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\")'"
            )
            rc = self._stream_cmd([*wsl_prefix, "bash", "-lc", bash_cmd])
            if rc != 0:
                self.log(f"  WARNING: WSL2 HRN step returned exit code {rc}. You can retry or complete HRN assets manually.")
            else:
                self._mark_done("hrn_wsl")

        # Write config.json & optional desktop shortcut
        self.progress(95, "Writing config.json and creating shortcut...")
        cfg_example = self.install_dir / "config.example.json"
        cfg_path = self.install_dir / "config.json"
        cfg = json.loads(cfg_example.read_text(encoding="utf-8")) if cfg_example.exists() else {}
        cfg["cpk_dir"] = self.state.cpk_dir or cfg.get("cpk_dir", "")
        cfg["wsl_distro"] = self.state.wsl_distro or ""
        cfg["language"] = self.state.language or "tr"
        cfg["hrn_backend"] = "wsl"
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        self.log(f"  Saved config.json -> {cfg_path}")

        if self.state.create_shortcut:
            _create_desktop_shortcut(self.install_dir, self.log)

        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        self.progress(100, "Installation complete!")
        return "done"
