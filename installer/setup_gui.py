from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from setup_engine import InstallState, SetupEngine, SystemCheck, detect_system

_BG = "#11161f"
_CARD = "#1b2330"
_FG = "#e2e8f0"
_MUTED = "#94a3b8"
_ACCENT = "#2563eb"
_GREEN = "#22c55e"
_AMBER = "#f59e0b"
_RED = "#ef4444"

_TEXT = {
    "tr": {
        "title": "PESFaceMaker — Online Kurulum Sihirbazı",
        "step1_title": "1. Hoş Geldiniz & Sistem Kontrolü",
        "step2_title": "2. Kurulum Ayarları",
        "step3_title": "3. Otomatik Kurulum",
        "step4_title": "4. Kurulum Tamamlandı!",
        "next": "İleri ▶",
        "back": "◀ Geri",
        "install": "Kurulumu Başlat",
        "browse": "Gözat...",
        "install_dir": "Kurulum Klasörü:",
        "cpk_dir": "PES / Football Life CPK Klasörü (Opsiyonel):",
        "shortcut": "Masaüstü kısayolu oluştur (PES 2021 AI Face Maker)",
        "toggle_log": "Canlı Günlüğü Göster / Gizle",
        "launch_now": "Uygulamayı Şimdi Başlat",
        "open_folder": "Kurulum Klasörünü Aç",
        "close": "Kapat",
        "reboot_msg": "WSL2 kurulumunu tamamlamak için bilgisayarın yeniden başlatılması gerekiyor.\nBilgisayar açıldığında kurulum kaldığı yerden devam edecektir.",
        "done_msg": "PESFaceMaker başarıyla kuruldu! HRN model ağırlıklarını (pretrained_models / 3dmm_assets) third_party/HRN/assets/ altına koymayı unutmayın.",
        "err_title": "Kurulum Hatası",
        "chk_win_ok": "Windows 10/11 uyumlu.",
        "chk_win_bad": "Windows 10/11 gereklidir.",
        "chk_admin": "Yönetici",
        "chk_std": "Standart",
        "chk_gpu_missing": "GPU: NVIDIA ekran kartı bulunamadı",
        "chk_gpu_profile": "PyTorch profili: {profile}",
        "chk_gpu_warn": "HRN için NVIDIA CUDA ekran kartı gereklidir.",
        "chk_py_ok": "Python {ver} bulundu",
        "chk_py_miss": "Python: Bulunamadı (3.11.9 otomatik kurulacak)",
        "chk_py_auto": "Resmi Python 3.11.9 sessizce kurulacak.",
        "chk_wsl_ok": "WSL2: {distro}",
        "chk_wsl_ready": "HRN CUDA ortamı için hazır.",
        "chk_wsl_miss": "WSL2: Kurulu değil (Ubuntu otomatik kurulacak)",
        "chk_wsl_auto": "wsl --install -d Ubuntu çalıştırılacak (yeniden başlatma gerekebilir).",
        "chk_disk": "Boş Disk Alanı: {gb:.1f} GB",
        "chk_disk_ok": "Yeterli alan (>= 15 GB).",
        "chk_disk_warn": "Uyarı: En az 15 GB boş disk alanı önerilir.",
    },
    "en": {
        "title": "PESFaceMaker — Online Setup Wizard",
        "step1_title": "1. Welcome & System Check",
        "step2_title": "2. Installation Settings",
        "step3_title": "3. Automated Installation",
        "step4_title": "4. Installation Complete!",
        "next": "Next ▶",
        "back": "◀ Back",
        "install": "Start Installation",
        "browse": "Browse...",
        "install_dir": "Install Directory:",
        "cpk_dir": "PES / Football Life CPK Folder (Optional):",
        "shortcut": "Create desktop shortcut (PES 2021 AI Face Maker)",
        "toggle_log": "Show / Hide Live Log",
        "launch_now": "Launch App Now",
        "open_folder": "Open Install Folder",
        "close": "Close",
        "reboot_msg": "A reboot is required to finish installing WSL2.\nSetup will resume from the next step after restart.",
        "done_msg": "PESFaceMaker is installed! Remember to place HRN weights (pretrained_models / 3dmm_assets) inside third_party/HRN/assets/.",
        "err_title": "Installation Error",
        "chk_win_ok": "Windows 10/11 supported.",
        "chk_win_bad": "Windows 10/11 is required.",
        "chk_admin": "Admin",
        "chk_std": "Standard",
        "chk_gpu_missing": "GPU: NVIDIA GPU not detected",
        "chk_gpu_profile": "PyTorch profile: {profile}",
        "chk_gpu_warn": "HRN requires an NVIDIA CUDA GPU.",
        "chk_py_ok": "Python {ver} found",
        "chk_py_miss": "Python: Not found (auto-install 3.11.9)",
        "chk_py_auto": "Official Python 3.11.9 will be installed silently.",
        "chk_wsl_ok": "WSL2: {distro}",
        "chk_wsl_ready": "Ready for HRN CUDA environment.",
        "chk_wsl_miss": "WSL2: Not installed (auto-install Ubuntu)",
        "chk_wsl_auto": "Will run wsl --install -d Ubuntu (may require reboot).",
        "chk_disk": "Free Disk Space: {gb:.1f} GB",
        "chk_disk_ok": "Sufficient space (>= 15 GB).",
        "chk_disk_warn": "Warning: at least 15 GB free space recommended.",
    },
}


def _resolve_asset(rel_path: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    p = base / rel_path
    if p.exists():
        return p
    return Path(__file__).resolve().parent.parent / rel_path


class SetupWizardApp(tk.Tk):
    def __init__(self, resume_state: InstallState | None = None) -> None:
        if sys.platform == "win32":
            try:
                import ctypes
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PratikHackTR.PESFaceMaker.Setup")
            except Exception:
                pass
        super().__init__()
        self.lang = resume_state.language if resume_state else "tr"
        self.state_obj = resume_state or InstallState(language=self.lang)
        self.sys_check: SystemCheck = detect_system(self.state_obj.install_dir[:3] or "C:\\")
        self._step = 0
        self._log_visible = True

        self.title(self._t("title"))
        self.geometry("760x560")
        self.configure(bg=_BG)
        self.resizable(False, False)
        self._apply_window_icon()

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TProgressbar", troughcolor=_CARD, background=_ACCENT, bordercolor=_CARD, lightcolor=_ACCENT, darkcolor=_ACCENT)

        self._build_header()
        self.body = tk.Frame(self, bg=_BG)
        self.body.pack(fill="both", expand=True, padx=18, pady=8)
        self.footer = tk.Frame(self, bg=_BG)
        self.footer.pack(fill="x", padx=18, pady=12)

        if resume_state is not None:
            self._show_step(2)
            self.after(300, self._start_install_thread)
        else:
            self._show_step(0)

    def _apply_window_icon(self) -> None:
        ico = _resolve_asset("assets/app_icon.ico")
        png = _resolve_asset("assets/app_icon.png")
        try:
            if ico.exists():
                self.iconbitmap(default=str(ico))
        except Exception:
            pass
        try:
            if png.exists():
                self._icon_photo = tk.PhotoImage(file=str(png))
                self.iconphoto(True, self._icon_photo)
        except Exception:
            pass

    def _t(self, key: str) -> str:
        return _TEXT.get(self.lang, _TEXT["tr"]).get(key, key)

    def _build_header(self) -> None:
        hdr = tk.Frame(self, bg="#171e2b", height=54)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        self.hdr_lbl = tk.Label(hdr, text="PES 2021 / Football Life AI Face Maker", bg="#171e2b", fg=_FG, font=("Segoe UI", 13, "bold"))
        self.hdr_lbl.pack(side="left", padx=16)
        lang_btn = tk.Button(hdr, text="TR / EN", bg="#263246", fg=_FG, relief="flat", padx=10, command=self._toggle_lang)
        lang_btn.pack(side="right", padx=16, pady=10)

    def _toggle_lang(self) -> None:
        self.lang = "en" if self.lang == "tr" else "tr"
        self.state_obj.language = self.lang
        self.title(self._t("title"))
        self._show_step(self._step)

    def _clear_frame(self, frame: tk.Widget) -> None:
        for child in frame.winfo_children():
            child.destroy()

    def _show_step(self, step: int) -> None:
        self._step = step
        self._clear_frame(self.body)
        self._clear_frame(self.footer)
        if step == 0:
            self._render_step1_check()
        elif step == 1:
            self._render_step2_settings()
        elif step == 2:
            self._render_step3_progress()
        else:
            self._render_step4_done()

    def _add_check_row(self, parent: tk.Widget, color: str, icon: str, title: str, detail: str) -> None:
        row = tk.Frame(parent, bg=_CARD, highlightbackground="#2a3548", highlightthickness=1)
        row.pack(fill="x", pady=4)
        tk.Label(row, text=icon, fg=color, bg=_CARD, font=("Segoe UI", 13, "bold"), width=3).pack(side="left", padx=6, pady=8)
        info = tk.Frame(row, bg=_CARD)
        info.pack(side="left", fill="x", expand=True, pady=6)
        tk.Label(info, text=title, fg=_FG, bg=_CARD, font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x")
        tk.Label(info, text=detail, fg=_MUTED, bg=_CARD, font=("Segoe UI", 9), anchor="w").pack(fill="x")

    def _render_step1_check(self) -> None:
        tk.Label(self.body, text=self._t("step1_title"), bg=_BG, fg="#60a5fa", font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(4, 10))
        sc = self.sys_check
        self._add_check_row(
            self.body, _GREEN if sc.windows_ok else _RED, "●",
            f"{sc.windows_label} | UAC: {self._t('chk_admin') if sc.is_admin else self._t('chk_std')}",
            self._t("chk_win_ok") if sc.windows_ok else self._t("chk_win_bad"),
        )
        self._add_check_row(
            self.body, _GREEN if sc.gpu_name else _AMBER, "●",
            f"GPU: {sc.gpu_name} ({sc.gpu_vram_mb} MB VRAM)" if sc.gpu_name else self._t("chk_gpu_missing"),
            self._t("chk_gpu_profile").format(profile=sc.torch_index_url.split("/")[-1]) if sc.gpu_name else self._t("chk_gpu_warn"),
        )
        self._add_check_row(
            self.body, _GREEN if sc.python_exe else _AMBER, "●",
            self._t("chk_py_ok").format(ver=sc.python_version) if sc.python_exe else self._t("chk_py_miss"),
            sc.python_exe or self._t("chk_py_auto"),
        )
        self._add_check_row(
            self.body, _GREEN if sc.wsl_installed else _AMBER, "●",
            self._t("chk_wsl_ok").format(distro=sc.wsl_distro) if sc.wsl_installed else self._t("chk_wsl_miss"),
            self._t("chk_wsl_ready") if sc.wsl_installed else self._t("chk_wsl_auto"),
        )
        disk_ok = sc.free_disk_gb >= 15.0
        self._add_check_row(
            self.body, _GREEN if disk_ok else _AMBER, "●",
            self._t("chk_disk").format(gb=sc.free_disk_gb),
            self._t("chk_disk_ok") if disk_ok else self._t("chk_disk_warn"),
        )

        tk.Button(self.footer, text=self._t("next"), bg=_ACCENT, fg="white", font=("Segoe UI", 10, "bold"), relief="flat", padx=18, pady=7, command=lambda: self._show_step(1)).pack(side="right")

    def _render_step2_settings(self) -> None:
        tk.Label(self.body, text=self._t("step2_title"), bg=_BG, fg="#60a5fa", font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(4, 14))
        card = tk.Frame(self.body, bg=_CARD, highlightbackground="#2a3548", highlightthickness=1, padx=14, pady=14)
        card.pack(fill="x")

        tk.Label(card, text=self._t("install_dir"), bg=_CARD, fg=_FG, font=("Segoe UI", 10, "bold")).pack(anchor="w")
        r1 = tk.Frame(card, bg=_CARD)
        r1.pack(fill="x", pady=(4, 12))
        self.dir_var = tk.StringVar(value=self.state_obj.install_dir)
        tk.Entry(r1, textvariable=self.dir_var, bg="#0f1520", fg=_FG, insertbackground=_FG, relief="flat").pack(side="left", fill="x", expand=True, ipady=5)
        tk.Button(r1, text=self._t("browse"), bg="#263246", fg=_FG, relief="flat", padx=10, command=self._browse_install).pack(side="left", padx=(6, 0))

        tk.Label(card, text=self._t("cpk_dir"), bg=_CARD, fg=_FG, font=("Segoe UI", 10, "bold")).pack(anchor="w")
        r2 = tk.Frame(card, bg=_CARD)
        r2.pack(fill="x", pady=(4, 12))
        self.cpk_var = tk.StringVar(value=self.state_obj.cpk_dir)
        tk.Entry(r2, textvariable=self.cpk_var, bg="#0f1520", fg=_FG, insertbackground=_FG, relief="flat").pack(side="left", fill="x", expand=True, ipady=5)
        tk.Button(r2, text=self._t("browse"), bg="#263246", fg=_FG, relief="flat", padx=10, command=self._browse_cpk).pack(side="left", padx=(6, 0))

        self.shortcut_var = tk.BooleanVar(value=self.state_obj.create_shortcut)
        tk.Checkbutton(
            card, text=self._t("shortcut"), variable=self.shortcut_var,
            bg=_CARD, fg=_FG, selectcolor="#0f1520", activebackground=_CARD, activeforeground=_FG,
        ).pack(anchor="w", pady=(6, 0))

        tk.Button(self.footer, text=self._t("back"), bg="#263246", fg=_FG, relief="flat", padx=14, pady=7, command=lambda: self._show_step(0)).pack(side="left")
        tk.Button(self.footer, text=self._t("install"), bg=_GREEN, fg="white", font=("Segoe UI", 10, "bold"), relief="flat", padx=18, pady=7, command=self._begin_install).pack(side="right")

    def _browse_install(self) -> None:
        d = filedialog.askdirectory(initialdir=self.dir_var.get() or "C:\\")
        if d:
            self.dir_var.set(d)

    def _browse_cpk(self) -> None:
        d = filedialog.askdirectory(initialdir=self.cpk_var.get() or "C:\\")
        if d:
            self.cpk_var.set(d)

    def _begin_install(self) -> None:
        self.state_obj.install_dir = self.dir_var.get().strip() or r"C:\PESFaceMaker"
        self.state_obj.cpk_dir = self.cpk_var.get().strip()
        self.state_obj.create_shortcut = bool(self.shortcut_var.get())
        self.state_obj.save()
        self._show_step(2)
        self._start_install_thread()

    def _render_step3_progress(self) -> None:
        tk.Label(self.body, text=self._t("step3_title"), bg=_BG, fg="#60a5fa", font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(4, 8))
        self.status_lbl = tk.Label(self.body, text="...", bg=_BG, fg=_FG, font=("Segoe UI", 10))
        self.status_lbl.pack(anchor="w", pady=(0, 6))
        self.pbar = ttk.Progressbar(self.body, orient="horizontal", length=700, mode="determinate", maximum=100)
        self.pbar.pack(fill="x", pady=(0, 8))

        tk.Button(self.body, text=self._t("toggle_log"), bg="#263246", fg=_FG, relief="flat", padx=10, pady=4, command=self._toggle_log).pack(anchor="w", pady=(0, 6))
        self.log_box = tk.Text(self.body, bg="#0d1117", fg="#cbd5e1", font=("Consolas", 9), relief="flat", height=16)
        self.log_box.pack(fill="both", expand=True)

    def _toggle_log(self) -> None:
        if self._log_visible:
            self.log_box.pack_forget()
            self._log_visible = False
        else:
            self.log_box.pack(fill="both", expand=True)
            self._log_visible = True

    def _append_log(self, msg: str) -> None:
        def _ui() -> None:
            if hasattr(self, "log_box") and self.log_box.winfo_exists():
                self.log_box.insert("end", msg + "\n")
                self.log_box.see("end")
        self.after(0, _ui)

    def _set_progress(self, pct: int, text: str) -> None:
        def _ui() -> None:
            if hasattr(self, "pbar") and self.pbar.winfo_exists():
                self.pbar["value"] = pct
            if hasattr(self, "status_lbl") and self.status_lbl.winfo_exists():
                self.status_lbl.config(text=f"{pct}% — {text}")
        self.after(0, _ui)

    def _start_install_thread(self) -> None:
        def _worker() -> None:
            try:
                eng = SetupEngine(self.state_obj, self.sys_check, self._append_log, self._set_progress)
                result = eng.run_all()
                if result == "reboot_required":
                    self.after(0, lambda: messagebox.showwarning(self._t("title"), self._t("reboot_msg")))
                else:
                    self.after(0, lambda: self._show_step(3))
            except Exception as exc:
                self._append_log(f"ERROR: {exc}")
                self.after(0, lambda: messagebox.showerror(self._t("err_title"), str(exc)))
        threading.Thread(target=_worker, daemon=True).start()

    def _render_step4_done(self) -> None:
        tk.Label(self.body, text=self._t("step4_title"), bg=_BG, fg=_GREEN, font=("Segoe UI", 16, "bold")).pack(anchor="w", pady=(16, 10))
        tk.Label(self.body, text=self._t("done_msg"), bg=_BG, fg=_FG, font=("Segoe UI", 11), wraplength=680, justify="left").pack(anchor="w", pady=(0, 20))
        tk.Label(self.body, text=f"{self.state_obj.install_dir}", bg=_CARD, fg="#38bdf8", font=("Consolas", 10), padx=10, pady=8).pack(anchor="w")

        row = tk.Frame(self.body, bg=_BG)
        row.pack(anchor="w", pady=24)
        tk.Button(row, text=self._t("launch_now"), bg=_ACCENT, fg="white", font=("Segoe UI", 10, "bold"), relief="flat", padx=18, pady=9, command=self._launch_app).pack(side="left", padx=(0, 10))
        tk.Button(row, text=self._t("open_folder"), bg="#263246", fg=_FG, font=("Segoe UI", 10), relief="flat", padx=14, pady=9, command=self._open_folder).pack(side="left")

        tk.Button(self.footer, text=self._t("close"), bg="#263246", fg=_FG, relief="flat", padx=18, pady=7, command=self.destroy).pack(side="right")

    def _launch_app(self) -> None:
        bat = Path(self.state_obj.install_dir) / "run_gui.bat"
        if bat.exists():
            subprocess.Popen([str(bat)], cwd=str(self.state_obj.install_dir), shell=True)
        self.destroy()

    def _open_folder(self) -> None:
        d = Path(self.state_obj.install_dir)
        if d.exists():
            os.startfile(str(d))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", default="")
    args = parser.parse_args()
    resume_state = InstallState.load(Path(args.resume)) if args.resume else None
    app = SetupWizardApp(resume_state=resume_state)
    app.mainloop()


if __name__ == "__main__":
    main()
