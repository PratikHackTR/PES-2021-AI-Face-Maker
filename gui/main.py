from __future__ import annotations

import ctypes
import sys
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from core.config import AppConfig, ROOT_DIR
from gui.main_window import MainWindow


def main() -> int:
    # Ensure Windows taskbar displays our custom logo instead of generic python.exe icon
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PratikHackTR.PESFaceMaker.1")
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    icon_ico = ROOT_DIR / "assets" / "app_icon.ico"
    icon_png = ROOT_DIR / "assets" / "app_icon.png"
    icon_path = icon_ico if icon_ico.exists() else icon_png
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    config = AppConfig.load()
    window = MainWindow(config)
    if icon_path.exists():
        window.setWindowIcon(QIcon(str(icon_path)))
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
