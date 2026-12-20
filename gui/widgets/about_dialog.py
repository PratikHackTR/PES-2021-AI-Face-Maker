from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.i18n import APP_NAME, APP_VERSION, YOUTUBE_GUIDE_URL, tr


class AboutDialog(QDialog):
    def __init__(self, lang: str = "tr", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("about_title", lang))
        self.setFixedWidth(480)
        self.setStyleSheet("QDialog { background: #141921; color: #e2e8f0; }")

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        card = QFrame()
        card.setStyleSheet(
            "QFrame { background: #1c2430; border: 1px solid #2e3a4d; border-radius: 10px; padding: 14px; }"
            "QLabel { border: none; color: #e2e8f0; }"
        )
        c_layout = QVBoxLayout(card)
        c_layout.setSpacing(8)

        title = QLabel(f"{APP_NAME}  <span style='color:#60a5fa; font-size:13px;'>v{APP_VERSION}</span>")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 20px; font-weight: bold;")
        c_layout.addWidget(title)

        sub = QLabel(tr("window_title", lang))
        sub.setAlignment(Qt.AlignCenter)
        sub.setWordWrap(True)
        sub.setStyleSheet("color: #94a3b8; font-size: 12px;")
        c_layout.addWidget(sub)

        dev = QLabel(
            f"<b>{tr('about_dev', lang)}</b> Burak Demir / @burakdemirph / <b>PratikHackTR</b>"
        )
        dev.setAlignment(Qt.AlignCenter)
        dev.setStyleSheet("font-size: 13px; margin-top: 6px;")
        c_layout.addWidget(dev)

        tech = QLabel(
            f"<b>{tr('about_tech', lang)}</b><br/>"
            "HRN (Hierarchical Representation Network) • Blender 2.79b • "
            "PySide6 (Qt) • PyTorch / CUDA • SciPy / Pillow"
        )
        tech.setAlignment(Qt.AlignCenter)
        tech.setWordWrap(True)
        tech.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        c_layout.addWidget(tech)

        yt_btn = QPushButton(tr("guide_watch_btn", lang))
        yt_btn.setMinimumHeight(36)
        yt_btn.setStyleSheet(
            "QPushButton { background: #dc2626; color: white; font-weight: bold; border-radius: 6px; }"
            "QPushButton:hover { background: #ef4444; }"
        )
        yt_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(YOUTUBE_GUIDE_URL)))
        c_layout.addWidget(yt_btn)

        links_row = QHBoxLayout()
        links_row.setSpacing(8)
        gh_btn = QPushButton("GitHub: PratikHackTR")
        gh_btn.setMinimumHeight(32)
        gh_btn.setStyleSheet(
            "QPushButton { background: #24292f; color: white; font-weight: bold; border-radius: 6px; }"
            "QPushButton:hover { background: #3b444f; }"
        )
        gh_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://github.com/PratikHackTR")))
        ch_btn = QPushButton("YouTube: @burakdemirph")
        ch_btn.setMinimumHeight(32)
        ch_btn.setStyleSheet(
            "QPushButton { background: #991b1b; color: white; font-weight: bold; border-radius: 6px; }"
            "QPushButton:hover { background: #b91c1c; }"
        )
        ch_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl("https://www.youtube.com/@burakdemirph")))
        links_row.addWidget(gh_btn)
        links_row.addWidget(ch_btn)
        c_layout.addLayout(links_row)
        root.addWidget(card)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton(tr("close", lang))
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        root.addLayout(btn_row)
