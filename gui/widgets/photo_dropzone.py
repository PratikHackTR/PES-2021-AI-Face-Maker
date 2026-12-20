from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class PhotoDropZone(QWidget):
    photo_changed = Signal(str)

    def __init__(self, title: str, required: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.title = title
        self.required = required
        self.photo_path: Optional[str] = None
        self.setAcceptDrops(True)
        self.setMinimumSize(170, 210)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        badge = " (Zorunlu)" if required else " (Opsiyonel)"
        self.title_label = QLabel(f"<b>{title}</b>{badge}")
        self.title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.title_label)

        self.preview_label = QLabel("Fotoğrafı sürükle\nveya tıkla")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(156, 156)
        self.preview_label.setStyleSheet(
            "QLabel { border: 2px dashed #5c6b7a; border-radius: 8px; "
            "background: #1e242b; color: #a7b4c2; padding: 6px; }"
        )
        layout.addWidget(self.preview_label, 1)

        self.clear_btn = QPushButton("Temizle")
        self.clear_btn.setVisible(False)
        self.clear_btn.clicked.connect(self.clear_photo)
        layout.addWidget(self.clear_btn)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            path, _ = QFileDialog.getOpenFileName(
                self,
                f"{self.title} Seç",
                "",
                "Görseller (*.png *.jpg *.jpeg *.webp *.bmp)",
            )
            if path:
                self.set_photo(path)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if Path(url.toLocalFile()).suffix.lower() in _IMAGE_EXTS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.suffix.lower() in _IMAGE_EXTS and p.exists():
                self.set_photo(str(p))
                break

    def set_photo(self, path: str) -> None:
        self.photo_path = path
        pix = QPixmap(path)
        if not pix.isNull():
            scaled = pix.scaled(150, 150, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.preview_label.setPixmap(scaled)
        else:
            self.preview_label.setText(Path(path).name)
        self.preview_label.setStyleSheet(
            "QLabel { border: 2px solid #3a86ff; border-radius: 8px; "
            "background: #14191e; padding: 2px; }"
        )
        self.clear_btn.setVisible(True)
        self.photo_changed.emit(path)

    def clear_photo(self) -> None:
        self.photo_path = None
        self.preview_label.clear()
        self.preview_label.setText("Fotoğrafı sürükle\nveya tıkla")
        self.preview_label.setStyleSheet(
            "QLabel { border: 2px dashed #5c6b7a; border-radius: 8px; "
            "background: #1e242b; color: #a7b4c2; padding: 6px; }"
        )
        self.clear_btn.setVisible(False)
        self.photo_changed.emit("")
