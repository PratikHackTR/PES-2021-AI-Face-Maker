from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.config import AppConfig
from core.i18n import tr


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total / (1024.0 * 1024.0)


class SettingsDialog(QDialog):
    def __init__(self, config: AppConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.config = config
        self.lang = getattr(config, "language", "tr") or "tr"
        self.setWindowTitle(tr("set_title", self.lang))
        self.setMinimumWidth(520)

        root = QVBoxLayout(self)
        form = QFormLayout()

        # CPK Folder
        cpk_row = QHBoxLayout()
        self.cpk_edit = QLineEdit(config.cpk_dir or "")
        cpk_btn = QPushButton(tr("set_browse", self.lang))
        cpk_btn.clicked.connect(self._browse_cpk)
        cpk_row.addWidget(self.cpk_edit, 1)
        cpk_row.addWidget(cpk_btn)
        form.addRow(tr("set_cpk_dir", self.lang), cpk_row)

        # Blender Path
        bl_row = QHBoxLayout()
        self.blender_edit = QLineEdit(config.blender_exe or "")
        bl_btn = QPushButton(tr("set_browse", self.lang))
        bl_btn.clicked.connect(self._browse_blender)
        bl_row.addWidget(self.blender_edit, 1)
        bl_row.addWidget(bl_btn)
        form.addRow(tr("set_blender", self.lang), bl_row)

        # Default Language
        self.lang_combo = QComboBox()
        self.lang_combo.addItem("Türkçe (TR)", "tr")
        self.lang_combo.addItem("English (EN)", "en")
        self.lang_combo.setCurrentIndex(0 if self.lang == "tr" else 1)
        form.addRow(tr("set_lang", self.lang), self.lang_combo)

        # Preview Cache Size & Clear Button
        cache_row = QHBoxLayout()
        self.cache_dir = Path(config.cache_dir) / "face_previews"
        self.cache_lbl = QLabel(f"{_dir_size_mb(self.cache_dir):.1f} MB")
        clear_btn = QPushButton(tr("set_clear_cache", self.lang))
        clear_btn.clicked.connect(self._clear_cache)
        cache_row.addWidget(self.cache_lbl, 1)
        cache_row.addWidget(clear_btn)
        form.addRow(tr("set_cache", self.lang), cache_row)

        root.addLayout(form)

        btns = QHBoxLayout()
        btns.addStretch(1)
        cancel_btn = QPushButton(tr("set_cancel", self.lang))
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton(tr("set_save", self.lang))
        save_btn.setStyleSheet("QPushButton { background: #2563eb; color: white; font-weight: bold; padding: 6px 14px; border-radius: 4px; }")
        save_btn.clicked.connect(self._on_save)
        btns.addWidget(cancel_btn)
        btns.addWidget(save_btn)
        root.addLayout(btns)

    def _browse_cpk(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, tr("set_cpk_dir", self.lang), self.cpk_edit.text())
        if chosen:
            self.cpk_edit.setText(chosen)

    def _browse_blender(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self, tr("set_blender", self.lang), self.blender_edit.text(), "blender.exe (blender.exe);;All (*.*)"
        )
        if chosen:
            self.blender_edit.setText(chosen)

    def _clear_cache(self) -> None:
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir, ignore_errors=True)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_lbl.setText("0.0 MB")
        QMessageBox.information(self, tr("set_title", self.lang), tr("set_cache_cleared", self.lang))

    def _on_save(self) -> None:
        self.selected_cpk_dir = self.cpk_edit.text().strip()
        self.selected_blender_exe = self.blender_edit.text().strip()
        self.selected_language = str(self.lang_combo.currentData())
        self.accept()
