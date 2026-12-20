from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.player_db import PlayerDatabase


class PlayerSelectorWidget(QGroupBox):
    cpk_folder_requested = Signal()
    visual_browser_requested = Signal()

    def __init__(
        self,
        player_db: PlayerDatabase,
        available_cpk_ids: set[str],
        default_base_id: str = "100424",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__("Base Yüz ve Hedef Oyuncu ID", parent)
        self.player_db = player_db
        self.available_cpk_ids = available_cpk_ids

        layout = QVBoxLayout(self)

        top_btns = QHBoxLayout()
        self.cpk_dir_btn = QPushButton("CPK Klasörü Seç...")
        self.cpk_dir_btn.clicked.connect(self.cpk_folder_requested.emit)
        self.browser_btn = QPushButton("Görsel Tarayıcıdan Seç (3×3)")
        self.browser_btn.setStyleSheet(
            "QPushButton { background: #0f766e; color: white; font-weight: bold; padding: 5px; border-radius: 4px; }"
        )
        self.browser_btn.clicked.connect(self.visual_browser_requested.emit)
        top_btns.addWidget(self.cpk_dir_btn)
        top_btns.addWidget(self.browser_btn, 1)
        layout.addLayout(top_btns)

        self.cpk_status_lbl = QLabel("")
        self.cpk_status_lbl.setStyleSheet("color: #94a3b8; font-size: 11px;")
        layout.addWidget(self.cpk_status_lbl)

        form = QFormLayout()
        self.base_id_input = QLineEdit(default_base_id)
        self.base_id_input.setPlaceholderText("Ör: 100424")
        self.target_id_input = QLineEdit(default_base_id)
        self.target_id_input.setPlaceholderText("Ör: 99999 (yeni oyuncu ID)")

        hair_row = QHBoxLayout()
        self.hair_id_input = QLineEdit()
        self.hair_id_input.setPlaceholderText("Boş = base saç (ör: 100424)")
        self.hair_pick_btn = QPushButton("Seçili")
        self.hair_pick_btn.setFixedWidth(54)
        self.hair_pick_btn.setToolTip("Listedeki seçili oyuncunun ID'sini saç kaynağı yap")
        self.hair_pick_btn.clicked.connect(lambda: self._fill_from_selected(self.hair_id_input))
        self.hair_clear_btn = QPushButton("×")
        self.hair_clear_btn.setFixedWidth(28)
        self.hair_clear_btn.setToolTip("Temizle (base saç kullanılsın)")
        self.hair_clear_btn.clicked.connect(self.hair_id_input.clear)
        hair_row.addWidget(self.hair_id_input, 1)
        hair_row.addWidget(self.hair_pick_btn)
        hair_row.addWidget(self.hair_clear_btn)

        beard_row = QHBoxLayout()
        self.beard_id_input = QLineEdit()
        self.beard_id_input.setPlaceholderText("Boş = base/HRN (ör: 47287)")
        self.beard_pick_btn = QPushButton("Seçili")
        self.beard_pick_btn.setFixedWidth(54)
        self.beard_pick_btn.setToolTip("Listedeki seçili oyuncunun ID'sini sakal kaynağı yap")
        self.beard_pick_btn.clicked.connect(lambda: self._fill_from_selected(self.beard_id_input))
        self.beard_clear_btn = QPushButton("×")
        self.beard_clear_btn.setFixedWidth(28)
        self.beard_clear_btn.setToolTip("Temizle")
        self.beard_clear_btn.clicked.connect(self.beard_id_input.clear)
        beard_row.addWidget(self.beard_id_input, 1)
        beard_row.addWidget(self.beard_pick_btn)
        beard_row.addWidget(self.beard_clear_btn)

        form.addRow("Base Yüz ID (CPK):", self.base_id_input)
        form.addRow("Hedef Oyuncu ID:", self.target_id_input)
        form.addRow("Saç Kaynağı (CPK ID):", hair_row)
        form.addRow("Sakal Kaynağı (CPK ID):", beard_row)
        layout.addLayout(form)

        search_row = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("faceslist.txt / CPK içinde ara (isim veya ID)...")
        self.search_input.textChanged.connect(self._refresh_list)
        search_row.addWidget(self.search_input)
        layout.addLayout(search_row)

        self.player_list = QListWidget()
        self.player_list.setMaximumHeight(160)
        self.player_list.itemClicked.connect(self._on_item_clicked)
        layout.addWidget(self.player_list)

        self._refresh_list("")

    def _refresh_list(self, query: str) -> None:
        self.player_list.clear()
        matches = self.player_db.search(query, limit=200)
        added = 0
        for entry in matches:
            in_cpk = entry.player_id in self.available_cpk_ids
            if self.available_cpk_ids and not in_cpk:
                continue
            item = QListWidgetItem(entry.label)
            item.setData(256, entry.player_id)
            self.player_list.addItem(item)
            added += 1

        # Also allow searching raw numeric IDs present in CPK even if absent from faceslist.txt
        q = query.strip()
        if added == 0 and self.available_cpk_ids:
            for pid in sorted(self.available_cpk_ids, key=lambda x: int(x)):
                if not q or q in pid:
                    item = QListWidgetItem(f"{pid} (CPK)")
                    item.setData(256, pid)
                    self.player_list.addItem(item)
                    added += 1
                    if added >= 150:
                        break

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        pid = item.data(256)
        if pid:
            self.base_id_input.setText(str(pid))

    def _fill_from_selected(self, target_input: QLineEdit) -> None:
        item = self.player_list.currentItem()
        if item is not None:
            pid = item.data(256)
            if pid:
                target_input.setText(str(pid))

    def retranslate(self, lang: str) -> None:
        from core.i18n import tr
        self.setTitle(tr("ps_group", lang))
        self.cpk_dir_btn.setText(tr("ps_cpk_btn", lang))
        self.browser_btn.setText(tr("ps_browser_btn", lang))
        self.hair_pick_btn.setText(tr("ps_pick", lang))
        self.beard_pick_btn.setText(tr("ps_pick", lang))
        self.search_input.setPlaceholderText(tr("ps_search_ph", lang))

    def set_available_cpk_ids(self, ids: set[str], status_text: str = "") -> None:
        self.available_cpk_ids = ids
        if status_text:
            self.cpk_status_lbl.setText(status_text)
        self._refresh_list(self.search_input.text())

    def set_selected_role(self, role: str, player_id: str) -> None:
        pid = str(player_id).strip()
        if role == "base":
            self.base_id_input.setText(pid)
        elif role == "hair":
            self.hair_id_input.setText(pid)
        elif role == "beard":
            self.beard_id_input.setText(pid)

    def base_player_id(self) -> str:
        return self.base_id_input.text().strip()

    def target_player_id(self) -> str:
        return self.target_id_input.text().strip() or self.base_player_id()

    def hair_source_player_id(self) -> str:
        return self.hair_id_input.text().strip()

    def beard_source_player_id(self) -> str:
        return self.beard_id_input.text().strip()
