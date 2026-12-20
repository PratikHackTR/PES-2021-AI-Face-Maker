from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.face_matcher import rank_cached_base_candidates
from core.i18n import tr
from core.job_manager import PipelineManager
from core.player_db import PlayerDatabase


class _PreviewCardSignals(QObject):
    ready = Signal(int, str, str)  # (filter_token, player_id, cache_dir)
    failed = Signal(int, str, str)


class _PreviewCardWorker(QRunnable):
    def __init__(
        self,
        manager: PipelineManager,
        filter_token: int,
        player_id: str,
        signals: _PreviewCardSignals,
    ) -> None:
        super().__init__()
        self.manager = manager
        self.filter_token = filter_token
        self.player_id = player_id
        self.signals = signals

    def run(self) -> None:
        try:
            cache_dir = self.manager.ensure_player_preview_cache(self.player_id)
            self.signals.ready.emit(self.filter_token, self.player_id, str(cache_dir))
        except Exception as exc:
            self.signals.failed.emit(self.filter_token, self.player_id, str(exc))


class _FaceCard(QFrame):
    def __init__(
        self,
        player_id: str,
        label: str,
        on_pick: Callable[[str, str], None],
        badge: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.player_id = player_id
        self._on_pick = on_pick
        self._loaded = False
        self._requested = False
        self.setMinimumSize(240, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(318)
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet(
            "QFrame { background: #1a2029; border: 1px solid #2e3948; border-radius: 6px; }"
            "QLabel { border: none; color: #e2e8f0; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        self.img_lbl = QLabel("Yükleniyor...")
        self.img_lbl.setAlignment(Qt.AlignCenter)
        self.img_lbl.setMinimumHeight(232)
        self.img_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.img_lbl.setStyleSheet("background: #141921; color: #8b9bb0; border-radius: 4px;")
        layout.addWidget(self.img_lbl, 1)

        title_text = f"{label}  [{badge}]" if badge else label
        self.title_lbl = QLabel(title_text)
        self.title_lbl.setAlignment(Qt.AlignCenter)
        self.title_lbl.setStyleSheet("font-weight: bold; font-size: 11px; color: #f1f5f9;")
        layout.addWidget(self.title_lbl)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        base_btn = QPushButton("Base Yüz")
        base_btn.setStyleSheet("QPushButton { background: #2563eb; color: white; font-size: 11px; padding: 4px; border-radius: 4px; }")
        hair_btn = QPushButton("Saç")
        hair_btn.setStyleSheet("QPushButton { background: #0d9488; color: white; font-size: 11px; padding: 4px; border-radius: 4px; }")
        beard_btn = QPushButton("Sakal")
        beard_btn.setStyleSheet("QPushButton { background: #9333ea; color: white; font-size: 11px; padding: 4px; border-radius: 4px; }")
        base_btn.clicked.connect(lambda: self._on_pick("base", self.player_id))
        hair_btn.clicked.connect(lambda: self._on_pick("hair", self.player_id))
        beard_btn.clicked.connect(lambda: self._on_pick("beard", self.player_id))
        btn_row.addWidget(base_btn, 2)
        btn_row.addWidget(hair_btn, 1)
        btn_row.addWidget(beard_btn, 1)
        layout.addLayout(btn_row)

    def set_preview(self, cache_dir: Path) -> None:
        self._loaded = True
        card_png = cache_dir / "preview_card.png"
        if not card_png.exists():
            card_png = cache_dir / "face_rgb.png"
        if card_png.exists():
            pix = QPixmap(str(card_png))
            if not pix.isNull():
                self.img_lbl.setPixmap(pix.scaled(272, 232, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                return
        self.img_lbl.setText("Önizleme yok")

    def set_error(self, msg: str) -> None:
        self._loaded = True
        self.img_lbl.setText(f"Hata:\n{msg[:45]}")


def _load_optional_players_meta(faces_dir: Path) -> dict[str, dict[str, str]]:
    """Optionally load faces/players_meta.csv (columns: id,name,nationality,league,team)."""
    meta_csv = faces_dir / "players_meta.csv"
    out: dict[str, dict[str, str]] = {}
    if not meta_csv.is_file():
        return out
    try:
        with meta_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                pid = (row.get("id") or "").strip()
                if not pid.isdigit():
                    continue
                out[pid] = {
                    "nationality": (row.get("nationality") or "").strip(),
                    "league": (row.get("league") or "").strip(),
                    "team": (row.get("team") or "").strip(),
                }
    except Exception:
        return {}
    return out


class FaceBrowserDialog(QDialog):
    """Full-screen infinite-scroll 4-column visual face browser with filters & photo matcher."""

    COLUMNS = 4
    INITIAL_BATCH = 24
    LOAD_MORE_BATCH = 16

    def __init__(
        self,
        manager: PipelineManager,
        player_db: PlayerDatabase,
        front_photo_path: Optional[str] = None,
        lang: str = "tr",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.manager = manager
        self.player_db = player_db
        self.front_photo_path = front_photo_path
        self.lang = lang
        self._current_cols = 6
        self.selected_role: Optional[str] = None
        self.selected_player_id: Optional[str] = None

        self._players_meta = _load_optional_players_meta(Path(self.manager.config.faceslist_path).parent)
        self._match_scores: dict[str, float] = {}
        self._all_items: list[tuple[str, str]] = []
        self._filtered: list[tuple[str, str]] = []
        self._cards_by_id: dict[str, _FaceCard] = {}
        self._rendered_count = 0
        self._filter_token = 0

        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(3)
        self._signals = _PreviewCardSignals()
        self._signals.ready.connect(self._on_card_ready)
        self._signals.failed.connect(self._on_card_failed)

        self._lazy_timer = QTimer(self)
        self._lazy_timer.setSingleShot(True)
        self._lazy_timer.setInterval(80)
        self._lazy_timer.timeout.connect(self._load_visible_cards)

        self.setWindowTitle(tr("br_title", self.lang))
        self._build_ui()
        self._build_catalog()
        self._apply_filter()
        self.showMaximized()

    def _compute_column_count(self) -> int:
        w = max(800, self.scroll.viewport().width() if hasattr(self, "scroll") else self.width())
        if w >= 1750:
            return 6
        if w >= 1420:
            return 5
        if w >= 1060:
            return 4
        return 3

    def _reflow_grid(self) -> None:
        cols = self._compute_column_count()
        if cols == self._current_cols and self.grid.columnStretch(0) == 1:
            return
        self._current_cols = cols
        # Reset old column stretches and apply equal stretch across active columns
        for c in range(8):
            self.grid.setColumnStretch(c, 1 if c < cols else 0)
        ordered = [self._cards_by_id[pid] for pid, _lbl in self._filtered[:self._rendered_count] if pid in self._cards_by_id]
        for idx, card in enumerate(ordered):
            self.grid.addWidget(card, idx // cols, idx % cols)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if hasattr(self, "grid"):
            self._reflow_grid()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        top = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Oyuncu adı (faces*.txt) veya ID ile anlık ara...")
        self.search_input.textChanged.connect(self._apply_filter)
        top.addWidget(self.search_input, 2)

        top.addWidget(QLabel("Saç Tipi:"))
        self.hair_filter = QComboBox()
        self.hair_filter.addItems(["Tümü", "Kısa", "Uzun", "Kel", "Özel/Şapka"])
        self.hair_filter.currentTextChanged.connect(self._apply_filter)
        top.addWidget(self.hair_filter)

        # Optional metadata dropdowns (auto-populated if faces/players_meta.csv exists)
        self.nat_filter = QComboBox()
        self.league_filter = QComboBox()
        self.team_filter = QComboBox()
        has_meta = bool(self._players_meta)
        for lbl_txt, cb, key in (
            ("Milliyet:", self.nat_filter, "nationality"),
            ("Lig:", self.league_filter, "league"),
            ("Takım:", self.team_filter, "team"),
        ):
            vals = sorted({m[key] for m in self._players_meta.values() if m.get(key)})
            cb.addItem("Tümü")
            cb.addItems(vals)
            cb.currentTextChanged.connect(self._apply_filter)
            lbl = QLabel(lbl_txt)
            lbl.setVisible(has_meta)
            cb.setVisible(has_meta)
            top.addWidget(lbl)
            top.addWidget(cb)

        self.match_btn = QPushButton("Fotoğrafıma En Uyumlu Adayları Bul")
        self.match_btn.setStyleSheet(
            "QPushButton { background: #d97706; color: white; font-weight: bold; padding: 5px 10px; border-radius: 4px; }"
        )
        self.match_btn.clicked.connect(self._on_find_best_matches)
        top.addWidget(self.match_btn)

        self.count_lbl = QLabel("0 oyuncu")
        self.count_lbl.setStyleSheet("font-weight: bold; padding: 0 6px;")
        top.addWidget(self.count_lbl)

        close_btn = QPushButton("Kapat")
        close_btn.clicked.connect(self.reject)
        top.addWidget(close_btn)
        root.addLayout(top)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setSpacing(10)
        self.grid.setContentsMargins(6, 6, 6, 6)
        self.grid.setAlignment(Qt.AlignTop)
        for c in range(self._current_cols):
            self.grid.setColumnStretch(c, 1)
        self.scroll.setWidget(self.grid_host)
        self.scroll.verticalScrollBar().valueChanged.connect(self._on_scrolled)
        root.addWidget(self.scroll, 1)

    def _build_catalog(self) -> None:
        items: list[tuple[str, str]] = []
        for pid in self.manager.cpk.list_player_ids():
            entry = self.player_db.get(pid)
            items.append((pid, entry.label if entry is not None else f"{pid} (CPK)"))
        self._all_items = items

    def _cached_hair_type(self, pid: str) -> str:
        meta_p = self.manager.face_preview_cache_dir / pid / "meta.json"
        if not meta_p.exists():
            return ""
        try:
            return str(json.loads(meta_p.read_text(encoding="utf-8")).get("hair_type", ""))
        except Exception:
            return ""

    def _on_find_best_matches(self) -> None:
        if not self.front_photo_path or not Path(self.front_photo_path).exists():
            QMessageBox.information(
                self,
                "Ön Fotoğraf Eksik",
                "Lütfen önce ana pencerede bir 'Ön Profil' fotoğrafı yükleyin.",
            )
            return
        ranked = rank_cached_base_candidates(
            Path(self.front_photo_path),
            self.manager.face_preview_cache_dir,
        )
        if not ranked:
            QMessageBox.information(
                self,
                "Önbellek Boş",
                "Eşleştirme için önce birkaç oyuncuyu tarayıcıda görüntüleyin (preview_card.png önbelleği).",
            )
            return
        self._match_scores = dict(ranked)
        self._apply_filter()

    def _clear_grid(self) -> None:
        while self.grid.count():
            item = self.grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._cards_by_id.clear()
        self._rendered_count = 0

    def _apply_filter(self) -> None:
        self._filter_token += 1
        q = self.search_input.text().strip().lower()
        hair_sel = self.hair_filter.currentText()
        nat_sel = self.nat_filter.currentText()
        lg_sel = self.league_filter.currentText()
        tm_sel = self.team_filter.currentText()

        out: list[tuple[str, str]] = []
        for pid, lbl in self._all_items:
            if q and q not in pid.lower() and q not in lbl.lower():
                continue
            if hair_sel != "Tümü":
                ht = self._cached_hair_type(pid)
                if ht != hair_sel:
                    continue
            if self._players_meta:
                pm = self._players_meta.get(pid, {})
                if nat_sel != "Tümü" and pm.get("nationality") != nat_sel:
                    continue
                if lg_sel != "Tümü" and pm.get("league") != lg_sel:
                    continue
                if tm_sel != "Tümü" and pm.get("team") != tm_sel:
                    continue
            out.append((pid, lbl))

        if self._match_scores:
            out.sort(key=lambda pair: self._match_scores.get(pair[0], -1.0), reverse=True)

        self._filtered = out
        self.count_lbl.setText(f"{len(self._filtered)} oyuncu")
        self._clear_grid()
        self.scroll.verticalScrollBar().setValue(0)
        self._append_cards(self.INITIAL_BATCH)
        self._lazy_timer.start()

    def _append_cards(self, count: int) -> None:
        cols = self._compute_column_count()
        self._current_cols = cols
        for c in range(8):
            self.grid.setColumnStretch(c, 1 if c < cols else 0)
        end = min(len(self._filtered), self._rendered_count + count)
        for idx in range(self._rendered_count, end):
            pid, lbl = self._filtered[idx]
            score = self._match_scores.get(pid)
            badge = f"%{score:.0f}" if score is not None else ""
            card = _FaceCard(pid, lbl, self._on_card_picked, badge=badge, parent=self.grid_host)
            self._cards_by_id[pid] = card
            self.grid.addWidget(card, idx // cols, idx % cols)
        self._rendered_count = end

    def _on_scrolled(self, value: int) -> None:
        sb = self.scroll.verticalScrollBar()
        if sb.maximum() > 0 and value >= sb.maximum() - 420 and self._rendered_count < len(self._filtered):
            self._append_cards(self.LOAD_MORE_BATCH)
        self._lazy_timer.start()

    def _load_visible_cards(self) -> None:
        vp = self.scroll.viewport()
        top_y = self.scroll.verticalScrollBar().value() - 120
        bot_y = top_y + vp.height() + 420
        token = self._filter_token
        for pid, card in list(self._cards_by_id.items()):
            if card._loaded or card._requested:
                continue
            cy = card.y()
            if top_y <= cy + card.height() and cy <= bot_y:
                card._requested = True
                # Instant hit if already cached on disk
                cdir = self.manager.face_preview_cache_dir / pid
                if (cdir / "ready_v3.flag").exists() and (cdir / "preview_card.png").exists():
                    card.set_preview(cdir)
                else:
                    self._pool.start(_PreviewCardWorker(self.manager, token, pid, self._signals))

    def _on_card_ready(self, token: int, player_id: str, cache_dir: str) -> None:
        if token != self._filter_token:
            return
        card = self._cards_by_id.get(player_id)
        if card is not None:
            card.set_preview(Path(cache_dir))

    def _on_card_failed(self, token: int, player_id: str, err: str) -> None:
        if token != self._filter_token:
            return
        card = self._cards_by_id.get(player_id)
        if card is not None:
            card.set_error(err)

    def _on_card_picked(self, role: str, player_id: str) -> None:
        self.selected_role = role
        self.selected_player_id = player_id
        self.accept()
