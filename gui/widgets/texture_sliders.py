from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from core.i18n import HAIR_PRESET_COLORS, tr
from core.schemas import TextureAdjustments


class _LabeledSlider(QWidget):
    changed = Signal()

    def __init__(self, minimum: int, maximum: int, default: int, fmt: str = "{:.2f}", scale: float = 0.01) -> None:
        super().__init__()
        self._scale = scale
        self._fmt = fmt
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(minimum, maximum)
        self.slider.setValue(default)
        self.val_label = QLabel()
        self.val_label.setFixedWidth(48)
        self.val_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.val_label)
        self.slider.valueChanged.connect(self._update_label)
        self._update_label(default)

    def _update_label(self, v: int) -> None:
        self.val_label.setText(self._fmt.format(v * self._scale))
        self.changed.emit()

    def value(self) -> float:
        return self.slider.value() * self._scale

    def set_raw(self, v: int) -> None:
        self.slider.setValue(v)


class _ColorTintRow(QWidget):
    def __init__(self, lang: str = "tr", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._color_hex: Optional[str] = None
        self._lang = lang
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(3)

        top = QHBoxLayout()
        top.setSpacing(3)
        self.pick_btn = QPushButton(tr("sl_pick_color", lang))
        self.pick_btn.setFixedWidth(74)
        self.pick_btn.clicked.connect(self._on_pick_dialog)
        top.addWidget(self.pick_btn)

        self.swatches: list[tuple[str, QPushButton]] = []
        for key, hex_col in HAIR_PRESET_COLORS:
            b = QPushButton()
            b.setFixedSize(20, 20)
            b.setToolTip(tr(key, lang))
            b.setStyleSheet(f"QPushButton {{ background: {hex_col}; border: 1px solid #64748b; border-radius: 3px; }}")
            b.clicked.connect(lambda _=False, hx=hex_col: self._select_hex(hx))
            self.swatches.append((key, b))
            top.addWidget(b)

        self.reset_btn = QPushButton(tr("sl_reset_orig", lang))
        self.reset_btn.setFixedWidth(62)
        self.reset_btn.clicked.connect(self.reset_color)
        top.addWidget(self.reset_btn)
        top.addStretch(1)
        root.addLayout(top)

        self.strength = _LabeledSlider(0, 100, 0, "{:.0%}", 0.01)
        root.addWidget(self.strength)

    def _select_hex(self, hex_col: str) -> None:
        self._color_hex = hex_col
        self.pick_btn.setStyleSheet(f"QPushButton {{ background: {hex_col}; color: white; font-weight: bold; border-radius: 3px; }}")
        if self.strength.slider.value() == 0:
            self.strength.set_raw(65)

    def _on_pick_dialog(self) -> None:
        init = QColor(self._color_hex) if self._color_hex else QColor("#3d2618")
        col = QColorDialog.getColor(init, self, tr("sl_pick_color", self._lang))
        if col.isValid():
            self._select_hex(col.name())

    def reset_color(self) -> None:
        self._color_hex = None
        self.pick_btn.setStyleSheet("")
        self.strength.set_raw(0)

    def color_hex(self) -> Optional[str]:
        return self._color_hex

    def strength_value(self) -> float:
        return self.strength.value()

    def retranslate(self, lang: str) -> None:
        self._lang = lang
        self.pick_btn.setText(tr("sl_pick_color", lang))
        self.reset_btn.setText(tr("sl_reset_orig", lang))
        for key, btn in self.swatches:
            btn.setToolTip(tr(key, lang))


class TextureSlidersWidget(QGroupBox):
    apply_requested = Signal()

    def __init__(self, lang: str = "tr", parent: Optional[QWidget] = None) -> None:
        super().__init__(tr("sl_group", lang), parent)
        self._lang = lang
        layout = QVBoxLayout(self)
        self._form = QFormLayout()

        self.geometry_strength = _LabeledSlider(0, 100, 85, "{:.0%}", 0.01)
        self.delight_strength = _LabeledSlider(0, 100, 75, "{:.0%}", 0.01)
        self.sharpen_strength = _LabeledSlider(0, 100, 45, "{:.0%}", 0.01)
        self.brightness = _LabeledSlider(-100, 100, 0, "{:+.2f}", 0.01)
        self.contrast = _LabeledSlider(20, 200, 100, "{:.2f}", 0.01)
        self.saturation = _LabeledSlider(0, 200, 100, "{:.2f}", 0.01)
        self.temperature = _LabeledSlider(-100, 100, 0, "{:+.2f}", 0.01)
        self.skin_match = _LabeledSlider(0, 100, 85, "{:.0%}", 0.01)
        self.micro_detail = _LabeledSlider(0, 100, 35, "{:.0%}", 0.01)
        self.beard_strength = _LabeledSlider(0, 100, 0, "{:.0%}", 0.01)
        self.edge_feather = _LabeledSlider(0, 50, 18, "{:.0f}px", 1.0)
        self.hair_color_row = _ColorTintRow(lang=lang)
        self.beard_color_row = _ColorTintRow(lang=lang)

        self._rows: list[tuple[str, QLabel, QWidget]] = []
        for key, widget in (
            ("sl_geom", self.geometry_strength),
            ("sl_delight", self.delight_strength),
            ("sl_sharpen", self.sharpen_strength),
            ("sl_bright", self.brightness),
            ("sl_contrast", self.contrast),
            ("sl_sat", self.saturation),
            ("sl_temp", self.temperature),
            ("sl_skin", self.skin_match),
            ("sl_micro", self.micro_detail),
            ("sl_beard", self.beard_strength),
            ("sl_feather", self.edge_feather),
            ("sl_hair_color", self.hair_color_row),
            ("sl_beard_color", self.beard_color_row),
        ):
            lbl = QLabel(tr(key, lang))
            self._form.addRow(lbl, widget)
            self._rows.append((key, lbl, widget))
        layout.addLayout(self._form)

        btn_row = QHBoxLayout()
        self.reset_btn = QPushButton(tr("sl_reset", lang))
        self.reset_btn.clicked.connect(self.reset_defaults)
        self.apply_btn = QPushButton(tr("sl_apply", lang))
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self.apply_requested.emit)
        btn_row.addWidget(self.reset_btn)
        btn_row.addWidget(self.apply_btn, 1)
        layout.addLayout(btn_row)

    def retranslate(self, lang: str) -> None:
        self._lang = lang
        self.setTitle(tr("sl_group", lang))
        for key, lbl, _w in self._rows:
            lbl.setText(tr(key, lang))
        self.hair_color_row.retranslate(lang)
        self.beard_color_row.retranslate(lang)
        self.reset_btn.setText(tr("sl_reset", lang))
        self.apply_btn.setText(tr("sl_apply", lang))

    def reset_defaults(self) -> None:
        self.geometry_strength.set_raw(85)
        self.delight_strength.set_raw(75)
        self.sharpen_strength.set_raw(45)
        self.brightness.set_raw(0)
        self.contrast.set_raw(100)
        self.saturation.set_raw(100)
        self.temperature.set_raw(0)
        self.skin_match.set_raw(85)
        self.micro_detail.set_raw(35)
        self.beard_strength.set_raw(0)
        self.edge_feather.set_raw(18)
        self.hair_color_row.reset_color()
        self.beard_color_row.reset_color()

    def get_adjustments(self) -> TextureAdjustments:
        return TextureAdjustments(
            geometry_strength=self.geometry_strength.value(),
            delight_strength=self.delight_strength.value(),
            sharpen_strength=self.sharpen_strength.value(),
            brightness=self.brightness.value(),
            contrast=self.contrast.value(),
            saturation=self.saturation.value(),
            temperature=self.temperature.value(),
            skin_match_strength=self.skin_match.value(),
            micro_detail_strength=self.micro_detail.value(),
            beard_strength=self.beard_strength.value(),
            edge_feather=int(round(self.edge_feather.value())),
            hair_color_hex=self.hair_color_row.color_hex(),
            hair_color_strength=self.hair_color_row.strength_value(),
            beard_color_hex=self.beard_color_row.color_hex(),
            beard_color_strength=self.beard_color_row.strength_value(),
        )
