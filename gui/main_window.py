from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from core.config import AppConfig
from core.i18n import YOUTUBE_GUIDE_URL, tr
from core.job_manager import PipelineManager
from core.player_db import PlayerDatabase
from core.schemas import JobConfig
from gui.widgets.about_dialog import AboutDialog
from gui.widgets.face_browser_dialog import FaceBrowserDialog
from gui.widgets.guide_dialog import GuideDialog
from gui.widgets.photo_dropzone import PhotoDropZone
from gui.widgets.player_selector import PlayerSelectorWidget
from gui.widgets.preview_3d import Preview3DEditorWidget
from gui.widgets.settings_dialog import SettingsDialog
from gui.widgets.texture_sliders import TextureSlidersWidget
from gui.workers import ApplyMiniEditsWorker, FullPipelineWorker, RepackTextureWorker


class MainWindow(QMainWindow):
    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self.manager = PipelineManager(config)
        self.player_db = PlayerDatabase(config.faceslist_path)
        self.current_job: Optional[JobConfig] = None
        self._worker: Optional[object] = None

        try:
            self.available_cpk_ids = set(self.manager.cpk.list_player_ids())
        except Exception:
            self.available_cpk_ids = set()

        self.lang = getattr(config, "language", "tr") or "tr"
        self.setWindowTitle(tr("window_title", self.lang))
        self.resize(1180, 780)
        self._build_toolbar()
        self._build_ui()
        # Prompt for CPK folder on first launch if none configured
        if not self.config.cpk_dir and not (self.config.cpk_path and Path(self.config.cpk_path).exists()):
            QTimer.singleShot(250, self._on_choose_cpk_dir)

    def _build_toolbar(self) -> None:
        tb = QToolBar("TopToolbar", self)
        tb.setMovable(False)
        tb.setStyleSheet(
            "QToolBar { background: #171d26; border-bottom: 1px solid #2a3444; spacing: 6px; padding: 4px 8px; }"
            "QToolButton { color: #e2e8f0; padding: 5px 10px; border-radius: 4px; font-weight: bold; }"
            "QToolButton:hover { background: #263244; }"
        )
        self.addToolBar(Qt.TopToolBarArea, tb)

        self.act_lang = QAction(tr("tb_lang", self.lang), self)
        self.act_lang.triggered.connect(self._on_toggle_language)
        tb.addAction(self.act_lang)

        self.act_settings = QAction(tr("tb_settings", self.lang), self)
        self.act_settings.triggered.connect(self._on_open_settings)
        tb.addAction(self.act_settings)

        self.act_guide = QAction(tr("tb_guide", self.lang), self)
        self.act_guide.triggered.connect(lambda: GuideDialog(self.lang, self).exec())
        tb.addAction(self.act_guide)

        self.act_about = QAction(tr("tb_about", self.lang), self)
        self.act_about.triggered.connect(lambda: AboutDialog(self.lang, self).exec())
        tb.addAction(self.act_about)

        tb.addSeparator()
        self.act_video = QAction(tr("tb_video", self.lang), self)
        self.act_video.triggered.connect(lambda: QDesktopServices.openUrl(QUrl(YOUTUBE_GUIDE_URL)))
        tb.addAction(self.act_video)

    def _on_toggle_language(self) -> None:
        self.lang = "en" if self.lang == "tr" else "tr"
        self.config.language = self.lang
        self.config.save()
        self._retranslate_ui()
        self._append_log(tr("msg_lang_changed", self.lang))

    def _on_open_settings(self) -> None:
        dlg = SettingsDialog(self.config, self)
        if dlg.exec():
            cpk_changed = dlg.selected_cpk_dir and dlg.selected_cpk_dir != self.config.cpk_dir
            self.config.blender_exe = dlg.selected_blender_exe or self.config.blender_exe
            self.lang = dlg.selected_language
            self.config.language = self.lang
            self.config.save()
            self._retranslate_ui()
            if cpk_changed:
                try:
                    idx = self.manager.set_cpk_dir(dlg.selected_cpk_dir, force_rebuild=True, progress_cb=self._append_log)
                    self.available_cpk_ids = set(idx.list_player_ids())
                    self.player_selector.set_available_cpk_ids(self.available_cpk_ids)
                    self._update_cpk_status_label()
                except Exception as exc:
                    QMessageBox.critical(self, "CPK Error", str(exc))

    def _retranslate_ui(self) -> None:
        self.setWindowTitle(tr("window_title", self.lang))
        self.act_lang.setText(tr("tb_lang", self.lang))
        self.act_settings.setText(tr("tb_settings", self.lang))
        self.act_guide.setText(tr("tb_guide", self.lang))
        self.act_about.setText(tr("tb_about", self.lang))
        self.act_video.setText(tr("tb_video", self.lang))
        self.photos_group.setTitle(tr("photos_group", self.lang))
        self._update_mode_label()
        self.player_selector.retranslate(self.lang)
        self._update_cpk_status_label()
        self.texture_sliders.retranslate(self.lang)
        self.generate_btn.setText(tr("gen_btn", self.lang))
        self.open_blender_btn.setText(tr("open_blender_btn", self.lang))
        self.open_output_btn.setText(tr("open_output_btn", self.lang))
        self.preview_tabs.setTabText(0, tr("tab_3d", self.lang))
        self.preview_tabs.setTabText(1, tr("tab_final", self.lang))
        self.preview_tabs.setTabText(2, tr("tab_raw", self.lang))
        self.preview_tabs.setTabText(3, tr("tab_hrn", self.lang))
        self.log_group.setTitle(tr("log_group", self.lang))

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        splitter = QSplitter(Qt.Horizontal)
        root.addWidget(splitter)

        # LEFT COLUMN: Inputs & Actions
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(6, 6, 6, 6)

        self.photos_group = QGroupBox(tr("photos_group", self.lang))
        photos_layout = QHBoxLayout(self.photos_group)
        self.front_zone = PhotoDropZone(tr("photo_front", self.lang), required=True)
        self.right_zone = PhotoDropZone(tr("photo_right", self.lang), required=False)
        self.left_zone = PhotoDropZone(tr("photo_left", self.lang), required=False)
        photos_layout.addWidget(self.front_zone)
        photos_layout.addWidget(self.right_zone)
        photos_layout.addWidget(self.left_zone)
        left_layout.addWidget(self.photos_group)

        self.mode_label = QLabel("HRN Modu: <b>single_view</b> (yalnızca ön fotoğraf)")
        self.front_zone.photo_changed.connect(self._update_mode_label)
        self.right_zone.photo_changed.connect(self._update_mode_label)
        self.left_zone.photo_changed.connect(self._update_mode_label)
        left_layout.addWidget(self.mode_label)

        self.player_selector = PlayerSelectorWidget(
            player_db=self.player_db,
            available_cpk_ids=self.available_cpk_ids,
            default_base_id=self.config.default_base_player_id,
        )
        self.player_selector.cpk_folder_requested.connect(self._on_choose_cpk_dir)
        self.player_selector.visual_browser_requested.connect(self._on_open_face_browser)
        self._update_cpk_status_label()
        left_layout.addWidget(self.player_selector)

        self.texture_sliders = TextureSlidersWidget(lang=self.lang)
        self.texture_sliders.apply_requested.connect(self._on_repack_texture)
        left_layout.addWidget(self.texture_sliders)

        actions_row = QHBoxLayout()
        self.generate_btn = QPushButton("3D Yüz Üret & FPK Oluştur")
        self.generate_btn.setMinimumHeight(40)
        self.generate_btn.setStyleSheet("QPushButton { background: #2563eb; color: white; font-weight: bold; border-radius: 6px; }")
        self.generate_btn.clicked.connect(self._on_generate)
        actions_row.addWidget(self.generate_btn, 2)

        self.open_blender_btn = QPushButton("Blender 2.79b'de Aç")
        self.open_blender_btn.setMinimumHeight(40)
        self.open_blender_btn.setEnabled(False)
        self.open_blender_btn.clicked.connect(self._on_open_blender)
        actions_row.addWidget(self.open_blender_btn, 1)

        self.open_output_btn = QPushButton("Çıktı Klasörü")
        self.open_output_btn.setMinimumHeight(40)
        self.open_output_btn.setEnabled(False)
        self.open_output_btn.clicked.connect(self._on_open_output)
        actions_row.addWidget(self.open_output_btn, 1)
        left_layout.addLayout(actions_row)

        # RIGHT COLUMN: Preview Tabs & Live Log
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 6, 6, 6)

        self.preview_tabs = QTabWidget()
        self.preview_3d = Preview3DEditorWidget()
        self.preview_3d.save_edits_requested.connect(self._on_save_mini_edits)
        self.final_tex_preview = self._make_preview_label("Final PES Yüz Dokusu (face_bsm_alp)")
        self.raw_bake_preview = self._make_preview_label("Ham Blender Bake Çıktısı")
        self.hrn_tex_preview = self._make_preview_label("HRN Yüz Dokusu")
        self.preview_tabs.addTab(self.preview_3d, "3D Önizleme & Mini Editör")
        self.preview_tabs.addTab(self.final_tex_preview, "Final Doku")
        self.preview_tabs.addTab(self.raw_bake_preview, "Ham Bake")
        self.preview_tabs.addTab(self.hrn_tex_preview, "HRN Doku")
        right_layout.addWidget(self.preview_tabs, 3)

        self.log_group = QGroupBox(tr("log_group", self.lang))
        log_layout = QVBoxLayout(self.log_group)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        log_layout.addWidget(self.log_box)
        right_layout.addWidget(self.log_group, 2)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([580, 600])

        loaded_names = ", ".join(p.name for p in self.player_db.loaded_files) or "yok"
        self._append_log(
            f"Hazır. İsim listeleri ({loaded_names}): {len(self.player_db.entries)} benzersiz oyuncu | "
            f"CPK: {len(self.available_cpk_ids)} oyuncu bulundu."
        )
        if getattr(self.config, "hrn_backend", "wsl") == "wsl":
            self._append_log(
                f"HRN Backend: WSL2 ({self.config.wsl_distro} -> {self.config.wsl_hrn_python})"
            )
        elif not Path(self.config.hrn_python_exe).exists():
            self._append_log(
                f"UYARI: HRN Python ortamı henüz kurulu değil ({self.config.hrn_python_exe})."
            )

    def _make_preview_label(self, placeholder: str) -> QLabel:
        lbl = QLabel(placeholder)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setMinimumSize(420, 360)
        lbl.setStyleSheet("QLabel { background: #14191e; color: #8c9aad; border: 1px solid #2c3540; }")
        return lbl

    def _update_cpk_status_label(self) -> None:
        cpk_count = self.manager.cpk.cpk_count
        src = self.config.cpk_dir or self.config.cpk_path or "(seçilmedi)"
        self.player_selector.cpk_status_lbl.setText(
            f"CPK Kaynak: {src} ({cpk_count} CPK, {len(self.available_cpk_ids)} oyuncu)"
        )

    def _on_choose_cpk_dir(self) -> None:
        start_dir = self.config.cpk_dir or (str(Path(self.config.cpk_path).parent) if self.config.cpk_path else "")
        chosen = QFileDialog.getExistingDirectory(self, "CPK Klasörünü Seç (örn: download)", start_dir)
        if not chosen:
            return
        self._append_log(f"CPK klasörü taranıyor: {chosen} ...")
        try:
            idx = self.manager.set_cpk_dir(chosen, force_rebuild=True, progress_cb=self._append_log)
            self.available_cpk_ids = set(idx.list_player_ids())
            self.player_selector.set_available_cpk_ids(self.available_cpk_ids)
            self._update_cpk_status_label()
            self._append_log(
                f"CPK indeksi hazır: {idx.cpk_count} CPK dosyası, {len(self.available_cpk_ids)} oyuncu önbelleklendi."
            )
        except Exception as exc:
            QMessageBox.critical(self, "CPK Tarama Hatası", str(exc))

    def _on_open_face_browser(self) -> None:
        if not self.available_cpk_ids:
            QMessageBox.warning(self, "CPK Bulunamadı", "Lütfen önce bir CPK klasörü seçin.")
            return
        dlg = FaceBrowserDialog(
            self.manager,
            self.player_db,
            front_photo_path=self.front_zone.photo_path,
            lang=self.lang,
            parent=self,
        )
        if dlg.exec() and dlg.selected_role and dlg.selected_player_id:
            self.player_selector.set_selected_role(dlg.selected_role, dlg.selected_player_id)
            role_tr = {"base": "Base Yüz", "hair": "Saç Kaynağı", "beard": "Sakal Kaynağı"}.get(
                dlg.selected_role, dlg.selected_role
            )
            self._append_log(f"Görsel Tarayıcı: {role_tr} = {dlg.selected_player_id}")

    def _update_mode_label(self) -> None:
        if self.right_zone.photo_path or self.left_zone.photo_path:
            self.mode_label.setText(tr("hrn_mode_multi", self.lang))
        else:
            self.mode_label.setText(tr("hrn_mode_single", self.lang))

    def _append_log(self, text: str) -> None:
        self.log_box.appendPlainText(text)
        sb = self.log_box.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _set_busy(self, busy: bool) -> None:
        self.generate_btn.setEnabled(not busy)
        if not busy and self.current_job is not None:
            self.open_blender_btn.setEnabled(True)
            self.open_output_btn.setEnabled(bool(self.current_job.final_fpk_path))
            self.texture_sliders.apply_btn.setEnabled(bool(self.current_job.pes_raw_bake_png))

    def _load_preview(self, label: QLabel, img_path: Optional[str]) -> None:
        if not img_path or not Path(img_path).exists():
            return
        pix = QPixmap(img_path)
        if not pix.isNull():
            label.setPixmap(pix.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _refresh_previews(self, job: JobConfig) -> None:
        # Show opaque RGB preview so PES shader alpha=0 doesn't render skin black/transparent
        rgb_preview = str(Path(job.job_dir) / "_preview_final_rgb.png")
        if Path(rgb_preview).exists():
            self._load_preview(self.final_tex_preview, rgb_preview)
        else:
            self._load_preview(self.final_tex_preview, job.pes_final_texture_png)
        self._load_preview(self.raw_bake_preview, job.pes_raw_bake_png)
        self._load_preview(self.hrn_tex_preview, job.hrn_texture_png)
        self.preview_3d.load_job(
            Path(job.job_dir),
            job.eye_left_offset or job.eye_user_offset,
            job.eye_right_offset or job.eye_user_offset,
        )
        self.preview_3d.set_head_scale(getattr(job, "head_scale", 1.0))

    def _on_save_mini_edits(self) -> None:
        if self.current_job is None or not self.current_job.pes_fitted_vertices_json:
            return
        try:
            self.preview_3d.export_edited_vertices_to_json(Path(self.current_job.pes_fitted_vertices_json))
        except Exception as exc:
            QMessageBox.critical(self, "Kayıt Hatası", str(exc))
            return
        off_l, off_r = self.preview_3d.get_eye_offsets()
        self.current_job.eye_left_offset = off_l
        self.current_job.eye_right_offset = off_r
        self.current_job.head_scale = self.preview_3d.get_head_scale()
        self._append_log(
            f"Mini Editör düzenlemeleri kaydedildi "
            f"(Kafa Ölçeği: {self.current_job.head_scale * 100:.0f}% | "
            f"Sol: {off_l[0]:+.4f},{off_l[1]:+.4f},{off_l[2]:+.4f} | "
            f"Sağ: {off_r[0]:+.4f},{off_r[1]:+.4f},{off_r[2]:+.4f}). FPK paketleniyor..."
        )
        self._set_busy(True)

        worker = ApplyMiniEditsWorker(self.manager, self.current_job)
        worker.log_line.connect(self._append_log)
        worker.finished_job.connect(self._on_pipeline_done)
        worker.failed.connect(self._on_pipeline_failed)
        self._worker = worker
        worker.start()

    def _on_generate(self) -> None:
        if not self.front_zone.photo_path:
            QMessageBox.warning(self, "Eksik Fotoğraf", "Lütfen en azından Ön Profil fotoğrafını yükleyin.")
            return
        base_id = self.player_selector.base_player_id()
        target_id = self.player_selector.target_player_id()
        if not base_id.isdigit() or not target_id.isdigit():
            QMessageBox.warning(self, "Geçersiz ID", "Base ve Hedef Oyuncu ID sayısal olmalıdır.")
            return

        hair_id = self.player_selector.hair_source_player_id()
        beard_id = self.player_selector.beard_source_player_id()
        if (hair_id and not hair_id.isdigit()) or (beard_id and not beard_id.isdigit()):
            QMessageBox.warning(self, "Geçersiz ID", "Saç ve Sakal Kaynağı ID alanları sayısal (veya boş) olmalıdır.")
            return

        job = self.manager.create_job(
            base_player_id=base_id,
            target_player_id=target_id,
            front_photo=self.front_zone.photo_path,
            right_photo=self.right_zone.photo_path,
            left_photo=self.left_zone.photo_path,
            adjustments=self.texture_sliders.get_adjustments(),
            hair_source_player_id=hair_id or None,
            beard_source_player_id=beard_id or None,
        )
        self.current_job = job
        self.log_box.clear()
        self._append_log(f"İş başlatıldı: {job.job_id} (base={base_id}, target={target_id}, mode={job.hrn_mode})")
        self._set_busy(True)

        worker = FullPipelineWorker(self.manager, job)
        worker.log_line.connect(self._append_log)
        worker.finished_job.connect(self._on_pipeline_done)
        worker.failed.connect(self._on_pipeline_failed)
        self._worker = worker
        worker.start()

    def _on_repack_texture(self) -> None:
        if self.current_job is None or not self.current_job.pes_raw_bake_png:
            return
        self.current_job.texture_adjustments = self.texture_sliders.get_adjustments()
        self._append_log("Doku ayarları yeniden uygulanıyor ve FPK paketleniyor...")
        self._set_busy(True)

        worker = RepackTextureWorker(self.manager, self.current_job)
        worker.log_line.connect(self._append_log)
        worker.finished_job.connect(self._on_pipeline_done)
        worker.failed.connect(self._on_pipeline_failed)
        self._worker = worker
        worker.start()

    def _on_pipeline_done(self, job: JobConfig) -> None:
        self.current_job = job
        self._refresh_previews(job)
        self._set_busy(False)
        self._append_log("Tamamlandı!")

    def _on_pipeline_failed(self, err: str) -> None:
        self._set_busy(False)
        self._append_log("HATA:\n" + err)
        QMessageBox.critical(self, "Pipeline Hatası", err[:1200])

    def _on_open_blender(self) -> None:
        if self.current_job is None:
            return
        self.manager.open_in_blender(self.current_job)
        self._append_log("Blender 2.79b açılıyor...")

    def _on_open_output(self) -> None:
        if self.current_job is None or not self.current_job.output_dir:
            return
        out_dir = Path(self.current_job.output_dir)
        if out_dir.exists():
            os.startfile(str(out_dir))
