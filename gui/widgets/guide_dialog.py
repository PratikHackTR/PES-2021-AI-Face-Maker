from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from core.i18n import YOUTUBE_GUIDE_URL, tr

_GUIDE_HTML_TR = """
<style>
  body { background: #141921; color: #e2e8f0; font-family: 'Segoe UI', sans-serif; line-height: 1.55; }
  .card { background: #1c2430; border: 1px solid #2e3a4d; border-radius: 8px; padding: 14px 16px; margin-bottom: 12px; }
  h2 { color: #60a5fa; margin-top: 0; font-size: 16px; }
  b { color: #f8fafc; }
  code { background: #0f172a; color: #38bdf8; padding: 2px 5px; border-radius: 4px; }
</style>
<div class="card">
  <h2>1. Hızlı Başlangıç</h2>
  <ul>
    <li>Önce üstten <b>CPK Klasörü Seç...</b> ile oyun klasöründeki <code>download</code> dizinini seçin (tüm CPK dosyaları saniyeler içinde indekslenir).</li>
    <li><b>Gerçek fotoğraflar</b> için ön + sağ + sol profil yükleyerek <code>multi_view</code> modunu kullanın.</li>
    <li><b>Yapay zekâ / tek fotoğraf</b> için yalnızca ön profil yükleyerek <code>single_view</code> modunu tercih edin.</li>
  </ul>
</div>
<div class="card">
  <h2>2. Base Yüz, Saç ve Sakal Seçimi</h2>
  <ul>
    <li><b>Görsel Tarayıcıdan Seç (3×3)</b> ile sonsuz kaydırmalı 3D stüdyo kataloğunu açın.</li>
    <li><b>Fotoğrafıma En Uyumlu Adayları Bul</b> butonu yüz yapısı + saç rengi/doluluğu + ten tonuna göre adayları en üste sıralar.</li>
    <li>İpucu: Ayrı 3D sakal mesh'i olmayan, temiz yüzlü base adayları seçmek çok daha doğal sonuç verir.</li>
  </ul>
</div>
<div class="card">
  <h2>3. İnce Ayarlar &amp; Mini 3D Editör</h2>
  <ul>
    <li><b>Kafa Ölçeği (%90–115):</b> Kafa boyutunu göz–ağız merkezinden ölçekleyerek diş/göz hizasını korur.</li>
    <li><b>Cilt Gözenek Detayı:</b> Base oyuncunun mikro cilt gözeneklerini HRN yüzüne Soft Light ile aktarır.</li>
    <li><b>Işık Eşitleme (De-Light):</b> Tek taraflı fotoğraf gölgelerini dengeler.</li>
    <li><b>Saç &amp; Sakal Rengi:</b> Kıl parlaklık detaylarını bozmadan renk tonunu saniyeler içinde günceller.</li>
    <li><b>Mini 3D Editör:</b> Grab/Smooth fırçaları ve bağımsız Sol/Sağ göz kaydırıcılarıyla hızlı rötuş yapıp doğrudan FPK paketleyin.</li>
  </ul>
</div>
<div class="card">
  <h2>4. Oyun İçi Kurulum (Sider livecpk)</h2>
  <ul>
    <li>Üretim bitince çıktı dosyaları <code>output/{ID}/#Win/face.fpk</code> ve <code>sourceimages/#windx11/</code> klasörüne kaydedilir.</li>
    <li>Bu klasör yapısını Sider <code>livecpk</code> altındaki <code>Asset/model/character/face/real/{ID}/</code> dizinine kopyalayın.</li>
  </ul>
</div>
"""

_GUIDE_HTML_EN = """
<style>
  body { background: #141921; color: #e2e8f0; font-family: 'Segoe UI', sans-serif; line-height: 1.55; }
  .card { background: #1c2430; border: 1px solid #2e3a4d; border-radius: 8px; padding: 14px 16px; margin-bottom: 12px; }
  h2 { color: #60a5fa; margin-top: 0; font-size: 16px; }
  b { color: #f8fafc; }
  code { background: #0f172a; color: #38bdf8; padding: 2px 5px; border-radius: 4px; }
</style>
<div class="card">
  <h2>1. Quick Start</h2>
  <ul>
    <li>Click <b>Select CPK Folder...</b> and choose your game's <code>download</code> directory (all CPKs are indexed in seconds).</li>
    <li>For <b>real photos</b>, provide front + right + left profiles for <code>multi_view</code> reconstruction.</li>
    <li>For <b>AI-generated or single photos</b>, load only the front photo to use <code>single_view</code> mode.</li>
  </ul>
</div>
<div class="card">
  <h2>2. Base Face, Hair &amp; Beard Selection</h2>
  <ul>
    <li>Open the infinite-scroll studio portrait catalog with <b>Pick from Visual Browser</b>.</li>
    <li>Use <b>Find Best Matches for My Photo</b> to rank candidates by facial structure, hair color/fullness, and skin tone.</li>
    <li>Tip: Prefer base heads without a separate heavy 3D beard mesh for the cleanest likeness transfer.</li>
  </ul>
</div>
<div class="card">
  <h2>3. Fine Tuning &amp; Mini 3D Editor</h2>
  <ul>
    <li><b>Head Scale (90%–115%):</b> Scales around the eye–mouth center so eyeballs and teeth stay locked to skeleton height.</li>
    <li><b>Skin Pore Detail:</b> Transfers high-pass micro-detail pores from the base face via Soft Light blending.</li>
    <li><b>De-Lighting:</b> Balances uneven one-sided photo lighting.</li>
    <li><b>Hair &amp; Beard Color:</b> Tints hair and beard while preserving natural strand luminance highlights &amp; shadows.</li>
    <li><b>Mini 3D Editor:</b> Refine with Grab/Smooth brushes and independent Left/Right eye sliders, then repack FPK in seconds.</li>
  </ul>
</div>
<div class="card">
  <h2>4. In-Game Installation (Sider livecpk)</h2>
  <ul>
    <li>Final files are written to <code>output/{ID}/#Win/face.fpk</code> and <code>sourceimages/#windx11/</code>.</li>
    <li>Copy this structure into your Sider <code>livecpk</code> folder under <code>Asset/model/character/face/real/{ID}/</code>.</li>
  </ul>
</div>
"""


class GuideDialog(QDialog):
    def __init__(self, lang: str = "tr", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("guide_title", lang))
        self.resize(760, 620)
        self.setStyleSheet("QDialog { background: #141921; }")

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        yt_btn = QPushButton(tr("guide_watch_btn", lang))
        yt_btn.setMinimumHeight(40)
        yt_btn.setStyleSheet(
            "QPushButton { background: #dc2626; color: white; font-weight: bold; font-size: 13px; border-radius: 6px; }"
            "QPushButton:hover { background: #ef4444; }"
        )
        yt_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(YOUTUBE_GUIDE_URL)))
        root.addWidget(yt_btn)

        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.setStyleSheet("QTextBrowser { background: #141921; border: none; }")
        browser.setHtml(_GUIDE_HTML_TR if lang == "tr" else _GUIDE_HTML_EN)
        root.addWidget(browser, 1)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton(tr("close", lang))
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(close_btn)
        root.addLayout(close_row)
