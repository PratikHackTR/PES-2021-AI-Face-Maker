from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from OpenGL import GL, GLU


@dataclass
class _MeshData:
    verts: np.ndarray            # (N, 3) float32 in Blender world space (+Z up, -Y front)
    orig_verts: np.ndarray       # (N, 3) float32 copy for reset
    uvs: np.ndarray              # (M, 2) float32
    faces_v: np.ndarray          # (T, 3) int32
    faces_uv: np.ndarray         # (T, 3) int32
    adj: list[list[int]]         # vertex adjacency for Smooth brush
    tex_id: int = 0
    tex_path: Optional[Path] = None


def _load_obj(path: Path) -> Optional[_MeshData]:
    if not path.exists():
        return None
    verts = []
    uvs = []
    faces_v = []
    faces_uv = []
    with path.open("r", encoding="utf-8", errors="replace") as fp:
        for line in fp:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("vt "):
                parts = line.split()
                if len(parts) >= 3:
                    uvs.append((float(parts[1]), float(parts[2])))
            elif line.startswith("f "):
                toks = line.split()[1:]
                fv = []
                ft = []
                for t in toks:
                    segs = t.split("/")
                    fv.append(int(segs[0]) - 1)
                    ft.append(int(segs[1]) - 1 if len(segs) > 1 and segs[1] else 0)
                for k in range(1, len(fv) - 1):
                    faces_v.append((fv[0], fv[k], fv[k + 1]))
                    faces_uv.append((ft[0], ft[k], ft[k + 1]))

    if not verts or not faces_v:
        return None
    v_arr = np.asarray(verts, dtype=np.float32)
    uv_arr = np.asarray(uvs, dtype=np.float32) if uvs else np.zeros((1, 2), dtype=np.float32)
    fv_arr = np.asarray(faces_v, dtype=np.int32)
    ft_arr = np.asarray(faces_uv, dtype=np.int32)

    adj: list[set[int]] = [set() for _ in range(len(v_arr))]
    for a, b, c in fv_arr:
        adj[a].update((int(b), int(c)))
        adj[b].update((int(a), int(c)))
        adj[c].update((int(a), int(b)))
    adj_list = [sorted(s) for s in adj]

    return _MeshData(
        verts=v_arr.copy(),
        orig_verts=v_arr.copy(),
        uvs=uv_arr,
        faces_v=fv_arr,
        faces_uv=ft_arr,
        adj=adj_list,
    )


def _upload_texture(img_path: Optional[Path]) -> int:
    if img_path is None or not img_path.exists():
        return 0
    img = Image.open(img_path).convert("RGBA")
    img = img.transpose(Image.FLIP_TOP_BOTTOM)
    data = img.tobytes()
    tex_id = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, tex_id)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
    GLU.gluBuild2DMipmaps(
        GL.GL_TEXTURE_2D, GL.GL_RGBA, img.width, img.height, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, data
    )
    GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
    return int(tex_id)


class _FaceGLViewport(QOpenGLWidget):
    status_changed = Signal(str)
    before_edit = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 400)
        self.head: Optional[_MeshData] = None
        self.eye_parts: Optional[_MeshData] = None
        self.hair: Optional[_MeshData] = None
        self.eye_left_offset = np.zeros(3, dtype=np.float32)
        self.eye_right_offset = np.zeros(3, dtype=np.float32)

        self.yaw = 0.0
        self.pitch = 6.0
        self.distance = 0.42
        self.target = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        self.mode = "orbit"  # "orbit", "grab", "smooth"
        self.brush_radius = 0.028
        self.x_symmetry = False  # Default OFF for independent tweaking!
        self.wireframe = False
        self.show_hair = True
        self.show_eyes = True

        self._last_pos = None
        self._active_vert: Optional[int] = None
        self._grab_anchor: Optional[np.ndarray] = None
        self._grab_depth: float = 0.5
        self._grab_snapshot: Optional[np.ndarray] = None
        self._dirty = False

    def load_job_meshes(
        self,
        preview_dir: Path,
        face_tex: Optional[Path],
        hair_tex: Optional[Path],
        eye_tex: Optional[Path],
        eye_left_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        eye_right_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.head = _load_obj(preview_dir / "preview_head.obj")
        self.eye_parts = _load_obj(preview_dir / "preview_eye_parts.obj")
        self.hair = _load_obj(preview_dir / "preview_hair.obj")
        self.eye_left_offset = np.asarray(eye_left_offset, dtype=np.float32)
        self.eye_right_offset = np.asarray(eye_right_offset, dtype=np.float32)
        self._dirty = False

        if self.head is not None:
            self.head.tex_path = face_tex
            mn, mx = self.head.verts.min(axis=0), self.head.verts.max(axis=0)
            self.target = (mn + mx) * 0.5
            span = float((mx - mn).max())
            self.distance = max(0.28, span * 1.65)
        if self.eye_parts is not None:
            self.eye_parts.tex_path = eye_tex
        if self.hair is not None:
            self.hair.tex_path = hair_tex

        if self.isValid():
            self.makeCurrent()
            for m in (self.head, self.eye_parts, self.hair):
                if m is not None and m.tex_path is not None:
                    m.tex_id = _upload_texture(m.tex_path)
            self.doneCurrent()
        self.update()

    def set_eye_offsets(
        self,
        left_xyz: tuple[float, float, float],
        right_xyz: tuple[float, float, float],
    ) -> None:
        self.eye_left_offset = np.asarray(left_xyz, dtype=np.float32)
        self.eye_right_offset = np.asarray(right_xyz, dtype=np.float32)
        self.update()

    def reset_edits(self) -> None:
        if self.head is not None:
            self.head.verts = self.head.orig_verts.copy()
        self._dirty = False
        self.update()

    def initializeGL(self) -> None:  # noqa: N802
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glLightModeli(GL.GL_LIGHT_MODEL_TWO_SIDE, GL.GL_TRUE)
        GL.glClearColor(0.11, 0.13, 0.16, 1.0)
        for m in (self.head, self.eye_parts, self.hair):
            if m is not None and m.tex_path is not None:
                m.tex_id = _upload_texture(m.tex_path)

    def resizeGL(self, w: int, h: int) -> None:  # noqa: N802
        GL.glViewport(0, 0, max(1, w), max(1, h))

    def _apply_camera(self) -> None:
        w = max(1, self.width())
        h = max(1, self.height())
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        GLU.gluPerspective(35.0, w / float(h), 0.02, 10.0)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadIdentity()
        yaw_r = np.radians(self.yaw)
        pitch_r = np.radians(self.pitch)
        cam_x = self.target[0] + self.distance * np.sin(yaw_r) * np.cos(pitch_r)
        cam_y = self.target[1] - self.distance * np.cos(yaw_r) * np.cos(pitch_r)
        cam_z = self.target[2] + self.distance * np.sin(pitch_r)
        GLU.gluLookAt(
            cam_x, cam_y, cam_z,
            self.target[0], self.target[1], self.target[2],
            0.0, 0.0, 1.0,
        )

    def paintGL(self) -> None:  # noqa: N802
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        if self.head is None:
            return
        self._apply_camera()

        if self.wireframe:
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
        else:
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)

        GL.glDisable(GL.GL_CULL_FACE)
        GL.glDisable(GL.GL_ALPHA_TEST)
        self._draw_mesh(self.head)
        if self.show_eyes and self.eye_parts is not None:
            GL.glEnable(GL.GL_ALPHA_TEST)
            GL.glAlphaFunc(GL.GL_GREATER, 0.35)
            self._draw_eye_parts_split(self.eye_parts)
            GL.glDisable(GL.GL_ALPHA_TEST)
        if self.show_hair and self.hair is not None:
            GL.glEnable(GL.GL_ALPHA_TEST)
            GL.glAlphaFunc(GL.GL_GREATER, 0.45)
            self._draw_mesh(self.hair)
            GL.glDisable(GL.GL_ALPHA_TEST)

        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)

    def _draw_eye_parts_split(self, mesh: _MeshData) -> None:
        if mesh.tex_id and not self.wireframe:
            GL.glEnable(GL.GL_TEXTURE_2D)
            GL.glBindTexture(GL.GL_TEXTURE_2D, mesh.tex_id)
            GL.glColor4f(1.0, 1.0, 1.0, 1.0)
        else:
            GL.glDisable(GL.GL_TEXTURE_2D)
            GL.glColor4f(0.85, 0.75, 0.65, 1.0)

        verts = mesh.verts
        uvs = mesh.uvs
        GL.glBegin(GL.GL_TRIANGLES)
        for (a, b, c), (ua, ub, uc) in zip(mesh.faces_v, mesh.faces_uv):
            for vi, uvi in ((a, ua), (b, ub), (c, uc)):
                off = self.eye_left_offset if verts[vi, 0] >= 0.0 else self.eye_right_offset
                if mesh.tex_id and not self.wireframe:
                    GL.glTexCoord2f(float(uvs[uvi, 0]), float(uvs[uvi, 1]))
                GL.glVertex3f(
                    float(verts[vi, 0] + off[0]),
                    float(verts[vi, 1] + off[1]),
                    float(verts[vi, 2] + off[2]),
                )
        GL.glEnd()

    def _draw_mesh(self, mesh: _MeshData) -> None:
        if mesh.tex_id and not self.wireframe:
            GL.glEnable(GL.GL_TEXTURE_2D)
            GL.glBindTexture(GL.GL_TEXTURE_2D, mesh.tex_id)
            GL.glColor4f(1.0, 1.0, 1.0, 1.0)
        else:
            GL.glDisable(GL.GL_TEXTURE_2D)
            GL.glColor4f(0.75, 0.80, 0.86, 1.0)

        verts = mesh.verts
        uvs = mesh.uvs
        GL.glBegin(GL.GL_TRIANGLES)
        for (a, b, c), (ua, ub, uc) in zip(mesh.faces_v, mesh.faces_uv):
            for vi, uvi in ((a, ua), (b, ub), (c, uc)):
                if mesh.tex_id and not self.wireframe:
                    GL.glTexCoord2f(float(uvs[uvi, 0]), float(uvs[uvi, 1]))
                GL.glVertex3f(float(verts[vi, 0]), float(verts[vi, 1]), float(verts[vi, 2]))
        GL.glEnd()

    def _pick_vertex(self, sx: float, sy: float) -> Optional[tuple[int, float]]:
        if self.head is None:
            return None
        self.makeCurrent()
        self._apply_camera()
        mv = GL.glGetDoublev(GL.GL_MODELVIEW_MATRIX)
        proj = GL.glGetDoublev(GL.GL_PROJECTION_MATRIX)
        vp = GL.glGetIntegerv(GL.GL_VIEWPORT)
        self.doneCurrent()

        gl_y = vp[3] - sy
        verts = self.head.verts
        best_idx = None
        best_score = float("inf")
        best_z = 1.0
        for i in range(len(verts)):
            vx, vy, vz = float(verts[i, 0]), float(verts[i, 1]), float(verts[i, 2])
            px, py, pz = GLU.gluProject(vx, vy, vz, mv, proj, vp)
            if pz < 0.0 or pz > 1.0:
                continue
            d2 = (px - sx) ** 2 + (py - gl_y) ** 2
            if d2 < 24.0 ** 2 and (d2 + pz * 12.0) < best_score:
                best_score = d2 + pz * 12.0
                best_idx = i
                best_z = pz
        if best_idx is None:
            return None
        return best_idx, best_z

    def _screen_to_world(self, sx: float, sy: float, win_z: float) -> np.ndarray:
        self.makeCurrent()
        self._apply_camera()
        mv = GL.glGetDoublev(GL.GL_MODELVIEW_MATRIX)
        proj = GL.glGetDoublev(GL.GL_PROJECTION_MATRIX)
        vp = GL.glGetIntegerv(GL.GL_VIEWPORT)
        self.doneCurrent()
        wx, wy, wz = GLU.gluUnProject(sx, vp[3] - sy, win_z, mv, proj, vp)
        return np.array([wx, wy, wz], dtype=np.float32)

    def _apply_smooth_at(self, center: np.ndarray) -> None:
        if self.head is None:
            return
        v = self.head.verts
        r = self.brush_radius
        centers = [center]
        if self.x_symmetry:
            centers.append(np.array([-center[0], center[1], center[2]], dtype=np.float32))
        new_v = v.copy()
        for c in centers:
            dists = np.linalg.norm(v - c[None, :], axis=1)
            mask = dists < r
            if not np.any(mask):
                continue
            for idx in np.where(mask)[0]:
                nbs = self.head.adj[int(idx)]
                if not nbs:
                    continue
                t = float(dists[idx] / r)
                w = 0.5 * (1.0 + np.cos(np.pi * t)) * 0.35
                avg = v[nbs].mean(axis=0)
                new_v[idx] = v[idx] * (1.0 - w) + avg * w
        self.head.verts = new_v
        self._dirty = True

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self._last_pos = event.position()
        if event.button() == Qt.LeftButton and self.mode in ("grab", "smooth") and self.head is not None:
            picked = self._pick_vertex(event.position().x(), event.position().y())
            if picked is not None:
                # Snapshot state for Undo BEFORE modifying vertices
                self.before_edit.emit()
                idx, wz = picked
                self._active_vert = idx
                self._grab_depth = wz
                self._grab_anchor = self._screen_to_world(event.position().x(), event.position().y(), wz)
                self._grab_snapshot = self.head.verts.copy()
                if self.mode == "smooth":
                    self._apply_smooth_at(self.head.verts[idx])
                    self.update()
                self.status_changed.emit(f"Aktif vertex: #{idx} ({self.mode})")

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._last_pos is None:
            return
        pos = event.position()
        dx = pos.x() - self._last_pos.x()
        dy = pos.y() - self._last_pos.y()
        self._last_pos = pos

        if self.mode == "grab" and self._active_vert is not None and self._grab_snapshot is not None and self.head is not None:
            cur_w = self._screen_to_world(pos.x(), pos.y(), self._grab_depth)
            delta = cur_w - self._grab_anchor
            r = self.brush_radius
            base_v = self._grab_snapshot
            center = base_v[self._active_vert]
            dists = np.linalg.norm(base_v - center[None, :], axis=1)
            w = np.zeros(len(base_v), dtype=np.float32)
            inside = dists < r
            w[inside] = 0.5 * (1.0 + np.cos(np.pi * dists[inside] / r))
            new_v = base_v + w[:, None] * delta[None, :]
            if self.x_symmetry:
                m_center = np.array([-center[0], center[1], center[2]], dtype=np.float32)
                m_delta = np.array([-delta[0], delta[1], delta[2]], dtype=np.float32)
                mdists = np.linalg.norm(base_v - m_center[None, :], axis=1)
                mw = np.zeros(len(base_v), dtype=np.float32)
                minside = mdists < r
                mw[minside] = 0.5 * (1.0 + np.cos(np.pi * mdists[minside] / r))
                new_v += mw[:, None] * m_delta[None, :]
            self.head.verts = new_v
            self._dirty = True
            self.update()
            return

        if self.mode == "smooth" and self._active_vert is not None and self.head is not None:
            picked = self._pick_vertex(pos.x(), pos.y())
            if picked is not None:
                self._apply_smooth_at(self.head.verts[picked[0]])
                self.update()
            return

        if event.buttons() & Qt.RightButton:
            pan = self.distance * 0.0018
            self.target[0] -= dx * pan
            self.target[2] += dy * pan
        else:
            self.yaw += dx * 0.5
            self.pitch = float(np.clip(self.pitch + dy * 0.5, -80.0, 80.0))
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._active_vert = None
        self._grab_anchor = None
        self._grab_snapshot = None

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y() / 120.0
        self.distance = float(np.clip(self.distance * (0.9 ** delta), 0.12, 2.5))
        self.update()


class Preview3DEditorWidget(QWidget):
    save_edits_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._undo_stack: list[tuple[np.ndarray, list[float], list[float]]] = []
        self._redo_stack: list[tuple[np.ndarray, list[float], list[float]]] = []
        self._max_history = 40
        self._eye_left = [0.0, 0.0, 0.0]
        self._eye_right = [0.0, 0.0, 0.0]
        self._eye_target = "both"  # "left", "right", "both"

        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)

        self.viewport = _FaceGLViewport()
        self.viewport.before_edit.connect(self._push_undo)
        root.addWidget(self.viewport, 1)

        # Toolbar: Mode + Symmetry (DEFAULT OFF!) + Wireframe
        tools_row = QHBoxLayout()
        self.mode_group = QButtonGroup(self)
        self.rb_orbit = QRadioButton("Döndür (Orbit)")
        self.rb_grab = QRadioButton("Grab (Çekme)")
        self.rb_smooth = QRadioButton("Smooth (Yumuşat)")
        self.rb_orbit.setChecked(True)
        for rb in (self.rb_orbit, self.rb_grab, self.rb_smooth):
            self.mode_group.addButton(rb)
            tools_row.addWidget(rb)
        self.rb_orbit.toggled.connect(lambda on: on and self._set_mode("orbit"))
        self.rb_grab.toggled.connect(lambda on: on and self._set_mode("grab"))
        self.rb_smooth.toggled.connect(lambda on: on and self._set_mode("smooth"))

        self.chk_sym = QCheckBox("X-Simetri")
        self.chk_sym.setChecked(False)  # Default OFF!
        self.chk_sym.toggled.connect(lambda v: setattr(self.viewport, "x_symmetry", v))
        tools_row.addWidget(self.chk_sym)

        self.chk_wire = QCheckBox("Wireframe")
        self.chk_wire.toggled.connect(self._on_wire_toggled)
        tools_row.addWidget(self.chk_wire)
        root.addLayout(tools_row)

        # Brush Radius & Independent Eye Fine-Tune Sliders
        sliders_box = QGroupBox("Fırça & Bağımsız Göz Konum Ayarları (mesh_id_face_0 + face_diff.bin)")
        form = QFormLayout(sliders_box)

        self.radius_slider = QSlider(Qt.Horizontal)
        self.radius_slider.setRange(8, 80)
        self.radius_slider.setValue(28)
        self.radius_slider.valueChanged.connect(lambda v: setattr(self.viewport, "brush_radius", v * 0.001))
        form.addRow("Fırça Yarıçapı (mm):", self.radius_slider)

        eye_sel_row = QHBoxLayout()
        self.eye_target_group = QButtonGroup(self)
        self.rb_eye_left = QRadioButton("Sol Göz")
        self.rb_eye_right = QRadioButton("Sağ Göz")
        self.rb_eye_both = QRadioButton("İkisi Birden")
        self.rb_eye_both.setChecked(True)
        for rb in (self.rb_eye_left, self.rb_eye_right, self.rb_eye_both):
            self.eye_target_group.addButton(rb)
            eye_sel_row.addWidget(rb)
        self.rb_eye_left.toggled.connect(lambda on: on and self._select_eye_target("left"))
        self.rb_eye_right.toggled.connect(lambda on: on and self._select_eye_target("right"))
        self.rb_eye_both.toggled.connect(lambda on: on and self._select_eye_target("both"))
        form.addRow("Hedef Göz:", eye_sel_row)

        self.eye_x = self._make_eye_slider(-100, 100)
        self.eye_y = self._make_eye_slider(-100, 100)
        self.eye_z = self._make_eye_slider(-100, 100)
        form.addRow("Göz X (Yatay):", self.eye_x)
        form.addRow("Göz Y (Derinlik):", self.eye_y)
        form.addRow("Göz Z (Yükseklik):", self.eye_z)

        hs_row = QHBoxLayout()
        self.head_scale_slider = QSlider(Qt.Horizontal)
        self.head_scale_slider.setRange(90, 115)
        self.head_scale_slider.setValue(100)
        self.head_scale_lbl = QLabel("100%")
        self.head_scale_lbl.setFixedWidth(42)
        self.head_scale_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.head_scale_slider.valueChanged.connect(lambda v: self.head_scale_lbl.setText(f"{v}%"))
        hs_row.addWidget(self.head_scale_slider, 1)
        hs_row.addWidget(self.head_scale_lbl)
        form.addRow("Kafa Ölçeği (%90–115):", hs_row)
        root.addWidget(sliders_box)

        # Bottom Actions: Undo / Redo / Reset / Save
        btn_row = QHBoxLayout()
        self.status_label = QLabel("3D önizleme için önce bir yüz üretin.")
        btn_row.addWidget(self.status_label, 1)

        self.undo_btn = QPushButton("Geri Al (Ctrl+Z)")
        self.undo_btn.setEnabled(False)
        self.undo_btn.clicked.connect(self.undo)
        btn_row.addWidget(self.undo_btn)

        self.redo_btn = QPushButton("Yinele (Ctrl+Y)")
        self.redo_btn.setEnabled(False)
        self.redo_btn.clicked.connect(self.redo)
        btn_row.addWidget(self.redo_btn)

        self.reset_btn = QPushButton("Sıfırla")
        self.reset_btn.clicked.connect(self._on_reset)
        btn_row.addWidget(self.reset_btn)

        self.save_btn = QPushButton("Düzenlemeyi Kaydet & FPK Paketle")
        self.save_btn.setEnabled(False)
        self.save_btn.setStyleSheet("QPushButton { background: #16a34a; color: white; font-weight: bold; padding: 6px 12px; border-radius: 5px; }")
        self.save_btn.clicked.connect(self.save_edits_requested.emit)
        btn_row.addWidget(self.save_btn)
        root.addLayout(btn_row)

        # Keyboard shortcuts for Undo / Redo
        sc_undo = QShortcut(QKeySequence("Ctrl+Z"), self)
        sc_undo.setContext(Qt.WidgetWithChildrenShortcut)
        sc_undo.activated.connect(self.undo)
        sc_redo = QShortcut(QKeySequence("Ctrl+Y"), self)
        sc_redo.setContext(Qt.WidgetWithChildrenShortcut)
        sc_redo.activated.connect(self.redo)

        self.viewport.status_changed.connect(self.status_label.setText)

    def _make_eye_slider(self, mn: int, mx: int) -> QSlider:
        s = QSlider(Qt.Horizontal)
        s.setRange(mn, mx)
        s.setValue(0)
        s.sliderPressed.connect(self._push_undo)
        s.valueChanged.connect(self._on_eye_slider_changed)
        return s

    def _snapshot(self) -> Optional[tuple[np.ndarray, list[float], list[float]]]:
        if self.viewport.head is None:
            return None
        return (self.viewport.head.verts.copy(), list(self._eye_left), list(self._eye_right))

    def _restore(self, state: tuple[np.ndarray, list[float], list[float]]) -> None:
        verts, el, er = state
        if self.viewport.head is not None:
            self.viewport.head.verts = verts.copy()
        self._eye_left = list(el)
        self._eye_right = list(er)
        self._sync_eye_sliders()
        self.viewport.set_eye_offsets(tuple(self._eye_left), tuple(self._eye_right))

    def _push_undo(self) -> None:
        snap = self._snapshot()
        if snap is None:
            return
        self._undo_stack.append(snap)
        if len(self._undo_stack) > self._max_history:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._update_history_buttons()

    def _update_history_buttons(self) -> None:
        self.undo_btn.setEnabled(bool(self._undo_stack))
        self.redo_btn.setEnabled(bool(self._redo_stack))

    def undo(self) -> None:
        if not self._undo_stack:
            return
        cur = self._snapshot()
        if cur is not None:
            self._redo_stack.append(cur)
        self._restore(self._undo_stack.pop())
        self._update_history_buttons()
        self.status_label.setText(f"Geri alındı (kalan: {len(self._undo_stack)})")

    def redo(self) -> None:
        if not self._redo_stack:
            return
        cur = self._snapshot()
        if cur is not None:
            self._undo_stack.append(cur)
        self._restore(self._redo_stack.pop())
        self._update_history_buttons()
        self.status_label.setText(f"Yinelendi (kalan: {len(self._redo_stack)})")

    def _select_eye_target(self, target: str) -> None:
        self._eye_target = target
        self._sync_eye_sliders()

    def _sync_eye_sliders(self) -> None:
        src = self._eye_left if self._eye_target == "left" else (
            self._eye_right if self._eye_target == "right" else [
                0.5 * (self._eye_left[i] + self._eye_right[i]) for i in range(3)
            ]
        )
        for sl, val in ((self.eye_x, src[0]), (self.eye_y, src[1]), (self.eye_z, src[2])):
            sl.blockSignals(True)
            sl.setValue(int(round(val / 0.00015)))
            sl.blockSignals(False)

    def _set_mode(self, mode: str) -> None:
        self.viewport.mode = mode
        self.status_label.setText(f"Mod: {mode.upper()} | Sol tık: işlem, Sağ tık: kaydır, Tekerlek: zoom")

    def _on_wire_toggled(self, v: bool) -> None:
        self.viewport.wireframe = v
        self.viewport.update()

    def _on_eye_slider_changed(self) -> None:
        vals = [
            self.eye_x.value() * 0.00015,
            self.eye_y.value() * 0.00015,
            self.eye_z.value() * 0.00015,
        ]
        if self._eye_target == "left":
            self._eye_left = vals
        elif self._eye_target == "right":
            self._eye_right = vals
        else:
            self._eye_left = list(vals)
            self._eye_right = list(vals)
        self.viewport.set_eye_offsets(tuple(self._eye_left), tuple(self._eye_right))

    def _on_reset(self) -> None:
        self._push_undo()
        self.viewport.reset_edits()
        self._eye_left = [0.0, 0.0, 0.0]
        self._eye_right = [0.0, 0.0, 0.0]
        self._sync_eye_sliders()
        self.viewport.set_eye_offsets((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self.status_label.setText("Düzenlemeler sıfırlandı (Ctrl+Z ile geri alabilirsin).")

    def get_eye_offsets(self) -> tuple[list[float], list[float]]:
        return list(self._eye_left), list(self._eye_right)

    def get_head_scale(self) -> float:
        return self.head_scale_slider.value() / 100.0

    def set_head_scale(self, scale: float) -> None:
        pct = int(round(max(0.90, min(1.15, float(scale))) * 100.0))
        self.head_scale_slider.setValue(pct)

    def load_job(
        self,
        job_dir: Path,
        eye_left_offset: list[float] | None = None,
        eye_right_offset: list[float] | None = None,
    ) -> None:
        preview_dir = job_dir / "preview_3d"
        if not (preview_dir / "preview_head.obj").exists():
            self.status_label.setText("preview_head.obj bulunamadı (önce yüz üretin).")
            return
        face_tex = job_dir / "_preview_final_rgb.png"
        if not face_tex.exists():
            face_tex = job_dir / "base_textures_png" / "face_bsm_alp.png"
        hair_tex = job_dir / "hair_override_png" / "hair_parts_bsm_alp.png"
        if not hair_tex.exists():
            hair_tex = job_dir / "base_textures_png" / "hair_parts_bsm_alp.png"
        eye_tex = job_dir / "base_textures_png" / "eye_occlusion_alp.png"
        self._eye_left = list(eye_left_offset) if eye_left_offset and len(eye_left_offset) == 3 else [0.0, 0.0, 0.0]
        self._eye_right = list(eye_right_offset) if eye_right_offset and len(eye_right_offset) == 3 else [0.0, 0.0, 0.0]
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._update_history_buttons()
        self._sync_eye_sliders()

        self.viewport.load_job_meshes(
            preview_dir, face_tex, hair_tex, eye_tex,
            tuple(self._eye_left), tuple(self._eye_right),
        )
        self.save_btn.setEnabled(True)
        self.status_label.setText(f"Yüklendi: {len(self.viewport.head.verts) if self.viewport.head else 0} vertex")

    def export_edited_vertices_to_json(self, fitted_json_path: Path) -> bool:
        if self.viewport.head is None or not fitted_json_path.exists():
            return False
        data = json.loads(fitted_json_path.read_text(encoding="utf-8"))
        if len(data.get("vertices", [])) != len(self.viewport.head.verts):
            raise RuntimeError("Vertex count mismatch while saving 3D Mini Editor edits!")
        data["vertices"] = self.viewport.head.verts.astype(float).tolist()
        fitted_json_path.write_text(json.dumps(data), encoding="utf-8")
        return True
