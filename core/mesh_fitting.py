from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import scipy.io as sio
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

DEFAULT_BFM_MAT = (
    Path(__file__).resolve().parent.parent
    / "third_party" / "HRN" / "assets" / "3dmm_assets" / "BFM" / "BFM_model_front.mat"
)


def load_obj_vertices(obj_path: Path) -> np.ndarray:
    """Read vertex positions (N, 3) from a Wavefront .obj file."""
    verts = []
    with obj_path.open("r", encoding="utf-8", errors="replace") as fp:
        for line in fp:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if not verts:
        raise ValueError(f"No vertices found in OBJ: {obj_path}")
    return np.asarray(verts, dtype=np.float64)


def load_bfm_68_keypoints(bfm_mat_path: Path = DEFAULT_BFM_MAT) -> np.ndarray:
    """Load HRN's exact 68 BFM landmark vertex indices (converted 1-based -> 0-based)."""
    if not bfm_mat_path.exists():
        raise FileNotFoundError(f"BFM_model_front.mat not found: {bfm_mat_path}")
    mat = sio.loadmat(str(bfm_mat_path))
    if "keypoints" not in mat:
        raise KeyError("BFM_model_front.mat missing 'keypoints' array")
    return np.squeeze(mat["keypoints"]).astype(np.int64) - 1


def _umeyama_similarity(
    src: np.ndarray,
    dst: np.ndarray,
    weights: np.ndarray | None = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute (optionally weighted) similarity transform (scale, R, t) mapping src -> dst."""
    if weights is None:
        w = np.ones(len(src), dtype=np.float64) / max(len(src), 1)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / max(float(w.sum()), 1e-12)
    mu_src = np.sum(src * w[:, None], axis=0)
    mu_dst = np.sum(dst * w[:, None], axis=0)
    x = src - mu_src
    y = dst - mu_dst
    var_x = float(np.sum(w * np.sum(x ** 2, axis=1)))
    cov = (y * w[:, None]).T @ x
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1.0
    r = u @ np.diag(d) @ vt
    scale = float(np.sum(s * d) / max(var_x, 1e-12))
    t = mu_dst - scale * (r @ mu_src)
    return scale, r, t


def _hrn_to_blender_axes(hrn_verts: np.ndarray) -> np.ndarray:
    """Rotate HRN/BFM (+Y up, +Z front) into Blender PES (+Z up, -Y front)."""
    r_axis = np.array([
        [1.0,  0.0,  0.0],
        [0.0,  0.0, -1.0],
        [0.0,  1.0,  0.0],
    ], dtype=np.float64)
    return hrn_verts @ r_axis.T


def _barycentric_2d(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> Tuple[float, float, float]:
    v0 = b - a
    v1 = c - a
    v2 = p - a
    den = v0[0] * v1[1] - v1[0] * v0[1]
    if abs(den) < 1e-12:
        return (-1.0, -1.0, -1.0)
    v = (v2[0] * v1[1] - v1[0] * v2[1]) / den
    w = (v0[0] * v2[1] - v2[0] * v0[1]) / den
    u = 1.0 - v - w
    return (u, v, w)


def map_ortho_landmarks_to_3d(
    pixels_xy: np.ndarray,
    image_size: tuple[int, int],
    pes_verts: np.ndarray,
    ortho_front: dict,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Map 68 2D pixel landmarks from Blender's clean orthographic front render
    straight onto exact 3D coordinates on the PES mesh via vectorized Möller-Trumbore
    raycasting along +Y (smallest Y = front-most surface hit).
    """
    w, h = float(image_size[0]), float(image_size[1])
    x_min, x_max = float(ortho_front["x_min"]), float(ortho_front["x_max"])
    z_min, z_max = float(ortho_front["z_min"]), float(ortho_front["z_max"])
    tris_v = np.asarray(ortho_front["tris_v"], dtype=np.int64)

    v0 = pes_verts[tris_v[:, 0]]
    v1 = pes_verts[tris_v[:, 1]]
    v2 = pes_verts[tris_v[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    # Ray direction D = (0, +1, 0): D x e2 = (e2.z, 0, -e2.x)
    pvec = np.stack([e2[:, 2], np.zeros(len(e2)), -e2[:, 0]], axis=1)
    det = e1[:, 0] * pvec[:, 0] + e1[:, 2] * pvec[:, 2]
    valid_tri = np.abs(det) > 1e-10
    inv_det = np.zeros_like(det)
    inv_det[valid_tri] = 1.0 / det[valid_tri]

    # Front-facing fallback tree in (X, Z) for silhouette jaw landmarks that graze outside tris
    y_med = float(np.median(pes_verts[:, 1]))
    front_mask = pes_verts[:, 1] <= y_med + 0.02
    front_verts = pes_verts[front_mask] if front_mask.any() else pes_verts
    xz_tree = cKDTree(front_verts[:, [0, 2]])

    pts_3d = []
    valid_idx = []
    eps = -1e-3

    for idx, (px, py) in enumerate(pixels_xy):
        wx = x_min + (float(px) / w) * (x_max - x_min)
        wz = z_max - (float(py) / h) * (z_max - z_min)
        # T = O - v0 where O = (wx, -10.0, wz)
        tx = wx - v0[:, 0]
        ty = -10.0 - v0[:, 1]
        tz = wz - v0[:, 2]

        u = (tx * pvec[:, 0] + tz * pvec[:, 2]) * inv_det
        qvec_x = ty * e1[:, 2] - tz * e1[:, 1]
        qvec_y = tz * e1[:, 0] - tx * e1[:, 2]
        qvec_z = tx * e1[:, 1] - ty * e1[:, 0]
        # v = D . Q * inv_det = qvec_y * inv_det
        v = qvec_y * inv_det

        hit = valid_tri & (u >= eps) & (v >= eps) & (u + v <= 1.0 - eps)
        if hit.any():
            # t = e2 . Q * inv_det
            t_vals = (e2[hit, 0] * qvec_x[hit] + e2[hit, 1] * qvec_y[hit] + e2[hit, 2] * qvec_z[hit]) * inv_det[hit]
            pos = t_vals > 0.0
            if pos.any():
                y_hit = -10.0 + float(t_vals[pos].min())
                pts_3d.append([wx, y_hit, wz])
                valid_idx.append(idx)
                continue

        # Fallback: nearest front-facing vertex in (X, Z)
        _, ni = xz_tree.query([wx, wz], k=1)
        pts_3d.append([wx, float(front_verts[ni, 1]), wz])
        valid_idx.append(idx)

    return np.asarray(pts_3d, dtype=np.float64), np.asarray(valid_idx, dtype=np.int64)


def map_uv_landmarks_to_3d(
    uv_landmarks: np.ndarray,
    pes_verts: np.ndarray,
    uv_tris: list[dict],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Map 2D UV landmarks (68, 2) onto exact 3D coordinates on the PES base mesh
    via barycentric triangle interpolation.
    Returns (pts_3d [K, 3], valid_indices [K]).
    """
    if not uv_tris:
        raise ValueError("pes_base_export.json has no 'uv_tris' for UV->3D landmark mapping.")

    tri_v = np.asarray([t["v"] for t in uv_tris], dtype=np.int64)
    tri_uv = np.asarray([t["uv"] for t in uv_tris], dtype=np.float64)  # (T, 3, 2)
    tri_centroids = tri_uv.mean(axis=1)
    centroid_tree = cKDTree(tri_centroids)

    pts_3d = []
    valid_idx = []
    eps = -1e-3

    for idx, uv in enumerate(uv_landmarks):
        _, cand_ids = centroid_tree.query(uv, k=min(24, len(tri_uv)))
        found = None
        best_dist = float("inf")
        best_pt = None

        for ti in np.atleast_1d(cand_ids):
            a, b, c = tri_uv[ti]
            bu, bv, bw = _barycentric_2d(uv, a, b, c)
            p3 = (
                bu * pes_verts[tri_v[ti, 0]]
                + bv * pes_verts[tri_v[ti, 1]]
                + bw * pes_verts[tri_v[ti, 2]]
            )
            if bu >= eps and bv >= eps and bw >= eps:
                found = p3
                break
            d = float(np.linalg.norm(uv - tri_centroids[ti]))
            if d < best_dist:
                best_dist = d
                cu, cv, cw = np.clip([bu, bv, bw], 0.0, 1.0)
                s = cu + cv + cw
                if s > 1e-8:
                    cu, cv, cw = cu / s, cv / s, cw / s
                    best_pt = (
                        cu * pes_verts[tri_v[ti, 0]]
                        + cv * pes_verts[tri_v[ti, 1]]
                        + cw * pes_verts[tri_v[ti, 2]]
                    )

        pt = found if found is not None else best_pt
        if pt is not None:
            pts_3d.append(pt)
            valid_idx.append(idx)

    return np.asarray(pts_3d, dtype=np.float64), np.asarray(valid_idx, dtype=np.int64)


def _build_tps_weight_mask(
    pes_verts: np.ndarray,
    boundary_verts: set[int],
) -> np.ndarray:
    """
    Smooth TPS deformation mask in [0, 1]:
    - 1.0 on front face (nose, eyes, cheeks, lips, jaw front)
    - Smoothly fades to 0.0 at neck, ears, scalp, and back of head
    """
    x, y, z = pes_verts[:, 0], pes_verts[:, 1], pes_verts[:, 2]
    z_min, z_max = float(z.min()), float(z.max())
    z_span = max(z_max - z_min, 1e-6)
    x_abs = np.abs(x)
    x_max = max(float(x_abs.max()), 1e-6)
    y_min, y_max = float(y.min()), float(y.max())
    y_span = max(y_max - y_min, 1e-6)

    z_norm = (z - z_min) / z_span
    w_neck = np.clip((z_norm - 0.18) / 0.14, 0.0, 1.0)
    w_top = np.clip((0.95 - z_norm) / 0.14, 0.0, 1.0)
    w_z = w_neck * w_top
    w_z = w_z * w_z * (3.0 - 2.0 * w_z)

    w_x = np.clip((0.78 * x_max - x_abs) / (0.24 * x_max), 0.0, 1.0)
    w_x = w_x * w_x * (3.0 - 2.0 * w_x)

    y_norm = (y - y_min) / y_span
    w_y = np.clip((0.56 - y_norm) / 0.22, 0.0, 1.0)
    w_y = w_y * w_y * (3.0 - 2.0 * w_y)

    weights = w_z * w_x * w_y
    # Pin ONLY bottom neck seam boundary vertices so the head stays welded to the body,
    # while letting eye-socket and mouth-opening loops translate cleanly WITH the TPS field
    # (prevents eye sockets from staying low and causing a double-eye vertical shift!).
    neck_cut = z_min + 0.20 * z_span
    for bi in boundary_verts:
        if 0 <= bi < len(weights) and z[bi] < neck_cut:
            weights[bi] = 0.0
    return weights


def _build_detail_projection_mask(
    pes_verts: np.ndarray,
    pes_lm_3d: np.ndarray,
    valid_lm_idx: np.ndarray,
    boundary_verts: set[int],
    base_tps_weights: np.ndarray,
) -> np.ndarray:
    """
    Mask for closest-point detail projection:
    - Strictly 0.0 on/near ALL open boundary vertices (neck, eye sockets, mouth opening)
    - Strictly 0.0 inside/around eyes (landmarks 36-47) and mouth/lips (landmarks 48-67)
      so ONLY smooth TPS flow moves eyelids and lips (zero tearing or opening!).
    - Smoothly active only on closed regions: cheeks, forehead, nose bridge, chin.
    """
    w = base_tps_weights.copy()
    z_span = max(float(pes_verts[:, 2].max() - pes_verts[:, 2].min()), 1e-6)

    # Zero out around open boundary vertices (neck seam, eye/mouth openings)
    if boundary_verts:
        b_pts = pes_verts[sorted(i for i in boundary_verts if 0 <= i < len(pes_verts))]
        if len(b_pts) > 0:
            b_dists, _ = cKDTree(b_pts).query(pes_verts, k=1)
            r_b = z_span * 0.055
            w_b = np.clip((b_dists - r_b * 0.5) / (r_b * 0.7), 0.0, 1.0)
            w *= w_b * w_b * (3.0 - 2.0 * w_b)

    # Zero out nearest-neighbor projection around eye sockets (36-47) & mouth/lips (48-67)
    protected_pts = [
        pt for pt, lidx in zip(pes_lm_3d, valid_lm_idx)
        if 36 <= int(lidx) <= 67
    ]
    if protected_pts:
        p_dists, _ = cKDTree(np.asarray(protected_pts)).query(pes_verts, k=1)
        r_protect = z_span * 0.075
        w_p = np.clip((p_dists - r_protect * 0.6) / (r_protect * 0.8), 0.0, 1.0)
        w *= w_p * w_p * (3.0 - 2.0 * w_p)

    return w


def _laplacian_smooth_displacements(
    displacements: np.ndarray,
    edges: list[tuple[int, int]],
    weights: np.ndarray,
    iters: int = 3,
    alpha: float = 0.30,
) -> np.ndarray:
    n = len(displacements)
    adj: list[list[int]] = [[] for _ in range(n)]
    for a, b in edges:
        if 0 <= a < n and 0 <= b < n:
            adj[a].append(b)
            adj[b].append(a)

    disp = displacements.copy()
    for _ in range(iters):
        new_disp = disp.copy()
        for i in range(n):
            if weights[i] <= 1e-5 or not adj[i]:
                continue
            avg = disp[adj[i]].mean(axis=0)
            new_disp[i] = (1.0 - alpha) * disp[i] + alpha * avg
        disp = new_disp
    return disp


def fit_pes_face_to_hrn(
    pes_base_export_json: Path,
    hrn_obj_path: Path,
    output_fitted_json: Path,
    pes_landmarks_2d_json: Path | None = None,
    bfm_mat_path: Path = DEFAULT_BFM_MAT,
    max_displacement_ratio: float = 0.22,
    smooth_iters: int = 2,
    geometry_strength: float = 0.85,
) -> dict:
    """
    Exact 68-point BFM <-> PES UV->3D landmark-driven fitting:
      1) HRN 68 3D landmarks come directly from BFM_model_front.mat 'keypoints'.
      2) PES 68 3D landmarks come from mapping detected 2D UV landmarks onto PES triangles.
      3) Umeyama similarity alignment locks HRN squarely onto PES 68 landmarks.
      4) Regularized Thin-Plate Spline (TPS) warps PES face cleanly to HRN 68 landmarks.
      5) Gentle closest-point detail projection runs ONLY on closed regions (never eyes/mouth!).
    """
    base_data = json.loads(pes_base_export_json.read_text(encoding="utf-8"))
    pes_verts = np.asarray(base_data["vertices"], dtype=np.float64)
    edges = [tuple(e) for e in base_data.get("edges", [])]
    boundary = set(int(i) for i in base_data.get("boundary_vertices", []))
    uv_tris = base_data.get("uv_tris", [])

    if pes_landmarks_2d_json is None:
        pes_landmarks_2d_json = pes_base_export_json.with_name("pes_landmarks_2d.json")
    if not pes_landmarks_2d_json.exists():
        raise FileNotFoundError(f"PES 68 UV landmarks file not found: {pes_landmarks_2d_json}")

    lm2d_data = json.loads(pes_landmarks_2d_json.read_text(encoding="utf-8"))
    ortho_front = base_data.get("ortho_front")
    use_ortho = (
        ortho_front is not None
        and "pixels_xy" in lm2d_data
        and "image_size" in lm2d_data
        and list(lm2d_data["image_size"])[0] == int(ortho_front["size"])
        and lm2d_data.get("source", "ortho") != "uv"
    )

    if use_ortho:
        px_lm = np.asarray(lm2d_data["pixels_xy"], dtype=np.float64)
        img_sz = (int(lm2d_data["image_size"][0]), int(lm2d_data["image_size"][1]))
        uv_lm = np.empty_like(px_lm)
        uv_lm[:, 0] = px_lm[:, 0] / float(img_sz[0])
        uv_lm[:, 1] = 1.0 - (px_lm[:, 1] / float(img_sz[1]))
    else:
        uv_lm = np.asarray(lm2d_data["uv_coords"], dtype=np.float64)

    # Validate 2D landmark symmetry & sanity (prevents skewed detections from twisting TPS!)
    def _validate_uv_landmarks(uvs: np.ndarray) -> tuple[bool, str]:
        if uvs.shape != (68, 2):
            return False, f"unexpected shape {uvs.shape}"
        r_eye = uvs[36:42].mean(axis=0)
        l_eye = uvs[42:48].mean(axis=0)
        nose_tip = uvs[30]
        mouth = uvs[48:68].mean(axis=0)
        eye_dy = abs(float(l_eye[1] - r_eye[1]))
        eye_dx = float(l_eye[0] - r_eye[0])
        if eye_dx < 0.10 or eye_dx > 0.42:
            return False, f"invalid eye span (dx={eye_dx:.3f})"
        if eye_dy > 0.04:
            return False, f"tilted eyes (dy={eye_dy:.3f})"
        if not (0.40 <= float(nose_tip[0]) <= 0.60):
            return False, f"off-center nose X={nose_tip[0]:.3f}"
        if not (0.40 <= float(mouth[0]) <= 0.60):
            return False, f"off-center mouth X={mouth[0]:.3f}"
        if float(mouth[1]) >= float(nose_tip[1]) or float(nose_tip[1]) >= float(min(r_eye[1], l_eye[1])):
            return False, "vertical landmark order violated"
        mid_eyes = 0.5 * (float(r_eye[0]) + float(l_eye[0]))
        if abs(mid_eyes - 0.50) > 0.07:
            return False, f"asymmetric eyes mid X={mid_eyes:.3f}"
        return True, "OK"

    lm_ok, lm_reason = _validate_uv_landmarks(uv_lm)
    if not lm_ok:
        print(f"[LM_GUARD] Warning: 2D landmarks rejected ({lm_reason}); using exact 3D skf_eyelid_* alignment (TPS skipped)!")

    if use_ortho:
        print("[ORTHO_LM] Mapping 68 ortho-front-render landmarks directly to 3D via raycast...")
        pes_lm_3d, valid_idx = map_ortho_landmarks_to_3d(px_lm, img_sz, pes_verts, ortho_front)
    else:
        # Exact 68 PES 3D landmarks via barycentric UV->3D mapping
        pes_lm_3d, valid_idx = map_uv_landmarks_to_3d(uv_lm, pes_verts, uv_tris)
    if len(pes_lm_3d) < 40:
        raise RuntimeError(f"Too few valid PES 3D landmarks mapped: {len(pes_lm_3d)}")

    # Use EXACT 3D eye centers from PES eyelid vertex groups (skf_eyelid_t/b_l/r)!
    eyelid_centers_3d = base_data.get("eyelid_centers_3d", {})
    idx_to_k = {int(li): k for k, li in enumerate(valid_idx)}
    for side_key, lm_range in (("eyeR", range(36, 42)), ("eyeL", range(42, 48))):
        vg_center = eyelid_centers_3d.get(side_key)
        ks = [idx_to_k[i] for i in lm_range if i in idx_to_k]
        if vg_center is not None and ks:
            cur_center = pes_lm_3d[ks].mean(axis=0)
            shift = np.asarray(vg_center, dtype=np.float64) - cur_center
            shift_mag = float(np.linalg.norm(shift))
            if lm_ok and shift_mag > 0.015:
                lm_ok = False
                lm_reason = f"{side_key} UV->3D shift too large ({shift_mag:.4f}m)"
                print(f"[LM_GUARD] Warning: 2D UV landmarks rejected ({lm_reason}); using exact 3D skf_eyelid_* alignment (TPS skipped)!")
            pes_lm_3d[ks] += shift
            print(f"[eyelid_vg] Locked {side_key} to skf_eyelid_* 3D center (shift={shift_mag:.5f}m)")

    # Exact 68 HRN 3D landmarks from BFM_model_front.mat keypoints
    hrn_raw = _hrn_to_blender_axes(load_obj_vertices(hrn_obj_path))
    bfm_kp = load_bfm_68_keypoints(bfm_mat_path)
    if hrn_raw.shape[0] <= int(bfm_kp.max()):
        raise RuntimeError(
            f"HRN OBJ vertex count ({hrn_raw.shape[0]}) smaller than max BFM keypoint ({bfm_kp.max()}). "
            "Use the BFM-topology hrn_mid_mesh.obj!"
        )
    hrn_lm_3d = hrn_raw[bfm_kp[valid_idx]]

    # Weighted 68-point Umeyama alignment: give EYES (36-47) 4x weight so HRN irises lock
    # onto the exact same vertical height as PES's 3D eye sockets!
    lm_w = np.ones(len(valid_idx), dtype=np.float64)
    for k, lidx in enumerate(valid_idx):
        li = int(lidx)
        if 36 <= li <= 47:
            lm_w[k] = 4.0
        elif 27 <= li <= 35 or 48 <= li <= 67:
            lm_w[k] = 1.6
    # When 2D UV landmarks failed symmetry guard, align strictly using the exact 3D eye centers
    if not lm_ok and "eyeL" in eyelid_centers_3d and "eyeR" in eyelid_centers_3d:
        r_ks = [idx_to_k[i] for i in range(36, 42) if i in idx_to_k]
        l_ks = [idx_to_k[i] for i in range(42, 48) if i in idx_to_k]
        src_pts = np.vstack([hrn_lm_3d[r_ks].mean(axis=0), hrn_lm_3d[l_ks].mean(axis=0)])
        dst_pts = np.vstack([eyelid_centers_3d["eyeR"], eyelid_centers_3d["eyeL"]])
        s_eye = float(np.linalg.norm(dst_pts[1] - dst_pts[0]) / max(np.linalg.norm(src_pts[1] - src_pts[0]), 1e-6))
        t_eye = dst_pts.mean(axis=0) - s_eye * src_pts.mean(axis=0)
        hrn_aligned = hrn_raw * s_eye + t_eye
        hrn_lm_aligned = hrn_lm_3d * s_eye + t_eye
    else:
        scale, r_lm, t_lm = _umeyama_similarity(hrn_lm_3d, pes_lm_3d, weights=lm_w)
        hrn_aligned = (hrn_raw @ r_lm.T) * scale + t_lm
        hrn_lm_aligned = (hrn_lm_3d @ r_lm.T) * scale + t_lm

    # Symmetrize left (42-47) and right (36-41) eye landmark target Z (height) & Y (depth)
    idx_map = {int(li): k for k, li in enumerate(valid_idx)}
    r_eye_ks = [idx_map[i] for i in range(36, 42) if i in idx_map]
    l_eye_ks = [idx_map[i] for i in range(42, 48) if i in idx_map]
    if r_eye_ks and l_eye_ks:
        avg_z = 0.5 * (hrn_lm_aligned[r_eye_ks, 2].mean() + hrn_lm_aligned[l_eye_ks, 2].mean())
        avg_y = 0.5 * (hrn_lm_aligned[r_eye_ks, 1].mean() + hrn_lm_aligned[l_eye_ks, 1].mean())
        hrn_lm_aligned[r_eye_ks, 2] += avg_z - hrn_lm_aligned[r_eye_ks, 2].mean()
        hrn_lm_aligned[l_eye_ks, 2] += avg_z - hrn_lm_aligned[l_eye_ks, 2].mean()
        hrn_lm_aligned[r_eye_ks, 1] += avg_y - hrn_lm_aligned[r_eye_ks, 1].mean()
        hrn_lm_aligned[l_eye_ks, 1] += avg_y - hrn_lm_aligned[l_eye_ks, 1].mean()

    lm_err_before = float(np.linalg.norm(hrn_lm_aligned - pes_lm_3d, axis=1).mean())

    # Stage 1: TPS warp (ONLY when 2D UV landmarks passed strict symmetry & 3D checks!)
    tps_weights = _build_tps_weight_mask(pes_verts, boundary)
    if lm_ok:
        lm_disp = hrn_lm_aligned - pes_lm_3d
        tps = RBFInterpolator(pes_lm_3d, lm_disp, kernel="thin_plate_spline", smoothing=1e-5)
        tps_disp = tps(pes_verts)
        detail_weights = _build_detail_projection_mask(
            pes_verts, pes_lm_3d, valid_idx, boundary, tps_weights
        )
    else:
        # Never warp with corrupted 2D landmarks: keep base topology completely untwisted
        # and let Blender's protected PROJECT SHRINKWRAP conform cheeks/forehead/jaw to hrn_aligned!
        tps_disp = np.zeros_like(pes_verts)
        detail_weights = np.zeros(len(pes_verts), dtype=np.float64)
    g_str = float(np.clip(geometry_strength, 0.0, 1.0))
    pes_after_tps = pes_verts + tps_disp * tps_weights[:, None] * g_str
    tree = cKDTree(hrn_aligned)
    _, nn_idxs = tree.query(pes_after_tps, k=1)
    detail_disp = (hrn_aligned[nn_idxs] - pes_after_tps) * (0.70 * g_str)

    raw_disp = (tps_disp * g_str) * tps_weights[:, None] + detail_disp * detail_weights[:, None]

    # Clamp extreme outliers while preserving true nose/lip/jaw profile
    z_min, z_max = pes_verts[:, 2].min(), pes_verts[:, 2].max()
    head_height = float(z_max - z_min)
    max_disp = head_height * max_displacement_ratio
    norms = np.linalg.norm(raw_disp, axis=1, keepdims=True)
    scale_factor = np.minimum(1.0, max_disp / np.maximum(norms, 1e-8))
    raw_disp *= scale_factor

    smooth_disp = _laplacian_smooth_displacements(
        raw_disp, edges, tps_weights, iters=smooth_iters, alpha=0.25
    )
    fitted_verts = pes_verts + smooth_disp

    # Build multi-ring BFS exclusion around ALL open boundary vertices (eye sockets, mouth, neck)
    # so Shrinkwrap NEVER crimps eyelids or tears the lip border (rings 0-1=0.0, 2=0.25, 3=0.60).
    n_verts = len(pes_verts)
    adj: list[list[int]] = [[] for _ in range(n_verts)]
    for a, b in edges:
        if 0 <= a < n_verts and 0 <= b < n_verts:
            adj[a].append(b)
            adj[b].append(a)

    # Build 3-ring BFS exclusion strictly around actual open boundary vertices
    # (eye socket loops, mouth opening loop, neck seam) so eyelids/lips NEVER crimp
    # while cheeks, nose bridge, brow, and jaw keep full Shrinkwrap likeness.
    ring_dist = np.full(n_verts, 99, dtype=np.int32)
    queue: list[int] = []
    for bi in boundary:
        if 0 <= bi < n_verts:
            ring_dist[bi] = 0
            queue.append(bi)

    head = 0
    while head < len(queue):
        cur = queue[head]
        head += 1
        nd = ring_dist[cur] + 1
        if nd > 3:
            continue
        for nb in adj[cur]:
            if ring_dist[nb] > nd:
                ring_dist[nb] = nd
                queue.append(nb)

    ring_scale = np.ones(n_verts, dtype=np.float64)
    ring_scale[ring_dist <= 1] = 0.0
    ring_scale[ring_dist == 2] = 0.25
    ring_scale[ring_dist == 3] = 0.60

    # STRICTLY ZERO SHRINKWRAP weight on ALL nose region vertices (landmarks 27-35)
    # so the nose bridge, tip, and wings are shaped purely by smooth 68-pt TPS!
    nose_src = pes_lm_3d if lm_ok else hrn_lm_aligned
    nose_pts = [pt for pt, lidx in zip(nose_src, valid_idx) if 27 <= int(lidx) <= 35]
    nose_scale = np.ones(n_verts, dtype=np.float64)
    if nose_pts:
        z_span = max(float(pes_verts[:, 2].max() - pes_verts[:, 2].min()), 1e-6)
        n_dists, _ = cKDTree(np.asarray(nose_pts)).query(pes_verts, k=1)
        r_inner = z_span * 0.045
        r_outer = z_span * 0.085
        t = np.clip((n_dists - r_inner) / max(r_outer - r_inner, 1e-6), 0.0, 1.0)
        nose_scale = t * t * (3.0 - 2.0 * t)

    # STRICTLY ZERO SHRINKWRAP weight on ALL PES eyelid/orbicularis vertex groups!
    eyelid_vg = base_data.get("eyelid_vertex_indices", {})
    eyelid_scale = np.ones(n_verts, dtype=np.float64)
    for vi in eyelid_vg.get("all", []):
        if 0 <= int(vi) < n_verts:
            eyelid_scale[int(vi)] = 0.0

    shrinkwrap_weights = (tps_weights * ring_scale * nose_scale * eyelid_scale * g_str).tolist()

    # Exact eye/mouth target centers from the mapped 68 landmarks
    def _mean_lm(indices: list[int]) -> list[float] | None:
        pts = [
            (hrn_lm_aligned[k])
            for k, lidx in enumerate(valid_idx)
            if int(lidx) in indices
        ]
        if not pts:
            return None
        return np.asarray(pts).mean(axis=0).tolist()

    part_targets = {}
    er = _mean_lm(list(range(36, 42)))
    el = _mean_lm(list(range(42, 48)))
    mc = _mean_lm(list(range(48, 68)))
    if er:
        part_targets["eyeR_center"] = er
    if el:
        part_targets["eyeL_center"] = el
    if mc:
        part_targets["mouth_center"] = mc

    aligned_hrn_obj = output_fitted_json.with_name("hrn_aligned.obj")
    _write_obj_with_transformed_verts(hrn_obj_path, aligned_hrn_obj, hrn_aligned)

    result = {
        "mesh_name": base_data["mesh_name"],
        "vertex_count": int(len(fitted_verts)),
        "vertices": fitted_verts.tolist(),
        "shrinkwrap_weights": shrinkwrap_weights,
        "eyelid_vertex_indices": eyelid_vg,
        "aligned_hrn_obj": str(aligned_hrn_obj),
        "landmark_count": int(len(valid_idx)),
        "landmark_mean_residual": lm_err_before,
        "part_targets": part_targets,
        "mean_displacement": float(np.linalg.norm(smooth_disp, axis=1).mean()),
        "max_displacement": float(np.linalg.norm(smooth_disp, axis=1).max()),
    }
    output_fitted_json.parent.mkdir(parents=True, exist_ok=True)
    output_fitted_json.write_text(json.dumps(result), encoding="utf-8")
    return result


def _write_obj_with_transformed_verts(src_obj: Path, dst_obj: Path, new_verts: np.ndarray) -> None:
    vi = 0
    lines = []
    with src_obj.open("r", encoding="utf-8", errors="replace") as fp:
        for line in fp:
            if line.startswith("v ") and vi < len(new_verts):
                x, y, z = new_verts[vi]
                lines.append(f"v {x:.6f} {y:.6f} {z:.6f}\n")
                vi += 1
            else:
                lines.append(line)
    dst_obj.write_text("".join(lines), encoding="utf-8")
