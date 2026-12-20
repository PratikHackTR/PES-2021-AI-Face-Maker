from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from core.texture_pipeline import _rgb_to_lab


def _load_rgb(img_path: Path) -> np.ndarray:
    return np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0


def _center_face_crop_rgb(rgb: np.ndarray, size: int = 128) -> np.ndarray:
    h, w, _ = rgb.shape
    crop = rgb[int(h * 0.24):int(h * 0.74), int(w * 0.28):int(w * 0.72)]
    pil = Image.fromarray((np.clip(crop, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    return np.asarray(pil.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0


def _skin_lab_signature(face_rgb: np.ndarray) -> np.ndarray:
    lab = _rgb_to_lab(face_rgb)
    l_ch = lab[:, :, 0]
    mask = (l_ch > 28.0) & (l_ch < 90.0)
    if mask.sum() < 80:
        mask = np.ones_like(l_ch, dtype=bool)
    return np.array([
        float(lab[:, :, 0][mask].mean()),
        float(lab[:, :, 1][mask].mean()),
        float(lab[:, :, 2][mask].mean()),
    ], dtype=np.float32)


def _hair_signature(rgb: np.ndarray, is_card: bool = False) -> tuple[np.ndarray, float]:
    """
    Extract dominant upper-head hair LAB color + fullness ratio.
    For Blender studio portrait cards, strips out the known neutral dark-slate background
    (RGB ~ [0.11, 0.13, 0.17]) so background never skews hair lightness/density!
    """
    h, w, _ = rgb.shape
    top = rgb[int(h * 0.06):int(h * 0.34), int(w * 0.24):int(w * 0.76)]
    if top.size == 0:
        return np.array([50.0, 0.0, 0.0], dtype=np.float32), 0.0

    # Estimate border background color from top corners
    bg = np.median(np.concatenate([rgb[:8, :8].reshape(-1, 3), rgb[:8, -8:].reshape(-1, 3)], axis=0), axis=0)
    fg_dist = np.linalg.norm(top - bg[None, None, :], axis=2)
    fg_mask = fg_dist > (0.08 if is_card else 0.12)
    fullness = float(fg_mask.mean())

    lab = _rgb_to_lab(top)
    l_ch = lab[:, :, 0]
    # Exclude bright forehead skin inside the hair crop by keeping pixels darker than upper-quartile skin
    skin_est = float(np.percentile(l_ch[fg_mask], 82)) if fg_mask.sum() > 40 else 65.0
    hair_mask = fg_mask & (l_ch < max(28.0, skin_est - 6.0))
    if hair_mask.sum() < 40:
        hair_mask = fg_mask if fg_mask.sum() >= 20 else np.ones_like(l_ch, dtype=bool)

    mean_lab = np.array([
        float(np.median(lab[:, :, 0][hair_mask])),
        float(np.median(lab[:, :, 1][hair_mask])),
        float(np.median(lab[:, :, 2][hair_mask])),
    ], dtype=np.float32)
    return mean_lab, fullness


def _compute_face_identity_vector(face_rgb: np.ndarray) -> np.ndarray:
    """
    Compact identity/structure descriptor combining:
    - Multi-scale oriented edge histogram (facial geometry: eye spacing, brow/nose/jaw contours)
    - Zero-mean normalized low-frequency grayscale face proportions
    Zero external model download required; cached per player as face_emb.npy.
    """
    gray = 0.299 * face_rgb[:, :, 0] + 0.587 * face_rgb[:, :, 1] + 0.114 * face_rgb[:, :, 2]
    # Simple 4x4 grid HOG (8 orientation bins per cell = 128 dims)
    gy = np.zeros_like(gray)
    gx = np.zeros_like(gray)
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) * (8.0 / (2.0 * np.pi))
    bin_idx = np.clip(ang.astype(np.int32), 0, 7)

    hog_parts = []
    h, w = gray.shape
    ch, cw = h // 4, w // 4
    for r in range(4):
        for c in range(4):
            cell_m = mag[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw].ravel()
            cell_b = bin_idx[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw].ravel()
            hist = np.bincount(cell_b, weights=cell_m, minlength=8).astype(np.float32)
            hn = float(np.linalg.norm(hist))
            if hn > 1e-6:
                hist /= hn
            hog_parts.append(hist)
    hog = np.concatenate(hog_parts, axis=0)

    # Low-frequency face proportion vector (16x16 = 256 dims, zero-mean unit-norm)
    small = np.asarray(
        Image.fromarray((np.clip(gray, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").resize((16, 16), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ).ravel() / 255.0
    small -= small.mean()
    sn = float(np.linalg.norm(small))
    if sn > 1e-6:
        small /= sn

    vec = np.concatenate([hog * 1.35, small], axis=0)
    vn = float(np.linalg.norm(vec))
    return (vec / max(vn, 1e-6)).astype(np.float32)


def _load_or_cache_face_emb(player_dir: Path, face_rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    Prefer cached ArcFace embedding (arcface_emb.npy) if available, otherwise
    load/create cached HOG+proportion embedding (face_emb.npy).
    """
    arc_p = player_dir / "arcface_emb.npy"
    if arc_p.exists():
        try:
            v = np.load(str(arc_p)).astype(np.float32).ravel()
            vn = float(np.linalg.norm(v))
            if vn > 1e-6:
                return v / vn, True
        except Exception:
            pass
    emb_p = player_dir / "face_emb.npy"
    if emb_p.exists():
        try:
            v = np.load(str(emb_p)).astype(np.float32).ravel()
            if v.shape[0] == 384:
                return v, False
        except Exception:
            pass
    v = _compute_face_identity_vector(face_rgb)
    try:
        np.save(str(emb_p), v)
    except Exception:
        pass
    return v, False


def rank_cached_base_candidates(
    user_front_photo: Path,
    preview_cache_dir: Path,
    limit: Optional[int] = None,
) -> list[tuple[str, float]]:
    """
    Rank cached preview_card.png portraits with identity & hair priority:
      - 55% Face Identity & Geometry (ArcFace cosine if available, else cached HOG+proportion embedding)
      - 30% Hair Color & Fullness (LAB hair distance strongly penalizing blond-vs-dark + density)
      - 15% Skin Tone (supporting CIELAB similarity)
    Returns [(player_id, similarity_percent_0_100), ...] sorted descending.
    """
    if not user_front_photo.exists() or not preview_cache_dir.is_dir():
        return []

    u_full = _load_rgb(user_front_photo)
    u_face = _center_face_crop_rgb(u_full)
    u_emb = _compute_face_identity_vector(u_face)
    u_hair_lab, u_hair_full = _hair_signature(u_full, is_card=False)
    u_skin = _skin_lab_signature(u_face)

    scored: list[tuple[str, float]] = []
    for sub in preview_cache_dir.iterdir():
        if not sub.is_dir() or not sub.name.isdigit():
            continue
        card = sub / "preview_card.png"
        if not card.exists():
            continue
        try:
            c_full = _load_rgb(card)
            c_face = _center_face_crop_rgb(c_full)
            c_emb, _is_arc = _load_or_cache_face_emb(sub, c_face)
            c_hair_lab, c_hair_full = _hair_signature(c_full, is_card=True)
            c_skin = _skin_lab_signature(c_face)
        except Exception:
            continue

        # 1) Face structure / identity similarity (55%)
        if c_emb.shape == u_emb.shape:
            id_cos = float(np.dot(u_emb, c_emb))
            id_score = float(np.clip((id_cos + 0.15) / 1.15, 0.0, 1.0))
        else:
            id_score = 0.5

        # 2) Hair color & fullness similarity (30%) — heavily penalize L* lightness mismatch (blond vs dark!)
        dl = abs(float(u_hair_lab[0] - c_hair_lab[0])) * 1.65
        dab = float(np.linalg.norm(u_hair_lab[1:] - c_hair_lab[1:]))
        hair_color_dist = float(np.sqrt(dl * dl + dab * dab))
        hair_color_score = float(np.exp(-hair_color_dist / 24.0))
        hair_full_score = float(max(0.0, 1.0 - abs(u_hair_full - c_hair_full) * 1.4))
        hair_score = 0.78 * hair_color_score + 0.22 * hair_full_score

        # 3) Supporting CIELAB skin tone similarity (15%)
        skin_dist = float(np.linalg.norm(u_skin - c_skin))
        skin_score = float(np.exp(-skin_dist / 24.0))

        pct = round((0.55 * id_score + 0.30 * hair_score + 0.15 * skin_score) * 100.0, 1)
        scored.append((sub.name, pct))

    scored.sort(key=lambda x: x[1], reverse=True)
    if limit is not None:
        return scored[:limit]
    return scored
