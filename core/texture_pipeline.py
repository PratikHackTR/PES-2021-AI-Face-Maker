from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import (
    binary_erosion,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    label,
)

from core.schemas import TextureAdjustments


def _load_rgba(path: Path, size: Optional[tuple[int, int]] = None) -> np.ndarray:
    img = Image.open(path).convert("RGBA")
    if size and img.size != size:
        img = img.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def _build_eroded_rayhit_mask(
    raw_mask: np.ndarray,
    bake_rgb: np.ndarray,
    erode_px: int = 20,
) -> np.ndarray:
    """
    Build clean mask directly from ACTUAL valid Cycles front-face ray-hit pixels:
    - Excludes back-of-head / ear wrap-around ray hits and bottom teeth UV islands
    - Keeps ONLY the single largest connected component (the central face)
    - Fills interior holes, then erodes strongly inward (18-22 px) so ALL jagged
      white/grazing jawline boundary pixels are completely eliminated.
    """
    h, w = raw_mask.shape
    hit = (raw_mask > 0.5) & (bake_rgb.max(axis=2) > 0.04)
    hit[:, :int(w * 0.22)] = False
    hit[:, int(w * 0.78):] = False
    hit[:int(h * 0.14), :] = False
    hit[int(h * 0.72):, :] = False

    labeled, num_features = label(hit)
    if num_features > 1:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        hit = labeled == int(counts.argmax())

    hit = binary_fill_holes(hit)
    if erode_px > 0:
        hit = binary_erosion(hit, iterations=erode_px)

    # Intersect with a wide, soft symmetric cheek/jaw envelope so right/left
    # Cycles margin/grazing smears can NEVER poke out past the jawline into the ear/neck
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    env = np.sqrt(((yy - h * 0.45) / (h * 0.27)) ** 2 + ((xx - w * 0.50) / (w * 0.24)) ** 2)
    envelope = np.clip((1.05 - env) / 0.20, 0.0, 1.0)
    envelope = envelope * envelope * (3.0 - 2.0 * envelope)
    return (hit.astype(np.float32) * envelope).astype(np.float32)


def _apply_eye_mouth_soft_cutouts(
    mask: np.ndarray,
    landmarks_2d_json: Optional[Path],
    img_h: int,
    img_w: int,
) -> np.ndarray:
    """
    Softly attenuate baked HRN overlay inside the eye openings (36-47) and inner mouth slit (60-67)
    so dark under-eye bleed and inner-lip line artifacts fall back cleanly to base face_bsm_alp.
    """
    if landmarks_2d_json is None or not landmarks_2d_json.exists():
        return mask
    try:
        data = json.loads(landmarks_2d_json.read_text(encoding="utf-8"))
        pts = np.asarray(data["pixels_xy"], dtype=np.float32)
        src_w, src_h = data.get("image_size", [img_w, img_h])
        pts[:, 0] *= img_w / float(src_w)
        pts[:, 1] *= img_h / float(src_h)
    except Exception:
        return mask

    cut = Image.new("L", (img_w, img_h), 0)
    draw = ImageDraw.Draw(cut)

    # Inner eyes + upper eyelid region (right: 36..41, left: 42..47)
    # Softly clears stray HRN iris/eyelash bleed above and inside PES 3D eye sockets
    for idxs in (range(36, 42), range(42, 48)):
        e_pts = np.asarray([[float(pts[i, 0]), float(pts[i, 1])] for i in idxs], dtype=np.float32)
        cx, cy = float(e_pts[:, 0].mean()), float(e_pts[:, 1].mean())
        ew = max(float(e_pts[:, 0].max() - e_pts[:, 0].min()), 18.0)
        eh = max(float(e_pts[:, 1].max() - e_pts[:, 1].min()), 12.0)
        bbox = (cx - ew * 0.68, cy - eh * 1.05, cx + ew * 0.68, cy + eh * 0.78)
        draw.ellipse(bbox, fill=255)

    # Inner mouth slit (60..67) expanded gently to clear jagged lip-seam bake lines
    m_pts = np.asarray([[float(pts[i, 0]), float(pts[i, 1])] for i in range(60, 68)], dtype=np.float32)
    mcx, mcy = float(m_pts[:, 0].mean()), float(m_pts[:, 1].mean())
    mw = max(float(m_pts[:, 0].max() - m_pts[:, 0].min()), 28.0)
    mh = max(float(m_pts[:, 1].max() - m_pts[:, 1].min()), 10.0)
    draw.ellipse((mcx - mw * 0.56, mcy - mh * 0.85, mcx + mw * 0.56, mcy + mh * 0.85), fill=255)

    cut_arr = np.asarray(cut, dtype=np.float32) / 255.0
    cut_arr = gaussian_filter(cut_arr, sigma=5.5)
    return np.clip(mask * (1.0 - cut_arr), 0.0, 1.0)


def _inpaint_dark_ray_misses(
    bake_rgb: np.ndarray,
    valid_mask: np.ndarray,
    dark_threshold: float = 0.065,
) -> np.ndarray:
    """Fill black/very dark ray-miss spots inside the valid mask via nearest-valid EDT."""
    max_ch = bake_rgb.max(axis=2)
    good = (valid_mask > 0.5) & (max_ch > dark_threshold)
    if good.sum() < 200:
        return bake_rgb
    bad = ~good
    if not np.any(bad):
        return bake_rgb
    _, indices = distance_transform_edt(bad, return_distances=True, return_indices=True)
    filled = bake_rgb.copy()
    filled[bad] = bake_rgb[tuple(indices[:, bad])]
    return filled


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float32)
    xyz = lin @ m.T
    xyz[:, :, 0] /= 0.95047
    xyz[:, :, 2] /= 1.08883
    delta = 6.0 / 29.0
    f = np.where(xyz > delta ** 3, np.cbrt(np.maximum(xyz, 0.0)), xyz / (3.0 * delta ** 2) + 4.0 / 29.0)
    return np.stack([
        116.0 * f[:, :, 1] - 16.0,
        500.0 * (f[:, :, 0] - f[:, :, 1]),
        200.0 * (f[:, :, 1] - f[:, :, 2]),
    ], axis=2)


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    fy = (l_ch + 16.0) / 116.0
    fx = fy + a_ch / 500.0
    fz = fy - b_ch / 200.0
    delta = 6.0 / 29.0

    def _inv(t: np.ndarray) -> np.ndarray:
        return np.where(t > delta, t ** 3, 3.0 * delta ** 2 * (t - 4.0 / 29.0))

    xyz = np.stack([_inv(fx) * 0.95047, _inv(fy), _inv(fz) * 1.08883], axis=2)
    m_inv = np.array([
        [ 3.2404542, -1.5371385, -0.4985314],
        [-0.9692660,  1.8760108,  0.0415560],
        [ 0.0556434, -0.2040259,  1.0572252],
    ], dtype=np.float32)
    lin = np.clip(xyz @ m_inv.T, 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb, 0.0, 1.0)


def _delight_and_sharpen_lab(
    rgb: np.ndarray,
    valid_mask: np.ndarray,
    delight_strength: float = 0.75,
    sharpen_strength: float = 0.45,
) -> np.ndarray:
    """Equalize uneven left/right illumination strictly in L* + gentle saturation lift & unsharp mask."""
    valid = valid_mask > 0.5
    if valid.sum() < 500:
        return rgb

    lab = _rgb_to_lab(rgb)
    l_ch = lab[:, :, 0]

    if delight_strength > 0.0:
        w = valid.astype(np.float32)
        sigma = max(min(rgb.shape[0], rgb.shape[1]) * 0.085, 24.0)
        illum = gaussian_filter(l_ch * w, sigma=sigma) / np.maximum(gaussian_filter(w, sigma=sigma), 1e-4)
        target_l = float(np.median(l_ch[valid]))
        l_ch = np.clip(l_ch - delight_strength * (illum - target_l), 0.0, 100.0)

    if sharpen_strength > 0.0:
        blur_fine = gaussian_filter(l_ch, sigma=1.6)
        l_ch = np.clip(l_ch + sharpen_strength * (l_ch - blur_fine), 0.0, 100.0)

    lab[:, :, 0] = l_ch
    # Slight chroma boost (1.12x) so de-lighting never looks washed out or gray
    lab[:, :, 1] *= 1.12
    lab[:, :, 2] *= 1.12
    return _lab_to_rgb(lab)


def _match_face_to_base_skin_lab(
    base_rgb: np.ndarray,
    face_rgb: np.ndarray,
    face_mask: np.ndarray,
    strength: float,
) -> np.ndarray:
    """
    True 0%–100% Face -> Base Neck/Body LAB Reinhard color transfer:
    - Keeps base neck, ears, and scalp 100% untouched (matches the in-game player body!).
    - 0% = completely raw HRN face color.
    - 100% = face skin L*, a*, b* mean & std match the base player's neck/ear skin tone,
      while preserving dark beard/eyebrows/eyes and red lips via skin-probability weighting.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return face_rgb
    h, w = face_mask.shape
    f_valid = face_mask > 0.5
    if f_valid.sum() < 500:
        return face_rgb

    base_lab = _rgb_to_lab(base_rgb)
    face_lab = _rgb_to_lab(face_rgb)

    # Reference skin pixels on base texture (neck/ears/forehead; exclude dark hair & bottom teeth)
    b_l = base_lab[:, :, 0]
    not_bottom = np.ones((h, w), dtype=np.float32)
    not_bottom[int(h * 0.80):, :] = 0.0
    base_skin_valid = (b_l > 30.0) & (not_bottom > 0.5) & (face_mask < 0.15)
    if base_skin_valid.sum() < 500:
        return face_rgb

    # Protect dark facial details (eyebrows, eyelashes, beard) & saturated red lips from washing out
    f_l = face_lab[:, :, 0]
    f_a = face_lab[:, :, 1]
    skin_detail_w = np.clip((f_l - 22.0) / 18.0, 0.15, 1.0)
    lip_protect = np.clip(1.0 - (f_a - 18.0) / 20.0, 0.30, 1.0)
    local_s = s * skin_detail_w * lip_protect

    # Estimate source stats from skin-toned pixels on the HRN face
    face_skin_valid = f_valid & (f_l > 28.0)
    if face_skin_valid.sum() < 300:
        face_skin_valid = f_valid

    out_face_lab = face_lab.copy()
    for ch in range(3):
        f_vals = face_lab[:, :, ch][face_skin_valid]
        b_vals = base_lab[:, :, ch][base_skin_valid]
        f_mean, f_std = float(f_vals.mean()), float(f_vals.std()) + 1e-4
        b_mean, b_std = float(b_vals.mean()), float(b_vals.std()) + 1e-4
        ratio = np.clip(b_std / f_std, 0.78, 1.25)
        transferred = (face_lab[:, :, ch] - f_mean) * ratio + b_mean
        out_face_lab[:, :, ch] = face_lab[:, :, ch] * (1.0 - local_s) + transferred * local_s

    return _lab_to_rgb(out_face_lab)


def _multiband_blend(
    base_rgb: np.ndarray,
    face_rgb: np.ndarray,
    soft_mask: np.ndarray,
) -> np.ndarray:
    """
    Two-band (low + high frequency) seamless blending:
    - Low-frequency skin color transitions smoothly over a wide feather zone (zero hard seam!)
    - High-frequency pores/beard/features blend cleanly with a tighter mask so details stay sharp.
    """
    # Split into low-freq (broad lighting/tone) and high-freq (pores/beard/edges)
    sigma_freq = 12.0
    base_low = np.stack([gaussian_filter(base_rgb[:, :, c], sigma=sigma_freq) for c in range(3)], axis=2)
    face_low = np.stack([gaussian_filter(face_rgb[:, :, c], sigma=sigma_freq) for c in range(3)], axis=2)
    base_high = base_rgb - base_low
    face_high = face_rgb - face_low

    # Broad mask for low-frequency tone transition (eliminates cut lines completely!)
    m_low = np.clip(gaussian_filter(soft_mask, sigma=34.0), 0.0, 1.0)[:, :, None]
    # Smooth mask for high-frequency detail
    m_high = np.clip(gaussian_filter(soft_mask, sigma=18.0), 0.0, 1.0)[:, :, None]

    blended_low = base_low * (1.0 - m_low) + face_low * m_low
    blended_high = base_high * (1.0 - m_high) + face_high * m_high
    return np.clip(blended_low + blended_high, 0.0, 1.0)


def _apply_color_adjustments(rgb: np.ndarray, adj: TextureAdjustments) -> np.ndarray:
    out = rgb.copy()
    out = (out - 0.5) * adj.contrast + 0.5 + adj.brightness * 0.35
    luma = (0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2])[:, :, None]
    out = luma + (out - luma) * adj.saturation
    if abs(adj.temperature) > 1e-4:
        out[:, :, 0] += adj.temperature * 0.08
        out[:, :, 2] -= adj.temperature * 0.08
    return np.clip(out, 0.0, 1.0)


def _hex_to_rgb01(color_hex: str) -> Optional[np.ndarray]:
    s = (color_hex or "").strip().lstrip("#")
    if len(s) != 6:
        return None
    try:
        return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float32) / 255.0
    except ValueError:
        return None


def _tint_rgb_preserve_luminance(
    rgb: np.ndarray,
    target_hex: Optional[str],
    strength: float,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Shift hair/beard chroma toward target_hex in CIELAB while preserving strand
    luminance contrast (highlights & shadows stay natural and sharp!).
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if not target_hex or s <= 1e-4:
        return rgb
    t_rgb = _hex_to_rgb01(target_hex)
    if t_rgb is None:
        return rgb

    lab = _rgb_to_lab(rgb)
    t_lab = _rgb_to_lab(t_rgb.reshape(1, 1, 3))[0, 0]

    out_lab = lab.copy()
    w = s if mask is None else (s * np.clip(mask, 0.0, 1.0))
    # Preserve ~70% of relative strand luminance contrast while pulling mean lightness partway toward target
    src_l = lab[:, :, 0]
    src_l_mean = float(src_l[mask > 0.2].mean()) if (mask is not None and (mask > 0.2).sum() > 50) else float(src_l.mean())
    rel_l = src_l - src_l_mean
    target_l = np.clip(t_lab[0] + rel_l * 0.78, 0.0, 100.0)
    out_lab[:, :, 0] = src_l * (1.0 - w * 0.68) + target_l * (w * 0.68)
    out_lab[:, :, 1] = lab[:, :, 1] * (1.0 - w) + t_lab[1] * w
    out_lab[:, :, 2] = lab[:, :, 2] * (1.0 - w) + t_lab[2] * w
    return np.clip(_lab_to_rgb(out_lab), 0.0, 1.0)


def tint_hair_texture(
    hair_png: Path,
    output_png: Path,
    color_hex: Optional[str],
    strength: float,
) -> Path:
    """Apply luminance-preserving hair tint while strictly preserving the RGBA alpha channel."""
    rgba = _load_rgba(hair_png)
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3:4]
    if color_hex and strength > 1e-4:
        tinted = _tint_rgb_preserve_luminance(rgb, color_hex, strength, mask=alpha[:, :, 0])
    else:
        tinted = rgb
    out_rgba = np.concatenate([np.clip(tinted, 0.0, 1.0), alpha], axis=2)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((out_rgba * 255.0).astype(np.uint8), mode="RGBA").save(output_png)
    return output_png


def _blend_beard_overlay(
    face_rgb: np.ndarray,
    beard_source_png: Optional[Path],
    beard_strength: float,
    img_h: int,
    img_w: int,
    beard_color_hex: Optional[str] = None,
    beard_color_strength: float = 0.0,
) -> np.ndarray:
    """
    Transfer beard/stubble texture from another CPK player (or deepen/tint facial hair region)
    onto the lower jaw, chin, and upper lip using a soft lower-face mask + luminance-preserving tint.
    """
    s = float(np.clip(beard_strength, 0.0, 1.0))
    bc_s = float(np.clip(beard_color_strength, 0.0, 1.0))
    if s <= 0.0 and (not beard_color_hex or bc_s <= 1e-4):
        return face_rgb

    # Lower-face beard envelope (upper lip + cheeks + jawline + chin, avoiding eyes/nose)
    yy, xx = np.mgrid[0:img_h, 0:img_w].astype(np.float32)
    jaw = np.exp(-(((xx - img_w * 0.50) / (img_w * 0.24)) ** 2 + ((yy - img_h * 0.63) / (img_h * 0.14)) ** 2))
    mustache = np.exp(-(((xx - img_w * 0.50) / (img_w * 0.11)) ** 2 + ((yy - img_h * 0.54) / (img_h * 0.04)) ** 2))
    region = np.clip(np.maximum(jaw, mustache), 0.0, 1.0)
    region = gaussian_filter(region, sigma=12.0)

    out = face_rgb
    beard_mask = region * 0.0
    if s > 0.0:
        if beard_source_png is not None and beard_source_png.exists():
            b_rgba = _load_rgba(beard_source_png, size=(img_w, img_h))
            b_rgb = b_rgba[:, :, :3]
            b_lab = _rgb_to_lab(b_rgb)
            b_l = b_lab[:, :, 0]
            skin_ref = float(np.percentile(b_l[int(img_h * 0.32):int(img_h * 0.45), int(img_w * 0.32):int(img_w * 0.68)], 70))
            hair_prob = np.clip((skin_ref - b_l - 4.0) / 22.0, 0.0, 1.0)
            beard_mask = region * hair_prob * s
            m = beard_mask[:, :, None]
            out = np.clip(out * (1.0 - m) + b_rgb * m, 0.0, 1.0)
        else:
            beard_mask = region * s
            darken = 1.0 - (beard_mask * 0.35)[:, :, None]
            out = np.clip(out * darken, 0.0, 1.0)

    # Optional luminance-preserving beard color tint on darker hair pixels in the lower-face beard zone
    if beard_color_hex and bc_s > 1e-4:
        o_lab = _rgb_to_lab(out)
        o_l = o_lab[:, :, 0]
        skin_ref = float(np.percentile(o_l[int(img_h * 0.30):int(img_h * 0.44), int(img_w * 0.32):int(img_w * 0.68)], 72))
        hair_detect = np.clip((skin_ref - o_l - 3.0) / 20.0, 0.0, 1.0)
        tint_mask = np.clip(np.maximum(beard_mask, region * hair_detect), 0.0, 1.0)
        out = _tint_rgb_preserve_luminance(out, beard_color_hex, bc_s, mask=tint_mask)
    return out


def _apply_micro_detail_pore_transfer(
    blended_rgb: np.ndarray,
    base_rgb: np.ndarray,
    face_mask: np.ndarray,
    strength: float = 0.35,
) -> np.ndarray:
    """
    Extract high-frequency skin pores / fine hair micro-detail from the original
    base player's face texture via high-pass filter and overlay onto the blended
    HRN face using Soft Light blending so in-game sharpness matches PES native faces.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4:
        return blended_rgb

    # High-pass luminance detail from base texture (sigma=2.2 captures crisp skin pores)
    base_luma = 0.299 * base_rgb[:, :, 0] + 0.587 * base_rgb[:, :, 1] + 0.114 * base_rgb[:, :, 2]
    low = gaussian_filter(base_luma, sigma=2.2)
    high = np.clip(0.5 + (base_luma - low) * 2.4, 0.0, 1.0)[:, :, None]

    # Soft-light blend formula: (1 - 2*h)*b^2 + 2*h*b
    soft = (1.0 - 2.0 * high) * (blended_rgb * blended_rgb) + 2.0 * high * blended_rgb
    m = np.clip(gaussian_filter(face_mask, sigma=10.0), 0.0, 1.0)[:, :, None] * s
    return np.clip(blended_rgb * (1.0 - m) + soft * m, 0.0, 1.0)


def _upscale_and_unsharp_if_needed(
    rgb: np.ndarray,
    alpha: np.ndarray,
    min_dim: int = 2048,
    unsharp_amount: float = 0.28,
) -> tuple[np.ndarray, np.ndarray]:
    """Lanczos-upscale textures below min_dim (e.g. 1024 -> 2048) with gentle unsharp mask."""
    h, w, _ = rgb.shape
    if max(h, w) >= min_dim:
        return rgb, alpha
    scale = min_dim / float(max(h, w))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    rgb_u8 = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    alp_u8 = (np.clip(alpha[:, :, 0], 0.0, 1.0) * 255.0).astype(np.uint8)
    up_rgb = np.asarray(Image.fromarray(rgb_u8, mode="RGB").resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    up_alp = (np.asarray(Image.fromarray(alp_u8, mode="L").resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0)[:, :, None]
    # Gentle unsharp mask for crisp in-game pores
    blur = np.stack([gaussian_filter(up_rgb[:, :, c], sigma=1.1) for c in range(3)], axis=2)
    up_rgb = np.clip(up_rgb + (up_rgb - blur) * unsharp_amount, 0.0, 1.0)
    return up_rgb, up_alp


def process_baked_face_texture(
    raw_bake_png: Path,
    base_face_png: Path,
    output_png: Path,
    adjustments: TextureAdjustments,
    beard_source_png: Optional[Path] = None,
) -> Path:
    """
    Blend HRN baked UV texture onto base PES face diffuse texture:
    - Erodes real ray-hit mask strongly inward (20 px) to eliminate white jagged jawline borders
    - Softly cuts out eye openings & inner mouth slit using pes_landmarks_2d.json
    - LAB de-lighting (L* only + slight chroma lift) + unsharp sharpening
    - TWO-WAY LAB color match: meets cool HRN face and warm base neck at a natural middle tone
    - Two-band (low/high freq) seamless blending (zero razor-sharp cut lines!)
    - Strictly preserves original PES base alpha channel (shader mask).
    """
    base_rgba = _load_rgba(base_face_png)
    h, w, _ = base_rgba.shape
    bake_rgba = _load_rgba(raw_bake_png, size=(w, h))

    base_rgb = base_rgba[:, :, :3]
    base_alpha = base_rgba[:, :, 3:4]
    bake_rgb = bake_rgba[:, :, :3]
    raw_mask = bake_rgba[:, :, 3]
    if float(raw_mask.min()) > 0.99:
        raw_mask = (bake_rgb.max(axis=2) > 0.02).astype(np.float32)

    # Strong 34 px erosion cuts off Cycles margin=16 + grazing white jawline strip completely
    clean_mask = _build_eroded_rayhit_mask(raw_mask, bake_rgb, erode_px=34)
    bake_rgb = _inpaint_dark_ray_misses(bake_rgb, raw_mask, dark_threshold=0.065)

    # Softly attenuate eye openings & inner mouth slit via job's pes_landmarks_2d.json
    lm_path = raw_bake_png.parent / "pes_landmarks_2d.json"
    clean_mask = _apply_eye_mouth_soft_cutouts(clean_mask, lm_path, h, w)

    # De-light uneven shadows (L* only + 1.12x chroma lift) and sharpen
    bake_rgb = _delight_and_sharpen_lab(
        bake_rgb,
        clean_mask,
        delight_strength=adjustments.delight_strength,
        sharpen_strength=adjustments.sharpen_strength,
    )

    # True 0%-100% LAB Reinhard color transfer: HRN face -> untouched base neck/ears skin tone
    matched_face_rgb = _match_face_to_base_skin_lab(
        base_rgb=base_rgb,
        face_rgb=bake_rgb,
        face_mask=clean_mask,
        strength=adjustments.skin_match_strength,
    )

    adjusted_face_rgb = _apply_color_adjustments(matched_face_rgb, adjustments)

    # Seamless multi-band blending onto UNTOUCHED base neck/ears/body texture
    final_rgb = _multiband_blend(base_rgb, adjusted_face_rgb, clean_mask)

    # Phase 3: optional beard/stubble transfer + luminance-preserving beard color tint
    final_rgb = _blend_beard_overlay(
        final_rgb,
        beard_source_png,
        adjustments.beard_strength,
        h,
        w,
        beard_color_hex=getattr(adjustments, "beard_color_hex", None),
        beard_color_strength=getattr(adjustments, "beard_color_strength", 0.0),
    )

    # Micro-detail / pore transfer from original base face (high-pass Soft Light)
    final_rgb = _apply_micro_detail_pore_transfer(
        final_rgb, base_rgb, clean_mask, strength=getattr(adjustments, "micro_detail_strength", 0.35)
    )

    # If output resolution is below 2048, Lanczos-upscale to 2048 + gentle unsharp mask
    final_rgb, out_alpha = _upscale_and_unsharp_if_needed(final_rgb, base_alpha, min_dim=2048, unsharp_amount=0.28)
    final_rgba = np.concatenate([np.clip(final_rgb, 0.0, 1.0), out_alpha], axis=2)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((final_rgba * 255.0).astype(np.uint8), mode="RGBA").save(output_png)
    return output_png


def process_baked_normal_map(
    raw_normal_png: Path,
    base_normal_png: Path,
    output_png: Path,
    edge_feather: int = 18,
    blend_strength: float = 0.85,
) -> Path:
    """
    Blend Cycles-baked HRN tangent-space normal map onto base PES face_nrm texture
    using eroded real ray-hit mask + smooth Gaussian feather, preserving PES 2-channel RG encoding.
    """
    base_rgba = _load_rgba(base_normal_png)
    h, w, _ = base_rgba.shape
    nrm_rgba = _load_rgba(raw_normal_png, size=(w, h))

    base_rgb = base_rgba[:, :, :3]
    base_alpha = base_rgba[:, :, 3:4]
    nrm_rgb = nrm_rgba[:, :, :3]
    raw_mask = nrm_rgba[:, :, 3]
    if float(raw_mask.min()) > 0.99:
        raw_mask = (np.abs(nrm_rgb - 0.5).max(axis=2) > 0.01).astype(np.float32)

    clean_mask = _build_eroded_rayhit_mask(raw_mask, nrm_rgb, erode_px=12)
    blend_mask = np.clip(gaussian_filter(clean_mask, sigma=max(8.0, float(edge_feather))), 0.0, 1.0)

    m = blend_mask * float(np.clip(blend_strength, 0.0, 1.0))
    final_rgb = base_rgb.copy()
    if float(base_rgb[:, :, 2].mean()) < 0.25:
        final_rgb[:, :, 0] = base_rgb[:, :, 0] * (1.0 - m) + nrm_rgb[:, :, 0] * m
        final_rgb[:, :, 1] = base_rgb[:, :, 1] * (1.0 - m) + nrm_rgb[:, :, 1] * m
    else:
        m3 = m[:, :, None]
        final_rgb = base_rgb * (1.0 - m3) + nrm_rgb * m3

    final_rgba = np.concatenate([np.clip(final_rgb, 0.0, 1.0), base_alpha], axis=2)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((final_rgba * 255.0).astype(np.uint8), mode="RGBA").save(output_png)
    return output_png
