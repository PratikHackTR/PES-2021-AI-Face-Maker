from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import cv2
import face_alignment
import numpy as np


def _win_to_wsl(p: str) -> str:
    if os.name == "nt":
        return p
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if m:
        return f"/mnt/{m.group(1).lower()}/{m.group(2).replace(chr(92), '/')}"
    return p.replace("\\", "/")


def detect_68_uv_landmarks(image_path: Path, out_json: Path) -> None:
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Use THREE_D model (already cached locally by HRN!) and take its (x, y) 68 coordinates
    lm_type = getattr(face_alignment.LandmarksType, "THREE_D", getattr(face_alignment.LandmarksType, "_3D", None))
    fa = face_alignment.FaceAlignment(lm_type, device="cuda", flip_input=False)
    preds = fa.get_landmarks(rgb)
    if not preds:
        raise RuntimeError(f"No face detected in PES base UV texture: {image_path}")

    # Pick largest detected face if multiple
    lm_raw = max(preds, key=lambda arr: (arr[:, 0].max() - arr[:, 0].min()) * (arr[:, 1].max() - arr[:, 1].min()))
    lm = lm_raw[:, :2]
    if lm.shape != (68, 2):
        raise RuntimeError(f"Expected (68, 2) landmarks, got {lm.shape}")

    # Convert image pixel (x, y) [top-left origin] -> Blender UV (u, v) [bottom-left origin]
    uvs = np.empty_like(lm, dtype=np.float64)
    uvs[:, 0] = lm[:, 0] / float(w)
    uvs[:, 1] = 1.0 - (lm[:, 1] / float(h))

    payload = {
        "image_size": [int(w), int(h)],
        "pixels_xy": lm.astype(float).tolist(),
        "uv_coords": uvs.tolist(),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[pes_landmarks] Saved 68 UV landmarks -> {out_json}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    detect_68_uv_landmarks(Path(_win_to_wsl(args.image)), Path(_win_to_wsl(args.out)))


if __name__ == "__main__":
    main()
