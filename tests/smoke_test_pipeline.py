from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import AppConfig
from core.job_manager import PipelineManager
from core.mesh_fitting import fit_pes_face_to_hrn
from core.schemas import TextureAdjustments
from core.texture_pipeline import process_baked_face_texture


def _create_synthetic_hrn_obj_and_tex(base_export_json: Path, obj_path: Path, tex_path: Path) -> None:
    """Create a synthetic shifted head OBJ + texture from base PES vertices for smoke testing."""
    data = json.loads(base_export_json.read_text(encoding="utf-8"))
    pes_v = np.asarray(data["vertices"], dtype=np.float64)

    # Convert Blender (x, y, z) -> HRN-like (x, z, -y) with a subtle cheek/nose scale tweak
    hrn_v = np.empty_like(pes_v)
    hrn_v[:, 0] = pes_v[:, 0] * 1.03
    hrn_v[:, 1] = pes_v[:, 2] * 1.02
    hrn_v[:, 2] = -pes_v[:, 1] * 1.04

    lines = ["# synthetic HRN smoke-test mesh\n"]
    for x, y, z in hrn_v:
        lines.append(f"v {x:.6f} {y:.6f} {z:.6f}\n")
    # Simple quad-like UVs & triangles over first 600 verts so Selected-to-Active bake has geometry
    n = len(hrn_v)
    for i in range(n):
        u = (hrn_v[i, 0] - hrn_v[:, 0].min()) / max(hrn_v[:, 0].max() - hrn_v[:, 0].min(), 1e-6)
        v = (hrn_v[i, 1] - hrn_v[:, 1].min()) / max(hrn_v[:, 1].max() - hrn_v[:, 1].min(), 1e-6)
        lines.append(f"vt {u:.6f} {v:.6f}\n")
    for i in range(0, n - 2, 3):
        a, b, c = i + 1, i + 2, i + 3
        lines.append(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    obj_path.write_text("".join(lines), encoding="utf-8")

    # Warm skin-toned test texture
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    arr[:, :, 0] = 212
    arr[:, :, 1] = 165
    arr[:, :, 2] = 132
    Image.fromarray(arr, mode="RGB").save(tex_path)


def main() -> None:
    cfg = AppConfig.load()
    mgr = PipelineManager(cfg)
    job_dir = Path(cfg.jobs_dir) / "_smoke_test_100424"
    job_json = job_dir / "job.json"
    if not job_dir.exists():
        job_dir.mkdir(parents=True, exist_ok=True)

    # Reuse already-extracted _cpk_test if present
    src_cpk_test = Path(cfg.jobs_dir) / "_cpk_test"
    work_dir = job_dir / "work"
    if not (work_dir / "Asset/model/character/face/real/100424/#Win/face.fpk").exists():
        mgr.cpk.extract_player("100424", work_dir)
    fpk_path = work_dir / "Asset/model/character/face/real/100424/#Win/face.fpk"
    mgr.ftex.unpack_fpk(fpk_path)
    windx11 = work_dir / "Asset/model/character/face/real/100424/sourceimages/#windx11"
    base_png_dir = job_dir / "base_textures_png"
    pngs = mgr.ftex.unpack_all_ftex_to_png(windx11, base_png_dir)
    print(f"[SMOKE] Unpacked {len(pngs)} base FTEX textures to PNG: {list(pngs.keys())}")

    job = mgr.create_job(
        base_player_id="100424",
        target_player_id="100424",
        front_photo="dummy.png",
        adjustments=TextureAdjustments(),
    )
    # Override job_dir to reuse _smoke_test_100424
    job.job_dir = str(job_dir)
    job.extracted_fpk_path = str(fpk_path)
    job.save(job_json)

    # Step 3: Blender export_base
    mgr._run_blender_script("build_face_pipeline.py", job_json, "export_base", print)
    job = type(job).load(job_json)

    # Synthetic HRN output
    hrn_obj = job_dir / "synthetic_hrn.obj"
    hrn_tex = job_dir / "synthetic_hrn_tex.png"
    _create_synthetic_hrn_obj_and_tex(Path(job.pes_base_export_json), hrn_obj, hrn_tex)
    job.hrn_mesh_obj = str(hrn_obj)
    job.hrn_texture_png = str(hrn_tex)
    job.save(job_json)

    # Step 4: Python 3.11 mesh fitting
    fitted_json = job_dir / "pes_fitted_vertices.json"
    stats = fit_pes_face_to_hrn(Path(job.pes_base_export_json), hrn_obj, fitted_json)
    job.pes_fitted_vertices_json = str(fitted_json)
    job.save(job_json)
    print(f"[SMOKE] Fit stats: verts={stats['vertex_count']}, mean={stats['mean_displacement']:.5f}, max={stats['max_displacement']:.5f}")

    # Step 5: Blender apply_bake_export
    mgr._run_blender_script("build_face_pipeline.py", job_json, "apply_bake_export", print)
    job = type(job).load(job_json)

    # Step 6: Texture blend -> FTEX -> FPK pack
    mgr.repack_texture_and_fpk(job, log=print)
    job = type(job).load(job_json)
    print(f"[SMOKE] SUCCESS! Final FPK: {job.final_fpk_path}")


if __name__ == "__main__":
    main()
