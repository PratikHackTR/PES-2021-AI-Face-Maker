from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional


def win_to_wsl_path(path_str: str) -> str:
    """Convert a Windows path like C:\\foo\\bar to /mnt/c/foo/bar when running on Linux/WSL."""
    if os.name == "nt":
        return path_str
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", path_str)
    if m:
        drive = m.group(1).lower()
        rest = m.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return path_str.replace("\\", "/")


def wsl_to_win_path(path_str: str) -> str:
    """Convert /mnt/c/foo/bar back to C:\\foo\\bar for Windows consumers."""
    m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", path_str)
    if m:
        drive = m.group(1).upper()
        rest = m.group(2).replace("/", "\\")
        return f"{drive}:\\{rest}"
    return path_str


def _find_latest_output(out_root: Path, patterns: tuple[str, ...]) -> Optional[Path]:
    """Check patterns in strict priority order; return newest match within first non-empty pattern."""
    for pat in patterns:
        matches = list(out_root.rglob(pat))
        if matches:
            matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return matches[0]
    return None


def run_hrn_job(job_json_path: Path, write_win_paths: bool = False) -> None:
    job = json.loads(job_json_path.read_text(encoding="utf-8"))
    job_dir = Path(win_to_wsl_path(job["job_dir"]))
    hrn_repo = Path(__file__).resolve().parent.parent / "third_party" / "HRN"
    if not hrn_repo.exists():
        raise FileNotFoundError(f"HRN repo not found at {hrn_repo}")

    # Stage input photos into HRN job input folder
    input_dir = job_dir / "hrn_input"
    output_dir = job_dir / "hrn_output"
    if input_dir.exists():
        shutil.rmtree(input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    front = Path(win_to_wsl_path(job["front_photo"]))
    if not front.exists():
        raise FileNotFoundError(f"Front photo not found: {front}")
    shutil.copy2(front, input_dir / f"01_front{front.suffix.lower()}")

    has_multi = False
    if job.get("right_photo"):
        rp = Path(win_to_wsl_path(job["right_photo"]))
        if rp.exists():
            shutil.copy2(rp, input_dir / f"02_right{rp.suffix.lower()}")
            has_multi = True
    if job.get("left_photo"):
        lp = Path(win_to_wsl_path(job["left_photo"]))
        if lp.exists():
            shutil.copy2(lp, input_dir / f"03_left{lp.suffix.lower()}")
            has_multi = True

    mode = "multi_view" if has_multi else "single_view"
    job["hrn_mode"] = mode

    # Run HRN demo.py in single_view or multi_view mode
    demo_script = hrn_repo / "demo.py"
    if not demo_script.exists():
        raise FileNotFoundError(f"HRN demo.py not found at {demo_script}")

    env = os.environ.copy()
    if os.name != "nt":
        cuda_root = Path("/usr/local/cuda-11.8")
        if cuda_root.exists():
            env["CUDA_HOME"] = str(cuda_root)
            env["PATH"] = f"{cuda_root / 'bin'}:{env.get('PATH', '')}"
            env["LD_LIBRARY_PATH"] = f"{cuda_root / 'lib64'}:{env.get('LD_LIBRARY_PATH', '')}"
        if Path("/usr/bin/gcc-11").exists() and Path("/usr/bin/g++-11").exists():
            env["CC"] = "/usr/bin/gcc-11"
            env["CXX"] = "/usr/bin/g++-11"
            env["CUDAHOSTCXX"] = "/usr/bin/g++-11"
        env.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")

    cmd = [
        sys.executable,
        str(demo_script),
        "--input_type", mode,
        "--input_root", str(input_dir),
        "--output_root", str(output_dir),
    ]
    print(f"[hrn_runner] Mode={mode} | Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(hrn_repo), env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"HRN demo.py failed with exit code {proc.returncode}")

    # Locate generated UV-mapped mid mesh (.obj) and matching texture (.jpg/.png)
    # In multi_view mode, view_1 is the staged 01_front photo.
    obj_path = _find_latest_output(
        output_dir,
        (
            "test_view_1_0_hrn_mid_mesh.obj",
            "*_hrn_mid_mesh.obj",
            "*_hrn_high_mesh.obj",
            "*.obj",
        ),
    )
    tex_path = None
    if obj_path is not None:
        for ext in (".png", ".jpg", ".jpeg"):
            candidate = obj_path.with_suffix(ext)
            if candidate.exists():
                tex_path = candidate
                break
    if tex_path is None:
        tex_path = _find_latest_output(
            output_dir,
            (
                "test_view_1_0_hrn_mid_mesh.jpg",
                "*_hrn_mid_mesh.jpg",
                "*_hrn_mid_mesh.png",
                "*_hrn_high_texture.png",
                "*_texture*.png",
                "*_albedo*.png",
                "*.png",
                "*.jpg",
            ),
        )

    if obj_path is None:
        raise FileNotFoundError(f"HRN did not produce an .obj mesh in {output_dir}")
    if tex_path is None:
        raise FileNotFoundError(f"HRN did not produce a texture image in {output_dir}")

    # Copy canonical outputs into job_dir root (always normalize texture to PNG)
    canon_obj = job_dir / "hrn_mesh.obj"
    canon_tex = job_dir / "hrn_texture.png"
    shutil.copy2(obj_path, canon_obj)
    if tex_path.suffix.lower() == ".png":
        shutil.copy2(tex_path, canon_tex)
    else:
        from PIL import Image
        Image.open(tex_path).convert("RGB").save(canon_tex, format="PNG")

    fmt_path = wsl_to_win_path if write_win_paths else (lambda p: p)
    job["hrn_mesh_obj"] = fmt_path(str(canon_obj))
    job["hrn_texture_png"] = fmt_path(str(canon_tex))

    # Save optional landmark json if emitted
    lm_path = _find_latest_output(output_dir, ("*landmark*.json", "*.json"))
    if lm_path is not None:
        job["hrn_landmarks_json"] = fmt_path(str(lm_path))

    job_json_path.write_text(json.dumps(job, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[hrn_runner] Mesh: {job['hrn_mesh_obj']}", flush=True)
    print(f"[hrn_runner] Texture: {job['hrn_texture_png']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, help="Path to job.json")
    parser.add_argument("--win-paths", action="store_true", help="Write Windows paths back into job.json")
    args = parser.parse_args()
    run_hrn_job(Path(args.job), write_win_paths=args.win_paths)


if __name__ == "__main__":
    main()
