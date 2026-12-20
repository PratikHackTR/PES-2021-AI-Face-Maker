from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

from core.config import AppConfig, ROOT_DIR
from core.cpk_extractor import MultiCpkIndex
from core.ftex_tools import FtexToolSuite
from core.mesh_fitting import fit_pes_face_to_hrn
from core.schemas import JobConfig, TextureAdjustments
from core.texture_pipeline import process_baked_face_texture, process_baked_normal_map, tint_hair_texture

LogFn = Callable[[str], None]


def _default_log(msg: str) -> None:
    print(msg, flush=True)


class PipelineManager:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.config.ensure_dirs()
        self.ftex = FtexToolSuite(config)
        self._cpk: Optional[MultiCpkIndex] = None

    @property
    def cpk_index_cache_path(self) -> Path:
        return Path(self.config.cache_dir or (ROOT_DIR / "cache")) / "cpk_index.json"

    @property
    def face_preview_cache_dir(self) -> Path:
        d = Path(self.config.cache_dir or (ROOT_DIR / "cache")) / "face_previews"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def cpk(self) -> MultiCpkIndex:
        if self._cpk is None:
            self._cpk = MultiCpkIndex(
                cpk_dir=self.config.cpk_dir or None,
                fallback_cpk=self.config.cpk_path or None,
                index_cache_path=self.cpk_index_cache_path,
            )
        return self._cpk

    def set_cpk_dir(
        self,
        cpk_dir: str,
        force_rebuild: bool = True,
        progress_cb: Optional[LogFn] = None,
    ) -> MultiCpkIndex:
        self.config.cpk_dir = str(Path(cpk_dir))
        self.config.save()
        idx = MultiCpkIndex(
            cpk_dir=self.config.cpk_dir,
            fallback_cpk=None,
            index_cache_path=self.cpk_index_cache_path,
        )
        if force_rebuild:
            idx.load_or_build(force_rebuild=True, progress_cb=progress_cb)
        self._cpk = idx
        return idx

    def ensure_player_preview_cache(self, player_id: str) -> Path:
        """
        Extract & cache a studio-lit 384x384 Blender Internal portrait (preview_card.png)
        for the 3x3 visual face browser under cache/face_previews/{player_id}/.
        """
        pid = str(player_id).strip()
        pdir = self.face_preview_cache_dir / pid
        flag = pdir / "ready_v3.flag"
        card_png = pdir / "preview_card.png"
        if flag.exists() and card_png.exists():
            return pdir

        pdir.mkdir(parents=True, exist_ok=True)
        tmp_work = pdir / "_tmp_extract"
        png_tmp = pdir / "_tmp_png"
        if tmp_work.exists():
            shutil.rmtree(tmp_work, ignore_errors=True)
        if png_tmp.exists():
            shutil.rmtree(png_tmp, ignore_errors=True)
        try:
            self.cpk.extract_player(pid, tmp_work)
            player_root = tmp_work / "Asset" / "model" / "character" / "face" / "real" / pid
            fpk_path = player_root / "#Win" / "face.fpk"
            windx = player_root / "sourceimages" / "#windx11"
            if fpk_path.exists():
                self.ftex.unpack_fpk(fpk_path)
            if windx.exists():
                self.ftex.unpack_all_ftex_to_png(windx, png_tmp)
                try:
                    face_png = self.find_base_face_png(png_tmp)
                    from PIL import Image
                    Image.open(face_png).convert("RGB").resize((384, 384), Image.BILINEAR).save(pdir / "face_rgb.png")
                except Exception:
                    pass

            # Render clean multi-material Z_TRANSPARENCY studio portrait via headless Blender 2.79b
            fpk_dir = fpk_path.parent / (fpk_path.stem + "_fpk")
            if fpk_dir.is_dir():
                script_path = ROOT_DIR / "blender_scripts" / "export_preview_card.py"
                if script_path.exists():
                    subprocess.run(
                        [
                            self.config.blender_exe,
                            "--background",
                            "--python-exit-code", "1",
                            "--python", str(script_path),
                            "--",
                            "--fpk-dir", str(fpk_dir),
                            "--png-dir", str(png_tmp),
                            "--out-dir", str(pdir),
                            "--size", "384",
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=45,
                        check=False,
                    )
            flag.write_text("ok", encoding="utf-8")
        finally:
            if tmp_work.exists():
                shutil.rmtree(tmp_work, ignore_errors=True)
            if png_tmp.exists():
                shutil.rmtree(png_tmp, ignore_errors=True)
        return pdir

    def create_job(
        self,
        base_player_id: str,
        target_player_id: str,
        front_photo: str,
        right_photo: Optional[str] = None,
        left_photo: Optional[str] = None,
        adjustments: Optional[TextureAdjustments] = None,
        hair_source_player_id: Optional[str] = None,
        beard_source_player_id: Optional[str] = None,
    ) -> JobConfig:
        ts = time.strftime("%Y%m%d_%H%M%S")
        job_id = f"{target_player_id}_{ts}"
        job_dir = Path(self.config.jobs_dir) / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        out_dir = Path(self.config.output_dir) / target_player_id
        job = JobConfig(
            job_id=job_id,
            job_dir=str(job_dir),
            base_player_id=str(base_player_id).strip(),
            target_player_id=str(target_player_id).strip(),
            front_photo=front_photo,
            right_photo=right_photo or None,
            left_photo=left_photo or None,
            output_dir=str(out_dir),
            texture_adjustments=adjustments or TextureAdjustments(),
            hair_source_player_id=hair_source_player_id.strip() if hair_source_player_id else None,
            beard_source_player_id=beard_source_player_id.strip() if beard_source_player_id else None,
        )
        job.resolve_hrn_mode()
        job.save(job_dir / "job.json")
        return job

    @staticmethod
    def find_base_face_png(png_dir: Path) -> Path:
        """Dynamically find the primary face diffuse PNG (case-insensitive: face_bsm_alp, face_bsm, *bsm*)."""
        if not png_dir.exists():
            raise FileNotFoundError(f"Base textures PNG folder not found: {png_dir}")
        pngs = [p for p in png_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"]
        if not pngs:
            raise FileNotFoundError(f"No PNG textures found in: {png_dir}")

        by_stem = {p.stem.lower(): p for p in pngs}
        for exact in ("face_bsm_alp", "face_bsm"):
            if exact in by_stem:
                return by_stem[exact]

        def _is_face_bsm(p: Path) -> bool:
            s = p.stem.lower()
            if "bsm" not in s:
                return False
            return not any(bad in s for bad in ("hair", "eye", "oral", "teeth", "tongue", "nrm", "srm", "trm"))

        face_pref = sorted(p for p in pngs if _is_face_bsm(p) and "face" in p.stem.lower())
        if face_pref:
            return face_pref[0]
        any_bsm = sorted(p for p in pngs if _is_face_bsm(p))
        if any_bsm:
            return any_bsm[0]
        raise FileNotFoundError(
            f"Could not locate base face diffuse texture (face_bsm_alp / face_bsm / *bsm*) in {png_dir}. "
            f"Available: {[p.name for p in sorted(pngs)]}"
        )

    def _prepare_hair_and_beard_donors(self, job: JobConfig, log: LogFn) -> None:
        """Phase 3: Extract optional donor hair_high.fmdl + hair_parts_*.ftex and beard PNG from CPK."""
        job_dir = Path(job.job_dir)
        tgt_windx = (
            job_dir / "work" / "Asset" / "model" / "character" / "face" / "real"
            / job.target_player_id / "sourceimages" / "#windx11"
        )

        # Independent donor hair
        if job.hair_source_player_id and job.hair_source_player_id != job.base_player_id:
            hid = job.hair_source_player_id
            log(f"[Phase 3] Extracting donor hair from CPK player {hid}...")
            h_work = job_dir / "hair_override"
            if h_work.exists():
                shutil.rmtree(h_work)
            self.cpk.extract_player(hid, h_work)
            h_dir = h_work / "Asset" / "model" / "character" / "face" / "real" / hid
            h_fpk = h_dir / "#Win" / "face.fpk"
            h_fpk_dir = self.ftex.unpack_fpk(h_fpk)
            donor_fmdl = h_fpk_dir / "hair_high.fmdl"
            if donor_fmdl.exists():
                job.hair_override_fmdl = str(donor_fmdl)
            h_windx = h_dir / "sourceimages" / "#windx11"
            h_png_dir = job_dir / "hair_override_png"
            self.ftex.unpack_all_ftex_to_png(h_windx, h_png_dir)
            # Copy donor hair_parts_*.ftex into target player's #windx11
            tgt_windx.mkdir(parents=True, exist_ok=True)
            for ftex_f in h_windx.glob("hair_parts_*.ftex"):
                shutil.copy2(ftex_f, tgt_windx / ftex_f.name)
            log(f"  Donor hair ready: {donor_fmdl.name}")

        # Independent donor beard texture
        if job.beard_source_player_id and job.beard_source_player_id != job.base_player_id:
            bid = job.beard_source_player_id
            log(f"[Phase 3] Extracting donor beard texture from CPK player {bid}...")
            b_work = job_dir / "beard_override"
            if b_work.exists():
                shutil.rmtree(b_work)
            self.cpk.extract_player(bid, b_work)
            b_windx = b_work / "Asset" / "model" / "character" / "face" / "real" / bid / "sourceimages" / "#windx11"
            b_png_dir = job_dir / "beard_override_png"
            self.ftex.unpack_all_ftex_to_png(b_windx, b_png_dir)
            b_face_png = self.find_base_face_png(b_png_dir)
            if b_face_png.exists():
                job.beard_override_png = str(b_face_png)
                log(f"  Donor beard texture ready: {b_face_png.name}")

    def _run_blender_script(self, script_name: str, job_json: Path, step: str, log: LogFn) -> None:
        script_path = ROOT_DIR / "blender_scripts" / script_name
        cmd = [
            self.config.blender_exe,
            "--background",
            "--python-exit-code", "1",
            "--python", str(script_path),
            "--",
            "--job", str(job_json),
            "--step", step,
        ]
        log(f"[Blender:{step}] {' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                log(f"  {line}")
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"Blender step '{step}' failed with exit code {proc.returncode}")

    @staticmethod
    def _to_wsl_path(path: Path) -> str:
        s = str(path.resolve())
        if len(s) >= 2 and s[1] == ":":
            drive = s[0].lower()
            rest = s[2:].replace("\\", "/")
            return f"/mnt/{drive}{rest}"
        return s.replace("\\", "/")

    def _run_hrn(self, job_json: Path, log: LogFn) -> None:
        runner = ROOT_DIR / "hrn_runner" / "run_hrn.py"
        if getattr(self.config, "hrn_backend", "wsl") == "wsl":
            wsl_py = self.config.wsl_hrn_python
            wsl_runner = self._to_wsl_path(runner)
            wsl_job = self._to_wsl_path(job_json)
            wsl_prefix = ["wsl.exe", "-d", self.config.wsl_distro, "--"] if self.config.wsl_distro else ["wsl.exe", "--"]
            cmd = [
                *wsl_prefix,
                wsl_py,
                wsl_runner,
                "--job", wsl_job,
                "--win-paths",
            ]
            log(f"[HRN:WSL2] {' '.join(cmd)}")
        else:
            hrn_py = Path(self.config.hrn_python_exe)
            if not hrn_py.exists():
                raise FileNotFoundError(
                    f"HRN Python environment not found at: {hrn_py}\n"
                    "Please complete HRN setup under third_party/HRN/.venv."
                )
            cmd = [str(hrn_py), str(runner), "--job", str(job_json)]
            log(f"[HRN] {' '.join(cmd)}")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                log(f"  {line}")
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"HRN runner failed with exit code {proc.returncode}")

    def _detect_pes_landmarks(self, job: JobConfig, log: LogFn) -> Path:
        """Detect exact 68 2D facial landmarks on the clean Blender ortho front render (fallback: UV texture)."""
        job_dir = Path(job.job_dir)
        ortho_png = job_dir / "pes_ortho_front.png"
        if ortho_png.exists():
            target_img = ortho_png
        else:
            target_img = self.find_base_face_png(job_dir / "base_textures_png")
        out_json = job_dir / "pes_landmarks_2d.json"
        script = ROOT_DIR / "hrn_runner" / "detect_pes_landmarks.py"
        if getattr(self.config, "hrn_backend", "wsl") == "wsl":
            wsl_prefix = ["wsl.exe", "-d", self.config.wsl_distro, "--"] if self.config.wsl_distro else ["wsl.exe", "--"]
            cmd = [
                *wsl_prefix,
                self.config.wsl_hrn_python,
                self._to_wsl_path(script),
                "--image", self._to_wsl_path(target_img),
                "--out", self._to_wsl_path(out_json),
            ]
        else:
            cmd = [self.config.hrn_python_exe, str(script), "--image", str(target_img), "--out", str(out_json)]
        log(f"[PES 68-Landmarks] Detecting on {target_img.name}...")
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                log(f"  {line}")
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"PES landmark detection failed with exit code {proc.returncode}")
        return out_json

    def run_full_pipeline(self, job: JobConfig, log: LogFn = _default_log) -> JobConfig:
        job_dir = Path(job.job_dir)
        job_json = job_dir / "job.json"

        # 1) Extract base player from CPK & unpack FPK/FTEX
        log(f"[1/6] Extracting base player {job.base_player_id} from CPK...")
        base_work = job_dir / "work"
        if base_work.exists():
            shutil.rmtree(base_work)
        self.cpk.extract_player(job.base_player_id, base_work)

        # Rename base player folder to target player ID right away to keep PES path conventions clean
        src_player_dir = base_work / "Asset" / "model" / "character" / "face" / "real" / job.base_player_id
        tgt_player_dir = base_work / "Asset" / "model" / "character" / "face" / "real" / job.target_player_id
        if src_player_dir.resolve() != tgt_player_dir.resolve():
            src_player_dir.rename(tgt_player_dir)

        fpk_path = tgt_player_dir / "#Win" / "face.fpk"
        self.ftex.unpack_fpk(fpk_path)
        windx11_dir = tgt_player_dir / "sourceimages" / "#windx11"
        # Save pristine backup of original base face_nrm.ftex so it is never overwritten
        base_nrm_ftex = windx11_dir / "face_nrm.ftex"
        if base_nrm_ftex.exists():
            shutil.copy2(base_nrm_ftex, job_dir / "base_face_nrm.ftex")
        png_dir = job_dir / "base_textures_png"
        self.ftex.unpack_all_ftex_to_png(windx11_dir, png_dir)
        job.extracted_fpk_path = str(fpk_path)
        self._prepare_hair_and_beard_donors(job, log)
        job.save(job_json)

        # 2) Run HRN (single_view or multi_view)
        log(f"[2/6] Running HRN ({job.resolve_hrn_mode()})...")
        self._run_hrn(job_json, log)
        job = JobConfig.load(job_json)

        # 3) Blender 2.79b: Export base PES face mesh vertices & metadata
        log("[3/6] Exporting base PES face mesh from Blender 2.79b...")
        self._run_blender_script("build_face_pipeline.py", job_json, "export_base", log)
        job = JobConfig.load(job_json)

        # 4) Python 3.11 (numpy/scipy): Exact 68-pt BFM <-> PES UV->3D TPS fitting
        log("[4/6] Detecting 68 PES UV landmarks & computing exact TPS fitting...")
        pes_lm_json = self._detect_pes_landmarks(job, log)
        fitted_json = job_dir / "pes_fitted_vertices.json"
        fit_stats = fit_pes_face_to_hrn(
            pes_base_export_json=Path(job.pes_base_export_json),
            hrn_obj_path=Path(job.hrn_mesh_obj),
            output_fitted_json=fitted_json,
            pes_landmarks_2d_json=pes_lm_json,
            geometry_strength=job.texture_adjustments.geometry_strength,
        )
        job.pes_fitted_vertices_json = str(fitted_json)
        job.save(job_json)
        log(
            f"  Fitted {fit_stats['vertex_count']} verts via {fit_stats['landmark_count']} landmarks "
            f"(lm_res={fit_stats['landmark_mean_residual']:.5f}, "
            f"mean Δ={fit_stats['mean_displacement']:.5f}, max Δ={fit_stats['max_displacement']:.5f})"
        )

        # 5) Blender 2.79b: Apply fitted vertices, align eye/mouth, bake HRN texture, export FMDL & pack FPK
        log("[5/6] Applying mesh, baking UV texture, exporting FMDL in Blender 2.79b...")
        self._run_blender_script("build_face_pipeline.py", job_json, "apply_bake_export", log)
        job = JobConfig.load(job_json)

        # 6) Texture blending/adjustments -> FTEX -> FPK pack -> Output folder
        log("[6/6] Blending texture, converting DDS->FTEX and packing face.fpk...")
        self.repack_texture_and_fpk(job, log=log)
        job = JobConfig.load(job_json)
        log(f"DONE! Output ready: {job.final_fpk_path}")
        return job

    def repack_texture_and_fpk(self, job: JobConfig, log: LogFn = _default_log) -> JobConfig:
        """Fast update: re-apply texture sliders -> FTEX -> copy final output without re-running HRN/Blender."""
        job_dir = Path(job.job_dir)
        job_json = job_dir / "job.json"
        raw_bake = Path(job.pes_raw_bake_png)
        base_face_png = self.find_base_face_png(job_dir / "base_textures_png")
        face_tex_stem = base_face_png.stem
        final_png = job_dir / f"{face_tex_stem}_final.png"
        log(f"  Detected base face diffuse texture: {base_face_png.name} -> {face_tex_stem}.ftex")

        beard_png = Path(job.beard_override_png) if job.beard_override_png else None
        process_baked_face_texture(
            raw_bake_png=raw_bake,
            base_face_png=base_face_png,
            output_png=final_png,
            adjustments=job.texture_adjustments,
            beard_source_png=beard_png,
        )
        job.pes_final_texture_png = str(final_png)

        # Save opaque RGB preview copy so Blender 2.79b open_for_edit.py & viewers show skin clearly
        from PIL import Image
        Image.open(final_png).convert("RGB").save(job_dir / "_preview_final_rgb.png")

        tgt_player_dir = (
            job_dir / "work" / "Asset" / "model" / "character" / "face" / "real" / job.target_player_id
        )
        windx_dir = tgt_player_dir / "sourceimages" / "#windx11"
        # Match existing .ftex filename casing if present (e.g. face_bsm.ftex vs face_bsm_alp.ftex)
        out_ftex = windx_dir / f"{face_tex_stem}.ftex"
        for existing_ftex in windx_dir.glob("*.ftex"):
            if existing_ftex.stem.lower() == face_tex_stem.lower():
                out_ftex = existing_ftex
                break
        self.ftex.png_to_ftex(final_png, out_ftex_path=out_ftex)

        # Optional luminance-preserving Hair Color tint (hair_parts_bsm_alp / hair_bsm_alp)
        hair_hex = getattr(job.texture_adjustments, "hair_color_hex", None)
        hair_str = float(getattr(job.texture_adjustments, "hair_color_strength", 0.0) or 0.0)
        hair_src_dir = (job_dir / "hair_override_png") if (job_dir / "hair_override_png").is_dir() else (job_dir / "base_textures_png")
        hair_src_png = None
        for cand in ("hair_parts_bsm_alp", "hair_bsm_alp", "hair_parts_bsm"):
            for p in hair_src_dir.glob("*.png"):
                if p.stem.lower() == cand:
                    hair_src_png = p
                    break
            if hair_src_png is not None:
                break
        if hair_src_png is not None and hair_hex and hair_str > 1e-4:
            tinted_hair_png = job_dir / f"{hair_src_png.stem}_tinted.png"
            tint_hair_texture(hair_src_png, tinted_hair_png, hair_hex, hair_str)
            out_hair_ftex = windx_dir / f"{hair_src_png.stem}.ftex"
            for ef in windx_dir.glob("*.ftex"):
                if ef.stem.lower() == hair_src_png.stem.lower():
                    out_hair_ftex = ef
                    break
            self.ftex.png_to_ftex(tinted_hair_png, out_ftex_path=out_hair_ftex)
            # Mirror into hair_override_png so 3D preview immediately shows the new hair color!
            ov_dir = job_dir / "hair_override_png"
            ov_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tinted_hair_png, ov_dir / "hair_parts_bsm_alp.png")
            log(f"  Applied hair tint ({hair_hex}, {hair_str * 100:.0f}%) -> {out_hair_ftex.name}")
        elif hair_src_png is not None and (job_dir / "hair_override_png" / f"{hair_src_png.stem}_tinted.png").exists():
            pass

        # IMPORTANT: NEVER overwrite face_nrm.ftex! Always preserve the untouched base
        # player's original Fox Engine face_nrm.ftex to prevent black/sooty in-game shading.
        orig_nrm_backup = job_dir / "base_face_nrm.ftex"
        out_nrm_ftex = tgt_player_dir / "sourceimages" / "#windx11" / "face_nrm.ftex"
        if orig_nrm_backup.exists():
            shutil.copy2(orig_nrm_backup, out_nrm_ftex)
            log("  Preserved original base face_nrm.ftex (overwrite disabled).")

        # Clean temporary .dds files in #windx11 before copying final output
        fpk_xml = tgt_player_dir / "#Win" / "face.fpk.xml"
        packed_fpk = self.ftex.pack_fpk(fpk_xml)

        # Mirror clean deliverable to output/<target_player_id>/
        out_root = Path(job.output_dir)
        out_win = out_root / "#Win"
        out_tex = out_root / "sourceimages" / "#windx11"
        out_win.mkdir(parents=True, exist_ok=True)
        out_tex.mkdir(parents=True, exist_ok=True)

        shutil.copy2(packed_fpk, out_win / "face.fpk")
        fpkd = packed_fpk.with_suffix(".fpkd")
        if fpkd.exists():
            shutil.copy2(fpkd, out_win / "face.fpkd")
        for ftex_file in (tgt_player_dir / "sourceimages" / "#windx11").glob("*.ftex"):
            shutil.copy2(ftex_file, out_tex / ftex_file.name)

        job.final_fpk_path = str(out_win / "face.fpk")
        job.save(job_json)
        log(f"  Updated texture & packed FPK -> {job.final_fpk_path}")
        return job

    def apply_mini_edits_and_pack(self, job: JobConfig, log: LogFn = _default_log) -> JobConfig:
        """Fast save for 3D Mini Editor: applies edited vertices + eye offset -> exports FMDL -> packs FPK."""
        job_json = Path(job.job_dir) / "job.json"
        job.save(job_json)
        log("[MiniEditor] Applying edited vertices & eye offsets in Blender...")
        self._run_blender_script("build_face_pipeline.py", job_json, "apply_edits_export", log)
        job = JobConfig.load(job_json)
        log("[MiniEditor] Repacking final face.fpk...")
        return self.repack_texture_and_fpk(job, log=log)

    def open_in_blender(self, job: JobConfig) -> None:
        job_json = Path(job.job_dir) / "job.json"
        script_path = ROOT_DIR / "blender_scripts" / "open_for_edit.py"
        subprocess.Popen([
            self.config.blender_exe,
            "--python", str(script_path),
            "--",
            "--job", str(job_json),
        ])
