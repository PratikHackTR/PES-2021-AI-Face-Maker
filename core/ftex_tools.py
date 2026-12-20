from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

from core.config import AppConfig


def _run_tool(cmd: list[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Tool failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
    return proc


class FtexToolSuite:
    def __init__(self, config: AppConfig) -> None:
        self.gzs_tool = Path(config.gzs_tool_exe)
        self.ftex_tools = Path(config.ftex_tools_exe)
        self.texconv = Path(config.texconv_exe)

    def unpack_fpk(self, fpk_path: Path) -> Path:
        _run_tool([str(self.gzs_tool), str(fpk_path)], cwd=fpk_path.parent)
        out_dir = fpk_path.with_name(fpk_path.stem + "_fpk")
        if not out_dir.exists():
            raise FileNotFoundError(f"Expected unpacked folder not found: {out_dir}")
        return out_dir

    def pack_fpk(self, fpk_xml_path: Path) -> Path:
        _run_tool([str(self.gzs_tool), str(fpk_xml_path)], cwd=fpk_xml_path.parent)
        fpk_path = fpk_xml_path.with_suffix("")  # removes .xml -> face.fpk
        if not fpk_path.exists():
            raise FileNotFoundError(f"Expected packed FPK not found: {fpk_path}")
        return fpk_path

    def ftex_to_dds(self, ftex_path: Path) -> Path:
        _run_tool([str(self.ftex_tools), str(ftex_path)], cwd=ftex_path.parent)
        dds_path = ftex_path.with_suffix(".dds")
        if not dds_path.exists():
            raise FileNotFoundError(f"Expected DDS output not found: {dds_path}")
        return dds_path

    def dds_to_png(self, dds_path: Path, out_dir: Optional[Path] = None) -> Path:
        target_dir = out_dir or dds_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        # Convert DX10/BC7 DDS to standard RGBA8 PNG for Blender 2.79b & PIL/numpy compatibility
        _run_tool([
            str(self.texconv),
            "-y",
            "-f", "R8G8B8A8_UNORM",
            "-ft", "png",
            "-o", str(target_dir),
            str(dds_path),
        ])
        png_path = target_dir / (dds_path.stem + ".png")
        if not png_path.exists():
            raise FileNotFoundError(f"Expected PNG output not found: {png_path}")
        return png_path

    def png_to_ftex(self, png_path: Path, out_ftex_path: Optional[Path] = None) -> Path:
        work_dir = png_path.parent
        # -sepalpha is CRITICAL for PES face_bsm_alp: alpha=0 is a shader mask, not opacity.
        # Without -sepalpha, mipmap downsampling multiplies skin RGB toward black when zooming out.
        _run_tool([
            str(self.texconv),
            "-y",
            "-m", "0",
            "-sepalpha",
            "-f", "BC7_UNORM",
            "-dx10",
            "-ft", "dds",
            "-o", str(work_dir),
            str(png_path),
        ])
        dds_path = work_dir / (png_path.stem + ".dds")
        if not dds_path.exists():
            raise FileNotFoundError(f"Expected intermediate DDS not found: {dds_path}")

        _run_tool([str(self.ftex_tools), "-f", "0", str(dds_path)], cwd=work_dir)
        ftex_path = dds_path.with_suffix(".ftex")
        if not ftex_path.exists():
            raise FileNotFoundError(f"Expected FTEX output not found: {ftex_path}")

        if out_ftex_path and ftex_path.resolve() != out_ftex_path.resolve():
            out_ftex_path.parent.mkdir(parents=True, exist_ok=True)
            out_ftex_path.write_bytes(ftex_path.read_bytes())
            return out_ftex_path
        return ftex_path

    def unpack_all_ftex_to_png(self, windx11_dir: Path, png_out_dir: Path) -> dict[str, Path]:
        result: dict[str, Path] = {}
        png_out_dir.mkdir(parents=True, exist_ok=True)
        for ftex_path in sorted(windx11_dir.glob("*.ftex")):
            try:
                dds_path = self.ftex_to_dds(ftex_path)
                png_path = self.dds_to_png(dds_path, png_out_dir)
                result[ftex_path.stem] = png_path
            except Exception:
                continue
        return result
