from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.json"


@dataclass
class AppConfig:
    blender_exe: str
    blender_addons_dir: str
    gzs_tool_exe: str
    ftex_tools_exe: str
    texconv_exe: str
    faceslist_path: str
    cpk_path: str
    hrn_repo_dir: str
    hrn_python_exe: str
    jobs_dir: str
    output_dir: str
    default_base_player_id: str = "100424"
    hrn_backend: str = "wsl"  # "wsl" or "local"
    wsl_distro: str = ""      # empty = system default WSL2 distro
    wsl_hrn_python: str = "/opt/hrn_venv/bin/python"
    cpk_dir: str = ""
    cache_dir: str = ""
    language: str = "tr"

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "AppConfig":
        if not path.exists():
            example = path.with_name("config.example.json")
            if example.exists():
                data = json.loads(example.read_text(encoding="utf-8"))
            else:
                raise FileNotFoundError(f"Config file not found: {path}")
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
        # Ignore unknown future keys gracefully
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        cfg = cls(**valid)
        # Resolve relative paths against project root so repo is 100% portable
        for attr in ("blender_exe", "blender_addons_dir", "gzs_tool_exe", "ftex_tools_exe",
                     "texconv_exe", "faceslist_path", "hrn_repo_dir", "hrn_python_exe",
                     "jobs_dir", "output_dir", "cache_dir"):
            val = getattr(cfg, attr, "")
            if val and not Path(val).is_absolute():
                setattr(cfg, attr, str((ROOT_DIR / val).resolve()))
        if not cfg.cache_dir:
            cfg.cache_dir = str(ROOT_DIR / "cache")
        return cfg

    def save(self, path: Path = CONFIG_PATH) -> None:
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    def ensure_dirs(self) -> None:
        Path(self.jobs_dir).mkdir(parents=True, exist_ok=True)
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        if self.cache_dir:
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
            (Path(self.cache_dir) / "face_previews").mkdir(parents=True, exist_ok=True)
