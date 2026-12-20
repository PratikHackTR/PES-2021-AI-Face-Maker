from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


@dataclass
class TextureAdjustments:
    brightness: float = 0.0       # -1.0 to 1.0
    contrast: float = 1.0         # 0.2 to 2.0
    saturation: float = 1.0       # 0.0 to 2.0
    temperature: float = 0.0      # -1.0 (cool) to 1.0 (warm)
    edge_feather: int = 18        # pixels for neck/boundary blending
    skin_match_strength: float = 0.85  # 0.0 (HRN raw) to 1.0 (exact base neck/skin tone)
    geometry_strength: float = 0.85    # 0.0 to 1.0 likeness weight toward HRN mesh
    delight_strength: float = 0.75     # 0.0 to 1.0 left-right illumination equalization
    sharpen_strength: float = 0.45     # 0.0 to 1.0 subtle unsharp detail recovery
    beard_strength: float = 0.0        # 0.0 to 1.0 beard/stubble blend intensity
    micro_detail_strength: float = 0.35  # 0.0 to 1.0 high-pass pore transfer from base texture
    hair_color_hex: Optional[str] = None
    hair_color_strength: float = 0.0   # 0.0 to 1.0 luminance-preserving hair tint
    beard_color_hex: Optional[str] = None
    beard_color_strength: float = 0.0  # 0.0 to 1.0 luminance-preserving beard tint


@dataclass
class JobConfig:
    job_id: str
    job_dir: str
    base_player_id: str
    target_player_id: str
    front_photo: str
    right_photo: Optional[str] = None
    left_photo: Optional[str] = None
    output_dir: str = ""
    hrn_mode: str = "single_view"  # auto: single_view or multi_view
    texture_adjustments: TextureAdjustments = field(default_factory=TextureAdjustments)

    # Populated during pipeline execution
    extracted_fpk_path: Optional[str] = None
    hrn_mesh_obj: Optional[str] = None
    hrn_texture_png: Optional[str] = None
    hrn_landmarks_json: Optional[str] = None
    pes_base_export_json: Optional[str] = None
    pes_fitted_vertices_json: Optional[str] = None
    pes_raw_bake_png: Optional[str] = None
    pes_raw_normal_png: Optional[str] = None
    pes_final_texture_png: Optional[str] = None
    pes_final_normal_png: Optional[str] = None
    blender_scene_path: Optional[str] = None
    final_fpk_path: Optional[str] = None
    true_mean_delta: Optional[float] = None
    true_max_delta: Optional[float] = None
    eye_user_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    eye_left_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    eye_right_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    head_scale: float = 1.0  # 0.90 to 1.15 proportional head/hair/eye scaling (neck fixed)
    # Phase 3: optional independent hair & beard donor IDs from smkdbfaces.cpk
    hair_source_player_id: Optional[str] = None
    beard_source_player_id: Optional[str] = None
    hair_override_fmdl: Optional[str] = None
    beard_override_png: Optional[str] = None

    def resolve_hrn_mode(self) -> str:
        if self.right_photo or self.left_photo:
            self.hrn_mode = "multi_view"
        else:
            self.hrn_mode = "single_view"
        return self.hrn_mode

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "JobConfig":
        data = json.loads(path.read_text(encoding="utf-8"))
        tex = TextureAdjustments(**data.pop("texture_adjustments", {}))
        return cls(**data, texture_adjustments=tex)
