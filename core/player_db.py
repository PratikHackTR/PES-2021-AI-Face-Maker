from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass(frozen=True)
class PlayerEntry:
    player_id: str
    name: str

    @property
    def label(self) -> str:
        return f"{self.player_id} - {self.name}"


def _faces_file_priority(path: Path) -> tuple[int, str]:
    """
    Order faces*.txt files so newer update lists override older ones:
    faces2627.txt (0) < faces2627up4.txt (4) < faces2627up5.txt (5).
    """
    m = re.search(r"up(\d+)", path.stem, re.IGNORECASE)
    up_num = int(m.group(1)) if m else 0
    return (up_num, path.name.lower())


class PlayerDatabase:
    def __init__(self, faceslist_path: str | Path) -> None:
        self.path = Path(faceslist_path)
        self.loaded_files: List[Path] = []
        self.entries: List[PlayerEntry] = []
        self._by_id: dict[str, PlayerEntry] = {}
        self.load()

    def _discover_files(self) -> List[Path]:
        if self.path.is_dir():
            folder = self.path
        else:
            folder = self.path.parent
        files: List[Path] = []
        if folder.is_dir():
            files = sorted(
                (p for p in folder.iterdir() if p.is_file() and p.name.lower().startswith("faces") and p.suffix.lower() == ".txt"),
                key=_faces_file_priority,
            )
        if not files and self.path.is_file():
            files = [self.path]
        return files

    def load(self) -> None:
        self.entries.clear()
        self._by_id.clear()
        self.loaded_files = self._discover_files()
        for fpath in self.loaded_files:
            for raw_line in fpath.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                if " - " in line:
                    pid, name = line.split(" - ", 1)
                elif "\t" in line:
                    pid, name = line.split("\t", 1)
                else:
                    continue
                pid = pid.strip()
                name = name.strip()
                if not pid.isdigit() or not name:
                    continue
                # Newer files (higher priority) overwrite older entries for the same ID
                self._by_id[pid] = PlayerEntry(player_id=pid, name=name)
        self.entries = [self._by_id[k] for k in sorted(self._by_id.keys(), key=lambda x: int(x))]

    def get(self, player_id: str) -> Optional[PlayerEntry]:
        return self._by_id.get(str(player_id).strip())

    def search(self, query: str, limit: int = 100) -> List[PlayerEntry]:
        q = query.strip().lower()
        if not q:
            return self.entries[:limit]
        results = [
            e for e in self.entries
            if q in e.player_id.lower() or q in e.name.lower()
        ]
        return results[:limit]
