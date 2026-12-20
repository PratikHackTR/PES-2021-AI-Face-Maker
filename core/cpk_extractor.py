from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Dict, List, Optional, Tuple


# @UTF column storage / type flags
_STORAGE_MASK = 0xF0
_STORAGE_ZERO = 0x10
_STORAGE_CONSTANT = 0x30
_STORAGE_PER_ROW = 0x50

_TYPE_MASK = 0x0F
_TYPE_UINT8 = 0x00
_TYPE_INT8 = 0x01
_TYPE_UINT16 = 0x02
_TYPE_INT16 = 0x03
_TYPE_UINT32 = 0x04
_TYPE_INT32 = 0x05
_TYPE_UINT64 = 0x06
_TYPE_INT64 = 0x07
_TYPE_FLOAT = 0x08
_TYPE_STRING = 0x0A
_TYPE_DATA = 0x0B

_TYPE_STRUCT = {
    _TYPE_UINT8: ("B", 1),
    _TYPE_INT8: ("b", 1),
    _TYPE_UINT16: ("H", 2),
    _TYPE_INT16: ("h", 2),
    _TYPE_UINT32: ("I", 4),
    _TYPE_INT32: ("i", 4),
    _TYPE_UINT64: ("Q", 8),
    _TYPE_INT64: ("q", 8),
    _TYPE_FLOAT: ("f", 4),
    _TYPE_STRING: ("I", 4),
    _TYPE_DATA: ("II", 8),
}


@dataclass(frozen=True)
class CpkFileEntry:
    dir_name: str
    file_name: str
    file_offset: int
    file_size: int
    extract_size: int
    user_id: Optional[int] = None

    @property
    def full_path(self) -> str:
        if self.dir_name:
            return f"{self.dir_name.rstrip('/')}/{self.file_name}"
        return self.file_name

    @property
    def is_compressed(self) -> bool:
        return self.extract_size > self.file_size


def _decrypt_utf(data: bytes) -> bytes:
    """Decrypt CRI XOR-masked @UTF table if needed."""
    if data[:4] == b"@UTF":
        return data
    out = bytearray(len(data))
    m = 0x655F
    t = 0x4115
    for i, b in enumerate(data):
        out[i] = b ^ (m & 0xFF)
        m = (m * t) & 0xFFFFFFFF
    return bytes(out)


def _read_cstr(buf: bytes, offset: int) -> str:
    end = buf.find(b"\x00", offset)
    if end == -1:
        end = len(buf)
    return buf[offset:end].decode("utf-8", errors="replace")


def _parse_utf_table(raw: bytes) -> List[Dict[str, object]]:
    buf = _decrypt_utf(raw)
    if buf[:4] != b"@UTF":
        raise ValueError(f"Invalid @UTF table signature: {buf[:4]!r}")

    table_size = struct.unpack_from(">I", buf, 4)[0]
    rows_offset = struct.unpack_from(">I", buf, 0x08)[0] + 8
    strings_offset = struct.unpack_from(">I", buf, 0x0C)[0] + 8
    data_offset = struct.unpack_from(">I", buf, 0x10)[0] + 8
    _table_name_off = struct.unpack_from(">I", buf, 0x14)[0]
    num_columns = struct.unpack_from(">H", buf, 0x18)[0]
    row_length = struct.unpack_from(">H", buf, 0x1A)[0]
    num_rows = struct.unpack_from(">I", buf, 0x1C)[0]
    _ = table_size

    pos = 0x20
    columns = []
    for _ in range(num_columns):
        flags = buf[pos]
        pos += 1
        name_off = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        col_name = _read_cstr(buf, strings_offset + name_off)
        storage = flags & _STORAGE_MASK
        dtype = flags & _TYPE_MASK
        const_val = None
        if storage == _STORAGE_CONSTANT:
            const_val, pos = _read_typed_value(buf, pos, dtype, strings_offset, data_offset)
        columns.append((col_name, storage, dtype, const_val))

    rows: List[Dict[str, object]] = []
    for r in range(num_rows):
        row_pos = rows_offset + r * row_length
        row: Dict[str, object] = {}
        for col_name, storage, dtype, const_val in columns:
            if storage == _STORAGE_PER_ROW:
                val, row_pos = _read_typed_value(buf, row_pos, dtype, strings_offset, data_offset)
            elif storage == _STORAGE_CONSTANT:
                val = const_val
            else:
                val = 0 if dtype != _TYPE_STRING else ""
            row[col_name] = val
        rows.append(row)
    return rows


def _read_typed_value(
    buf: bytes,
    pos: int,
    dtype: int,
    strings_offset: int,
    data_offset: int,
) -> tuple[object, int]:
    fmt, size = _TYPE_STRUCT[dtype]
    if dtype == _TYPE_STRING:
        str_off = struct.unpack_from(">I", buf, pos)[0]
        return _read_cstr(buf, strings_offset + str_off), pos + size
    if dtype == _TYPE_DATA:
        d_off, d_size = struct.unpack_from(">II", buf, pos)
        return buf[data_offset + d_off : data_offset + d_off + d_size], pos + size
    val = struct.unpack_from(">" + fmt, buf, pos)[0]
    return val, pos + size


def decompress_crilayla(src: bytes) -> bytes:
    """Decompress a CRILAYLA-compressed buffer."""
    if src[:8] != b"CRILAYLA":
        return src
    uncompressed_size = struct.unpack_from("<I", src, 8)[0]
    compressed_header_offset = struct.unpack_from("<I", src, 12)[0]
    header_offset = 0x10 + compressed_header_offset
    if header_offset + 0x100 > len(src):
        raise ValueError("Corrupted CRILAYLA buffer: header out of bounds")

    output = bytearray(uncompressed_size + 0x100)
    # Copy uncompressed 0x100-byte header directly
    output[:0x100] = src[header_offset : header_offset + 0x100]

    bit_pool = 0
    bits_left = 0
    input_end = header_offset - 1
    input_offset = input_end
    output_end = uncompressed_size + 0x100 - 1
    bytes_written = 0

    def get_bits(n: int) -> int:
        nonlocal bit_pool, bits_left, input_offset
        while bits_left < n:
            if input_offset < 0x10:
                raise ValueError("CRILAYLA bit-stream underflow")
            bit_pool = (bit_pool << 8) | src[input_offset]
            input_offset -= 1
            bits_left += 8
        bits_left -= n
        mask = (1 << n) - 1
        return (bit_pool >> bits_left) & mask

    vle_lens = (2, 3, 5, 8)
    while bytes_written < uncompressed_size:
        if get_bits(1) > 0:
            backref_offset = output_end - bytes_written + get_bits(13) + 3
            length = 3
            for bits in vle_lens:
                level = get_bits(bits)
                length += level
                if level != (1 << bits) - 1:
                    break
            else:
                while True:
                    level = get_bits(8)
                    length += level
                    if level != 0xFF:
                        break
            for _ in range(length):
                if bytes_written >= uncompressed_size:
                    break
                output[output_end - bytes_written] = output[backref_offset]
                backref_offset -= 1
                bytes_written += 1
        else:
            output[output_end - bytes_written] = get_bits(8)
            bytes_written += 1

    return bytes(output)


def _read_packet(fp: BinaryIO, offset: int, expected_magic: bytes) -> bytes:
    fp.seek(offset)
    magic = fp.read(4)
    if magic != expected_magic:
        raise ValueError(f"Expected {expected_magic!r} at {offset:#x}, got {magic!r}")
    _unk, pkt_size = struct.unpack("<II", fp.read(8))
    fp.read(4)  # padding / reserved
    return fp.read(pkt_size)


class CpkArchive:
    def __init__(self, cpk_path: str | Path) -> None:
        self.path = Path(cpk_path)
        self.entries: List[CpkFileEntry] = []
        self.content_offset: int = 0
        self.toc_offset: int = 0
        self._load_index()

    def _load_index(self) -> None:
        with self.path.open("rb") as fp:
            header_utf = _read_packet(fp, 0, b"CPK ")
            header_rows = _parse_utf_table(header_utf)
            if not header_rows:
                raise ValueError("Empty CPK header @UTF table")
            hdr = header_rows[0]
            self.toc_offset = int(hdr.get("TocOffset", 0) or 0)
            self.content_offset = int(hdr.get("ContentOffset", 0) or 0)
            base_offset = self.toc_offset if (self.toc_offset and self.toc_offset < self.content_offset) else self.content_offset
            if not base_offset:
                base_offset = 0

            if self.toc_offset == 0:
                raise ValueError("CPK has no TOC offset (unsupported layout)")

            toc_utf = _read_packet(fp, self.toc_offset, b"TOC ")
            toc_rows = _parse_utf_table(toc_utf)

            for row in toc_rows:
                dir_name = str(row.get("DirName", "") or "")
                file_name = str(row.get("FileName", "") or "")
                rel_off = int(row.get("FileOffset", 0) or 0)
                file_size = int(row.get("FileSize", 0) or 0)
                extract_size = int(row.get("ExtractSize", file_size) or file_size)
                user_id = row.get("ID")
                abs_off = rel_off + min(self.toc_offset, self.content_offset) if self.content_offset else rel_off + self.toc_offset
                # In standard CRI CPK: if TocOffset < ContentOffset, FileOffset is relative to TocOffset;
                # otherwise relative to ContentOffset.
                if self.content_offset and self.toc_offset > self.content_offset:
                    abs_off = rel_off + self.content_offset
                elif self.toc_offset:
                    abs_off = rel_off + self.toc_offset
                self.entries.append(
                    CpkFileEntry(
                        dir_name=dir_name,
                        file_name=file_name,
                        file_offset=abs_off,
                        file_size=file_size,
                        extract_size=extract_size,
                        user_id=int(user_id) if user_id is not None else None,
                    )
                )

    def list_player_ids(self) -> List[str]:
        ids = set()
        prefix = "Asset/model/character/face/real/"
        for e in self.entries:
            d = e.dir_name.replace("\\", "/")
            if d.startswith(prefix):
                parts = d.split("/")
                if len(parts) > 5 and parts[5].isdigit():
                    ids.add(parts[5])
        return sorted(ids, key=lambda x: int(x))

    def find_player_entries(self, player_id: str) -> List[CpkFileEntry]:
        pid = str(player_id).strip()
        needle = f"/{pid}/"
        return [
            e for e in self.entries
            if needle in f"/{e.dir_name.strip('/')}/"
        ]

    def read_entry(self, entry: CpkFileEntry) -> bytes:
        with self.path.open("rb") as fp:
            fp.seek(entry.file_offset)
            raw = fp.read(entry.file_size)
        if raw[:8] == b"CRILAYLA":
            return decompress_crilayla(raw)
        return raw

    def extract_player(self, player_id: str, dest_dir: str | Path) -> List[Path]:
        dest = Path(dest_dir)
        matched = self.find_player_entries(player_id)
        if not matched:
            raise FileNotFoundError(f"Player ID {player_id} not found in {self.path.name}")
        extracted: List[Path] = []
        for entry in matched:
            out_path = dest / entry.full_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            data = self.read_entry(entry)
            out_path.write_bytes(data)
            extracted.append(out_path)
        return extracted


class MultiCpkIndex:
    """
    Scans all *.cpk files inside a folder (TOC headers only, zero disk extraction)
    and builds a cached map: player_id -> (cpk_path, fpk_internal_path).
    Persists to cache/cpk_index.json so subsequent launches load instantaneously.
    """

    def __init__(
        self,
        cpk_dir: Optional[str | Path] = None,
        fallback_cpk: Optional[str | Path] = None,
        index_cache_path: Optional[str | Path] = None,
    ) -> None:
        self.cpk_dir = Path(cpk_dir) if cpk_dir else None
        self.fallback_cpk = Path(fallback_cpk) if fallback_cpk else None
        self.index_cache_path = Path(index_cache_path) if index_cache_path else None
        # player_id -> {"cpk_path": str, "fpk_internal_path": str}
        self._index: Dict[str, Dict[str, str]] = {}
        self._scanned_cpks: List[str] = []
        self._archives: Dict[str, CpkArchive] = {}
        self.load_or_build()

    @staticmethod
    def _folder_signature(cpk_files: List[Path]) -> List[Dict[str, object]]:
        sig = []
        for p in cpk_files:
            try:
                st = p.stat()
                sig.append({"name": p.name, "size": int(st.st_size), "mtime": int(st.st_mtime)})
            except OSError:
                continue
        return sig

    def _collect_cpk_files(self) -> List[Path]:
        if self.cpk_dir and self.cpk_dir.is_dir():
            return sorted(
                p for p in self.cpk_dir.iterdir()
                if p.is_file() and p.suffix.lower() == ".cpk"
            )
        if self.fallback_cpk and self.fallback_cpk.is_file():
            return [self.fallback_cpk]
        return []

    def load_or_build(
        self,
        force_rebuild: bool = False,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Dict[str, str]]:
        cpk_files = self._collect_cpk_files()
        root_key = str((self.cpk_dir if (self.cpk_dir and self.cpk_dir.is_dir()) else (self.fallback_cpk or "")).resolve()) if cpk_files else ""
        sig = self._folder_signature(cpk_files)

        if not force_rebuild and self.index_cache_path and self.index_cache_path.exists() and cpk_files:
            try:
                cached = json.loads(self.index_cache_path.read_text(encoding="utf-8"))
                if cached.get("root_key") == root_key and cached.get("signature") == sig:
                    self._index = dict(cached.get("players", {}))
                    self._scanned_cpks = list(cached.get("cpk_files", []))
                    return self._index
            except Exception:
                pass

        self._index = {}
        self._scanned_cpks = []
        self._archives.clear()
        prefix = "Asset/model/character/face/real/"

        for idx, cpk_file in enumerate(cpk_files, 1):
            if progress_cb:
                progress_cb(f"[{idx}/{len(cpk_files)}] CPK taranıyor: {cpk_file.name}")
            try:
                arch = CpkArchive(cpk_file)
            except Exception as exc:
                if progress_cb:
                    progress_cb(f"  Atlandı ({cpk_file.name}): {exc}")
                continue
            self._archives[str(cpk_file)] = arch
            self._scanned_cpks.append(str(cpk_file))
            for e in arch.entries:
                d = e.dir_name.replace("\\", "/")
                if not d.startswith(prefix):
                    continue
                parts = d.split("/")
                if len(parts) <= 5 or not parts[5].isdigit():
                    continue
                pid = parts[5]
                fpk_hint = f"{prefix}{pid}/#Win/face.fpk"
                if e.file_name.lower() == "face.fpk":
                    fpk_hint = e.full_path
                # Keep first hit (or overwrite if current CPK provides an explicit face.fpk)
                if pid not in self._index or e.file_name.lower() == "face.fpk":
                    self._index[pid] = {
                        "cpk_path": str(cpk_file),
                        "fpk_internal_path": fpk_hint,
                    }

        if self.index_cache_path and cpk_files:
            self.index_cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "root_key": root_key,
                "signature": sig,
                "cpk_files": self._scanned_cpks,
                "players": self._index,
            }
            self.index_cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return self._index

    @property
    def cpk_count(self) -> int:
        return len(self._scanned_cpks)

    def list_player_ids(self) -> List[str]:
        return sorted(self._index.keys(), key=lambda x: int(x))

    def has_player(self, player_id: str) -> bool:
        return str(player_id).strip() in self._index

    def get_player_entry(self, player_id: str) -> Optional[Tuple[Path, str]]:
        info = self._index.get(str(player_id).strip())
        if not info:
            return None
        return Path(info["cpk_path"]), info.get("fpk_internal_path", "")

    def _get_archive(self, cpk_path: Path) -> CpkArchive:
        key = str(cpk_path)
        arch = self._archives.get(key)
        if arch is None:
            arch = CpkArchive(cpk_path)
            self._archives[key] = arch
        return arch

    def extract_player(self, player_id: str, dest_dir: str | Path) -> List[Path]:
        pid = str(player_id).strip()
        info = self.get_player_entry(pid)
        if info is None:
            raise FileNotFoundError(
                f"Player ID {pid} not found across {self.cpk_count} indexed CPK file(s)."
            )
        cpk_path, _fpk_rel = info
        arch = self._get_archive(cpk_path)
        return arch.extract_player(pid, dest_dir)
