"""MovingAI .map / .scen downloader, parser, and strict load-time assertions."""

from __future__ import annotations

import io
import os
import ssl
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from src import PROJECT_ROOT, load_yaml_config
from src.env.grid_map import MapVersion

_PASSABLE_CHARS = frozenset({".", "G", "S"})
_OBSTACLE_CHARS = frozenset({"@", "O", "T", "W"})

DEFAULT_PHASE1_MAPS: tuple[str, ...] = (
    "warehouse-10-20-10-2-1",
    "warehouse-10-20-10-2-2",
    "warehouse-20-40-10-2-1",
)


@dataclass(frozen=True, slots=True)
class ScenarioQuery:
    """Single problem entry parsed from a MovingAI .scen file."""

    bucket: int
    map_name: str
    width: int
    height: int
    start: tuple[int, int]
    goal: tuple[int, int]
    optimal_length: float


def parse_movingai_map(
    content: str,
    name: str = "movingai",
    expected_width: int | None = None,
    expected_height: int | None = None,
    expected_free_cells: int | None = None,
) -> MapVersion:
    """Parse MovingAI .map ASCII text into an immutable MapVersion with strict assertions."""
    lines = content.splitlines()
    if len(lines) < 5:
        raise ValueError(f"MovingAI map '{name}' too short ({len(lines)} lines).")

    header_idx = 0
    width: int | None = None
    height: int | None = None
    map_type: str | None = None
    found_map_marker = False

    while header_idx < len(lines):
        raw = lines[header_idx].strip()
        header_idx += 1
        if not raw:
            continue
        if raw == "map":
            found_map_marker = True
            break
        parts = raw.split()
        if len(parts) != 2:
            raise ValueError(f"Invalid MovingAI header line in '{name}': {raw!r}")
        key, val = parts[0].lower(), parts[1]
        if key == "type":
            map_type = val
        elif key == "height":
            height = int(val)
        elif key == "width":
            width = int(val)
        else:
            raise ValueError(f"Unknown MovingAI header key '{key}' in '{name}'.")

    if not found_map_marker:
        raise ValueError(f"MovingAI map '{name}' missing 'map' section marker.")
    if map_type is None or height is None or width is None:
        raise ValueError(
            f"MovingAI map '{name}' incomplete header: type={map_type}, width={width}, height={height}."
        )
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid dimensions ({width}, {height}) in '{name}'.")

    grid_lines = [line.rstrip("\r\n") for line in lines[header_idx:] if line.strip() != ""]
    if len(grid_lines) != height:
        raise ValueError(
            f"MovingAI map '{name}' row count mismatch: header height={height}, found {len(grid_lines)} rows."
        )

    obstacles = np.zeros((height, width), dtype=np.uint8)
    for r, row_str in enumerate(grid_lines):
        if len(row_str) != width:
            raise ValueError(
                f"MovingAI map '{name}' row {r} width mismatch: expected {width}, got {len(row_str)}."
            )
        for c, ch in enumerate(row_str):
            if ch in _PASSABLE_CHARS:
                obstacles[r, c] = 0
            elif ch in _OBSTACLE_CHARS:
                obstacles[r, c] = 1
            else:
                raise ValueError(
                    f"Unknown terrain character {ch!r} at ({c}, {r}) in MovingAI map '{name}'."
                )

    grid_map = MapVersion.from_obstacles(obstacles=obstacles, name=name, scenario_tag="S0")

    if expected_width is not None and grid_map.width != expected_width:
        raise ValueError(
            f"Width assertion failed for '{name}': expected {expected_width}, got {grid_map.width}."
        )
    if expected_height is not None and grid_map.height != expected_height:
        raise ValueError(
            f"Height assertion failed for '{name}': expected {expected_height}, got {grid_map.height}."
        )
    if expected_free_cells is not None and grid_map.free_cells != expected_free_cells:
        raise ValueError(
            f"Free-cells assertion failed for '{name}': expected {expected_free_cells}, got {grid_map.free_cells}."
        )

    return grid_map


def load_movingai_map(
    path: Path | str,
    name: str | None = None,
    expected_width: int | None = None,
    expected_height: int | None = None,
    expected_free_cells: int | None = None,
) -> MapVersion:
    """Load and parse a MovingAI .map file with optional strict dimension/free-cell assertions."""
    map_path = Path(path)
    if not map_path.is_file():
        raise FileNotFoundError(f"MovingAI map file not found: {map_path}")
    map_name = name if name is not None else map_path.stem
    content = map_path.read_text(encoding="utf-8")
    return parse_movingai_map(
        content=content,
        name=map_name,
        expected_width=expected_width,
        expected_height=expected_height,
        expected_free_cells=expected_free_cells,
    )


def load_configured_movingai_map(
    map_name: str,
    configs_dir: Path | None = None,
    root_dir: Path | None = None,
) -> MapVersion:
    """Load a MovingAI map listed in configs/maps.yaml and enforce its exact assertions."""
    maps_cfg = load_yaml_config("maps.yaml", configs_dir=configs_dir)
    specs = maps_cfg.get("movingai_maps", {})
    if map_name not in specs:
        raise KeyError(f"Unknown MovingAI map '{map_name}' in maps.yaml.")
    spec = specs[map_name]
    base_root = root_dir if root_dir is not None else PROJECT_ROOT
    map_path = base_root / spec["path"]
    return load_movingai_map(
        path=map_path,
        name=map_name,
        expected_width=int(spec["width"]),
        expected_height=int(spec["height"]),
        expected_free_cells=int(spec["free_cells"]),
    )


def parse_movingai_scen(content: str) -> list[ScenarioQuery]:
    """Parse a MovingAI .scen file into ScenarioQuery entries."""
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines or not lines[0].startswith("version"):
        raise ValueError("Invalid MovingAI .scen file: missing 'version' header.")

    queries: list[ScenarioQuery] = []
    for idx, line in enumerate(lines[1:], start=2):
        parts = line.split()
        if len(parts) != 9:
            raise ValueError(f"Malformed .scen row at line {idx}: {line!r}")
        queries.append(
            ScenarioQuery(
                bucket=int(parts[0]),
                map_name=parts[1],
                width=int(parts[2]),
                height=int(parts[3]),
                start=(int(parts[4]), int(parts[5])),
                goal=(int(parts[6]), int(parts[7])),
                optimal_length=float(parts[8]),
            )
        )
    return queries


def load_movingai_scen(path: Path | str) -> list[ScenarioQuery]:
    """Load a MovingAI .scen file from disk."""
    scen_path = Path(path)
    if not scen_path.is_file():
        raise FileNotFoundError(f"MovingAI .scen file not found: {scen_path}")
    return parse_movingai_scen(scen_path.read_text(encoding="utf-8"))


def _build_ssl_context() -> ssl.SSLContext:
    """Create a verified SSL context, falling back to system CA bundle on macOS if needed."""
    paths = ssl.get_default_verify_paths()
    if paths.cafile is None and paths.capath is None:
        for candidate in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt"):
            if os.path.isfile(candidate):
                return ssl.create_default_context(cafile=candidate)
    return ssl.create_default_context()


def _fetch_bytes(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "warehouse-focal-search/0.1 (research benchmark loader)"},
    )
    ctx = _build_ssl_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        return resp.read()


def _download_map_file(url: str, dest_path: Path, force: bool = False, timeout: float = 30.0) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file() and not force:
        return dest_path
    data = _fetch_bytes(url, timeout=timeout)
    if url.endswith(".zip") or data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            members = [m for m in zf.namelist() if m.endswith(".map") and not m.startswith("__MACOSX")]
            if not members:
                raise ValueError(f"Archive from {url} contains no .map entry.")
            target_member = next((m for m in members if Path(m).name == dest_path.name), members[0])
            payload = zf.read(target_member)
    else:
        payload = data
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    tmp_path.write_bytes(payload)
    tmp_path.replace(dest_path)
    return dest_path


def _download_scen_archive(url: str, dest_dir: Path, force: bool = False, timeout: float = 30.0) -> list[Path]:
    if dest_dir.is_dir() and not force:
        existing = sorted(dest_dir.glob("*.scen"))
        if existing:
            return existing
    dest_dir.mkdir(parents=True, exist_ok=True)
    data = _fetch_bytes(url, timeout=timeout)
    extracted: list[Path] = []
    if url.endswith(".zip") or data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for member in zf.namelist():
                if not member.endswith(".scen") or member.startswith("__MACOSX"):
                    continue
                out_path = dest_dir / Path(member).name
                tmp_path = out_path.with_suffix(".scen.tmp")
                tmp_path.write_bytes(zf.read(member))
                tmp_path.replace(out_path)
                extracted.append(out_path)
    else:
        out_path = dest_dir / Path(url).name
        tmp_path = out_path.with_suffix(".scen.tmp")
        tmp_path.write_bytes(data)
        tmp_path.replace(out_path)
        extracted.append(out_path)
    if not extracted:
        raise ValueError(f"Scenario archive from {url} produced no .scen files.")
    return sorted(extracted)


def download_movingai_map(
    map_name: str,
    download_scens: bool = True,
    force: bool = False,
    configs_dir: Path | None = None,
    root_dir: Path | None = None,
) -> MapVersion:
    """Download a configured MovingAI map (and optional .scen files) and verify assertions."""
    maps_cfg = load_yaml_config("maps.yaml", configs_dir=configs_dir)
    specs = maps_cfg.get("movingai_maps", {})
    if map_name not in specs:
        raise KeyError(f"Unknown MovingAI map '{map_name}' in maps.yaml.")
    spec = specs[map_name]
    base_root = root_dir if root_dir is not None else PROJECT_ROOT

    map_dest = base_root / spec["path"]
    _download_map_file(str(spec["url"]), map_dest, force=force)

    if download_scens:
        for dir_key, url_key in (
            ("scen_even_dir", "scen_even_url"),
            ("scen_random_dir", "scen_random_url"),
        ):
            if dir_key in spec and url_key in spec:
                _download_scen_archive(str(spec[url_key]), base_root / spec[dir_key], force=force)

    return load_movingai_map(
        path=map_dest,
        name=map_name,
        expected_width=int(spec["width"]),
        expected_height=int(spec["height"]),
        expected_free_cells=int(spec["free_cells"]),
    )


def download_all_movingai_maps(
    map_names: Sequence[str] | None = None,
    download_scens: bool = True,
    force: bool = False,
    configs_dir: Path | None = None,
    root_dir: Path | None = None,
) -> dict[str, MapVersion]:
    """Download and verify a sequence of MovingAI maps (defaults to Phase 1 warehouse maps)."""
    targets = tuple(map_names) if map_names is not None else DEFAULT_PHASE1_MAPS
    return {
        name: download_movingai_map(
            map_name=name,
            download_scens=download_scens,
            force=force,
            configs_dir=configs_dir,
            root_dir=root_dir,
        )
        for name in targets
    }


__all__ = [
    "DEFAULT_PHASE1_MAPS",
    "ScenarioQuery",
    "download_all_movingai_maps",
    "download_movingai_map",
    "load_configured_movingai_map",
    "load_movingai_map",
    "load_movingai_scen",
    "parse_movingai_map",
    "parse_movingai_scen",
]
