"""Phase 1 tests: MovingAI map parser, downloaded map assertions, and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from src import PROJECT_ROOT, load_yaml_config
from src.env.grid_map import COST_SCALE
from src.env.movingai_loader import (
    DEFAULT_PHASE1_MAPS,
    load_configured_movingai_map,
    load_movingai_map,
    load_movingai_scen,
    parse_movingai_map,
    parse_movingai_scen,
)


@pytest.mark.parametrize(
    ("map_name", "exp_w", "exp_h", "exp_free"),
    [
        ("warehouse-10-20-10-2-1", 161, 63, 5699),
        ("warehouse-10-20-10-2-2", 170, 84, 9776),
        ("warehouse-20-40-10-2-1", 321, 123, 22599),
    ],
)
def test_downloaded_movingai_maps_match_exact_assertions(
    map_name: str, exp_w: int, exp_h: int, exp_free: int
) -> None:
    assert map_name in DEFAULT_PHASE1_MAPS
    grid = load_configured_movingai_map(map_name)
    assert grid.width == exp_w
    assert grid.height == exp_h
    assert grid.free_cells == exp_free
    assert grid.obstacles.shape == (exp_h, exp_w)
    assert grid.cost_grid.shape == (exp_h, exp_w)
    assert int((grid.cost_grid[grid.obstacles == 0] == COST_SCALE).sum()) == exp_free
    assert int((grid.cost_grid[grid.obstacles == 1] == 0).sum()) == exp_w * exp_h - exp_free
    assert grid.preproc_ns >= 0


def test_movingai_scen_files_parse_cleanly() -> None:
    maps_cfg = load_yaml_config("maps.yaml")["movingai_maps"]
    for map_name in DEFAULT_PHASE1_MAPS:
        even_dir = PROJECT_ROOT / maps_cfg[map_name]["scen_even_dir"]
        scen_files = sorted(even_dir.glob("*.scen"))
        assert len(scen_files) >= 1
        queries = load_movingai_scen(scen_files[0])
        assert len(queries) > 0
        grid = load_configured_movingai_map(map_name)
        for q in queries[:10]:
            assert grid.is_traversable(*q.start)
            assert grid.is_traversable(*q.goal)


def test_movingai_parser_terrain_and_error_handling(tmp_path: Path) -> None:
    sample = "\n".join(
        [
            "type octile",
            "height 3",
            "width 4",
            "map",
            ".G@T",
            "S.WO",
            "....",
        ]
    )
    grid = parse_movingai_map(sample, name="mini", expected_width=4, expected_height=3, expected_free_cells=8)
    assert grid.width == 4
    assert grid.height == 3
    assert grid.free_cells == 8
    assert grid.is_traversable(0, 0) and grid.is_traversable(1, 0)
    assert not grid.is_traversable(2, 0) and not grid.is_traversable(3, 0)
    assert grid.is_traversable(0, 1) and not grid.is_traversable(2, 1)

    with pytest.raises(ValueError, match="Width assertion failed"):
        parse_movingai_map(sample, expected_width=5)
    with pytest.raises(ValueError, match="Height assertion failed"):
        parse_movingai_map(sample, expected_height=2)
    with pytest.raises(ValueError, match="Free-cells assertion failed"):
        parse_movingai_map(sample, expected_free_cells=9)

    bad_char = sample.replace(".G@T", ".X@T")
    with pytest.raises(ValueError, match="Unknown terrain character"):
        parse_movingai_map(bad_char)

    bad_row_width = sample.replace("....", "...")
    with pytest.raises(ValueError, match="width mismatch"):
        parse_movingai_map(bad_row_width)

    bad_row_count = sample + "\n...."
    with pytest.raises(ValueError, match="row count mismatch"):
        parse_movingai_map(bad_row_count)

    with pytest.raises(ValueError, match="missing 'map'"):
        parse_movingai_map("type octile\nheight 2\nwidth 2\n\n\n")

    with pytest.raises(ValueError, match="Invalid MovingAI header line"):
        parse_movingai_map("type octile\nheight 2\nwidth 2\n..\n..\n")

    with pytest.raises(FileNotFoundError):
        load_movingai_map(tmp_path / "missing.map")

    with pytest.raises(ValueError, match="missing 'version'"):
        parse_movingai_scen("bad header\n")
