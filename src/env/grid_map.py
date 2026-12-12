"""Immutable MapVersion representation, integer cost grid, and O(W*H) prefix sums."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Iterator, Sequence

import numpy as np

COST_SCALE: int = 2
Coord = tuple[int, int]  # (x, y) = (col, row), 0 <= x < width, 0 <= y < height
_DIRS_4: tuple[Coord, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


def compute_version_id(
    name: str,
    obstacles: np.ndarray,
    cost_grid: np.ndarray,
    scenario_tag: str = "S0",
) -> str:
    """Return a deterministic short SHA-256 content identifier for a map snapshot."""
    hasher = hashlib.sha256()
    hasher.update(name.encode("utf-8"))
    hasher.update(b"|")
    hasher.update(scenario_tag.encode("utf-8"))
    hasher.update(b"|")
    hasher.update(str(obstacles.shape).encode("ascii"))
    hasher.update(np.ascontiguousarray(obstacles, dtype=np.uint8).tobytes())
    hasher.update(np.ascontiguousarray(cost_grid, dtype=np.int32).tobytes())
    return hasher.hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class MapVersion:
    """Immutable 2D warehouse grid snapshot in exact integer cost space (COST_SCALE = 2).

    Blocked cells have ``obstacles[r, c] == 1`` and ``cost_grid[r, c] == 0``.
    Free cells have ``obstacles[r, c] == 0`` and finite ``int32`` cost ``>= COST_SCALE``.
    Coordinates follow ``(x, y) == (col, row)`` with array indexing ``[y, x] == [r, c]``
    and flat node IDs ``u = r * width + c``.
    """

    version_id: str
    name: str
    width: int
    height: int
    obstacles: np.ndarray
    cost_grid: np.ndarray
    free_cells: int
    scenario_tag: str = "S0"
    parent_version_id: str | None = None

    obs_2d_ps: np.ndarray = field(init=False, repr=False)
    cost_2d_ps: np.ndarray = field(init=False, repr=False)
    obs_row_ps: np.ndarray = field(init=False, repr=False)
    obs_col_ps: np.ndarray = field(init=False, repr=False)
    cost_row_ps: np.ndarray = field(init=False, repr=False)
    cost_col_ps: np.ndarray = field(init=False, repr=False)
    preproc_ns: int = field(init=False)

    obs_flat: np.ndarray = field(init=False, repr=False)
    cost_flat: np.ndarray = field(init=False, repr=False)
    obs_flat_mv: memoryview = field(init=False, repr=False)
    cost_flat_mv: memoryview = field(init=False, repr=False)
    obs_2d_mv: memoryview = field(init=False, repr=False)
    cost_2d_mv: memoryview = field(init=False, repr=False)
    obs_row_mv: memoryview = field(init=False, repr=False)
    obs_col_mv: memoryview = field(init=False, repr=False)
    cost_row_mv: memoryview = field(init=False, repr=False)
    cost_col_mv: memoryview = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.version_id:
            raise ValueError("MapVersion.version_id must be non-empty.")
        if not self.name:
            raise ValueError("MapVersion.name must be non-empty.")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"MapVersion dimensions must be positive, got ({self.width}, {self.height})."
            )

        obs_arr = np.asarray(self.obstacles)
        cost_arr = np.asarray(self.cost_grid)
        expected_shape = (self.height, self.width)
        if obs_arr.shape != expected_shape:
            raise ValueError(
                f"obstacles shape {obs_arr.shape} != expected {expected_shape}."
            )
        if cost_arr.shape != expected_shape:
            raise ValueError(
                f"cost_grid shape {cost_arr.shape} != expected {expected_shape}."
            )
        if obs_arr.dtype != np.uint8:
            raise ValueError(f"obstacles dtype must be uint8, got {obs_arr.dtype}.")
        if cost_arr.dtype != np.int32:
            raise ValueError(f"cost_grid dtype must be int32, got {cost_arr.dtype}.")

        if not np.all((obs_arr == 0) | (obs_arr == 1)):
            raise ValueError("obstacles entries must be strictly binary (0 or 1).")

        obs_copy = np.array(obs_arr, dtype=np.uint8, copy=True)
        cost_copy = np.array(cost_arr, dtype=np.int32, copy=True)

        free_mask = obs_copy == 0
        actual_free = int(np.count_nonzero(free_mask))
        if self.free_cells != actual_free:
            raise ValueError(
                f"free_cells mismatch: declared {self.free_cells}, actual {actual_free}."
            )

        if actual_free > 0:
            free_costs = cost_copy[free_mask]
            if np.any(free_costs < COST_SCALE):
                min_cost = int(np.min(free_costs))
                raise ValueError(
                    f"All free cell costs must be >= COST_SCALE ({COST_SCALE}); found {min_cost}."
                )

        if actual_free < self.width * self.height:
            blocked_costs = cost_copy[~free_mask]
            if np.any(blocked_costs != 0):
                raise ValueError(
                    "All blocked cells (obstacles == 1) must have cost_grid == 0."
                )

        obs_copy.setflags(write=False)
        cost_copy.setflags(write=False)
        object.__setattr__(self, "obstacles", obs_copy)
        object.__setattr__(self, "cost_grid", cost_copy)

        obs_flat = obs_copy.ravel()
        cost_flat = cost_copy.ravel()
        obs_flat.setflags(write=False)
        cost_flat.setflags(write=False)
        object.__setattr__(self, "obs_flat", obs_flat)
        object.__setattr__(self, "cost_flat", cost_flat)
        object.__setattr__(self, "obs_flat_mv", memoryview(obs_flat))
        object.__setattr__(self, "cost_flat_mv", memoryview(cost_flat))

        # O(W * H) precomputation of 2D integral images and 1D row/col prefix sums.
        h, w = self.height, self.width
        t0 = time.perf_counter_ns()

        obs_2d_ps = np.zeros((h + 1, w + 1), dtype=np.int32)
        np.cumsum(obs_copy, axis=0, dtype=np.int32, out=obs_2d_ps[1:, 1:])
        np.cumsum(obs_2d_ps[1:, 1:], axis=1, dtype=np.int32, out=obs_2d_ps[1:, 1:])

        cost_2d_ps = np.zeros((h + 1, w + 1), dtype=np.int64)
        np.cumsum(cost_copy, axis=0, dtype=np.int64, out=cost_2d_ps[1:, 1:])
        np.cumsum(cost_2d_ps[1:, 1:], axis=1, dtype=np.int64, out=cost_2d_ps[1:, 1:])

        obs_row_ps = np.zeros((h, w + 1), dtype=np.int32)
        np.cumsum(obs_copy, axis=1, dtype=np.int32, out=obs_row_ps[:, 1:])

        obs_col_ps = np.zeros((h + 1, w), dtype=np.int32)
        np.cumsum(obs_copy, axis=0, dtype=np.int32, out=obs_col_ps[1:, :])

        cost_row_ps = np.zeros((h, w + 1), dtype=np.int64)
        np.cumsum(cost_copy, axis=1, dtype=np.int64, out=cost_row_ps[:, 1:])

        cost_col_ps = np.zeros((h + 1, w), dtype=np.int64)
        np.cumsum(cost_copy, axis=0, dtype=np.int64, out=cost_col_ps[1:, :])

        preproc_ns = time.perf_counter_ns() - t0

        for arr_name, mv_name, arr in (
            ("obs_2d_ps", "obs_2d_mv", obs_2d_ps),
            ("cost_2d_ps", "cost_2d_mv", cost_2d_ps),
            ("obs_row_ps", "obs_row_mv", obs_row_ps),
            ("obs_col_ps", "obs_col_mv", obs_col_ps),
            ("cost_row_ps", "cost_row_mv", cost_row_ps),
            ("cost_col_ps", "cost_col_mv", cost_col_ps),
        ):
            arr.setflags(write=False)
            object.__setattr__(self, arr_name, arr)
            object.__setattr__(self, mv_name, memoryview(arr.ravel()))
        object.__setattr__(self, "preproc_ns", int(preproc_ns))

    @property
    def traversable(self) -> np.ndarray:
        """Read-only boolean traversability mask (True iff obstacles == 0)."""
        mask = self.obstacles == 0
        mask.setflags(write=False)
        return mask

    @classmethod
    def from_obstacles(
        cls,
        obstacles: np.ndarray,
        cost_grid: np.ndarray | None = None,
        name: str = "grid",
        version_id: str | None = None,
        scenario_tag: str = "S0",
        parent_version_id: str | None = None,
    ) -> MapVersion:
        """Construct an immutable MapVersion from a uint8 binary obstacles grid."""
        obs_arr = np.asarray(obstacles)
        if obs_arr.ndim != 2:
            raise ValueError(f"obstacles must be 2D, got ndim={obs_arr.ndim}.")
        if obs_arr.dtype == np.bool_:
            obs_u8 = obs_arr.astype(np.uint8)
        else:
            if not np.issubdtype(obs_arr.dtype, np.integer):
                raise ValueError(f"obstacles must be integer/bool, got {obs_arr.dtype}.")
            obs_u8 = obs_arr.astype(np.uint8)
        if not np.all((obs_u8 == 0) | (obs_u8 == 1)):
            raise ValueError("obstacles entries must be strictly binary (0 or 1).")

        height, width = obs_u8.shape
        if cost_grid is None:
            costs = np.where(obs_u8 == 0, COST_SCALE, 0).astype(np.int32)
        else:
            cost_raw = np.asarray(cost_grid)
            if not np.issubdtype(cost_raw.dtype, np.integer):
                raise ValueError(
                    f"cost_grid must have integer dtype (int32 scaled by COST_SCALE={COST_SCALE}), "
                    f"got {cost_raw.dtype}."
                )
            costs = cost_raw.astype(np.int32)

        free_cells = int(np.count_nonzero(obs_u8 == 0))
        vid = version_id or compute_version_id(
            name=name,
            obstacles=obs_u8,
            cost_grid=costs,
            scenario_tag=scenario_tag,
        )
        return cls(
            version_id=vid,
            name=name,
            width=width,
            height=height,
            obstacles=obs_u8,
            cost_grid=costs,
            free_cells=free_cells,
            scenario_tag=scenario_tag,
            parent_version_id=parent_version_id,
        )

    @classmethod
    def from_traversable(
        cls,
        traversable: np.ndarray,
        cost_grid: np.ndarray | None = None,
        name: str = "grid",
        version_id: str | None = None,
        scenario_tag: str = "S0",
        parent_version_id: str | None = None,
    ) -> MapVersion:
        """Construct an immutable MapVersion from a boolean traversability grid."""
        trav_arr = np.asarray(traversable)
        if trav_arr.ndim != 2:
            raise ValueError(f"traversable must be 2D, got ndim={trav_arr.ndim}.")
        if trav_arr.dtype != np.bool_:
            trav_arr = trav_arr.astype(np.bool_)
        obs_u8 = (~trav_arr).astype(np.uint8)
        return cls.from_obstacles(
            obstacles=obs_u8,
            cost_grid=cost_grid,
            name=name,
            version_id=version_id,
            scenario_tag=scenario_tag,
            parent_version_id=parent_version_id,
        )

    @classmethod
    def from_multipliers(
        cls,
        obstacles: np.ndarray,
        multipliers: np.ndarray,
        name: str = "grid",
        version_id: str | None = None,
        scenario_tag: str = "S0",
        parent_version_id: str | None = None,
    ) -> MapVersion:
        """Construct MapVersion from float multipliers (must be exact multiples of 1/COST_SCALE)."""
        obs_u8 = np.asarray(obstacles, dtype=np.uint8)
        mult_arr = np.asarray(multipliers, dtype=np.float64)
        if mult_arr.shape != obs_u8.shape:
            raise ValueError(
                f"multipliers shape {mult_arr.shape} != obstacles shape {obs_u8.shape}."
            )
        scaled = mult_arr * COST_SCALE
        rounded = np.rint(scaled)
        free_mask = obs_u8 == 0
        if np.any(np.abs(scaled[free_mask] - rounded[free_mask]) > 1e-9):
            raise ValueError(
                f"Free-cell multipliers must be exact multiples of 1/{COST_SCALE}."
            )
        costs = np.where(free_mask, rounded.astype(np.int32), 0).astype(np.int32)
        return cls.from_obstacles(
            obstacles=obs_u8,
            cost_grid=costs,
            name=name,
            version_id=version_id,
            scenario_tag=scenario_tag,
            parent_version_id=parent_version_id,
        )

    def with_updates(
        self,
        obstacles: np.ndarray | None = None,
        traversable: np.ndarray | None = None,
        cost_grid: np.ndarray | None = None,
        scenario_tag: str | None = None,
        version_id: str | None = None,
    ) -> MapVersion:
        """Return a derived immutable MapVersion snapshot linked to this parent version."""
        if obstacles is not None and traversable is not None:
            raise ValueError("Provide at most one of 'obstacles' or 'traversable'.")

        if obstacles is not None:
            obs_raw = np.asarray(obstacles)
            if obs_raw.shape != (self.height, self.width):
                raise ValueError(
                    f"Updated obstacles shape {obs_raw.shape} != expected {(self.height, self.width)}."
                )
            new_obs = obs_raw.astype(np.uint8)
        elif traversable is not None:
            trav_raw = np.asarray(traversable, dtype=np.bool_)
            if trav_raw.shape != (self.height, self.width):
                raise ValueError(
                    f"Updated traversable shape {trav_raw.shape} != expected {(self.height, self.width)}."
                )
            new_obs = (~trav_raw).astype(np.uint8)
        else:
            new_obs = self.obstacles

        if cost_grid is None:
            # Preserve existing costs on cells staying free; newly freed cells default to COST_SCALE.
            new_costs = np.where(
                new_obs == 0,
                np.where(self.obstacles == 0, self.cost_grid, COST_SCALE),
                0,
            ).astype(np.int32)
        else:
            cost_raw = np.asarray(cost_grid)
            if not np.issubdtype(cost_raw.dtype, np.integer):
                raise ValueError(
                    f"cost_grid must have integer dtype (int32), got {cost_raw.dtype}."
                )
            new_costs = cost_raw.astype(np.int32)

        tag = self.scenario_tag if scenario_tag is None else scenario_tag
        return MapVersion.from_obstacles(
            obstacles=new_obs,
            cost_grid=new_costs,
            name=self.name,
            version_id=version_id,
            scenario_tag=tag,
            parent_version_id=self.version_id,
        )

    def to_index(self, x: int, y: int) -> int:
        """Convert (x, y) = (col, row) to flat index u = y * width + x."""
        return y * self.width + x

    def rc_to_index(self, r: int, c: int) -> int:
        """Convert (row, col) to flat index u = r * width + c."""
        return r * self.width + c

    def to_coord(self, u: int) -> Coord:
        """Convert flat index u to (x, y) = (col, row)."""
        return (u % self.width, u // self.width)

    def to_rc(self, u: int) -> tuple[int, int]:
        """Convert flat index u to (row, col)."""
        return (u // self.width, u % self.width)

    def h_adm(self, u: int, goal: int) -> int:
        """Exact admissible Manhattan heuristic in COST_SCALE units over flat indices."""
        w = self.width
        ru, cu = divmod(u, w)
        rg, cg = divmod(goal, w)
        return COST_SCALE * (abs(ru - rg) + abs(cu - cg))

    def h_adm_coord(self, a: Coord, b: Coord) -> int:
        """Exact admissible Manhattan heuristic in COST_SCALE units over (x, y) coordinates."""
        return COST_SCALE * (abs(a[0] - b[0]) + abs(a[1] - b[1]))

    def in_bounds(self, x: int, y: int) -> bool:
        """Return True iff (x, y) lies inside [0, width) x [0, height)."""
        return 0 <= x < self.width and 0 <= y < self.height

    def is_traversable(self, x: int, y: int) -> bool:
        """Return True iff (x, y) is in bounds and free (obstacles[y, x] == 0)."""
        return self.in_bounds(x, y) and self.obstacles[y, x] == 0

    def step_cost(self, x: int, y: int) -> int:
        """Return exact integer traversal cost for entering cell (x, y) (0 if blocked)."""
        if not self.in_bounds(x, y):
            raise IndexError(
                f"Coordinate ({x}, {y}) out of bounds for {self.width}x{self.height}."
            )
        return int(self.cost_grid[y, x])

    def neighbors4(self, x: int, y: int) -> Iterator[tuple[int, int, int]]:
        """Yield valid 4-connected neighbor tuples (nx, ny, enter_cost)."""
        for dx, dy in _DIRS_4:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.width and 0 <= ny < self.height and self.obstacles[ny, nx] == 0:
                yield nx, ny, int(self.cost_grid[ny, nx])

    def path_cost(self, path: Sequence[Coord]) -> int:
        """Compute exact integer cost of a 4-connected valid path, or -1 if invalid."""
        if not path:
            return -1
        sx, sy = path[0]
        if not self.is_traversable(sx, sy):
            return -1
        total = 0
        px, py = sx, sy
        for nx, ny in path[1:]:
            if abs(nx - px) + abs(ny - py) != 1 or not self.is_traversable(nx, ny):
                return -1
            total += int(self.cost_grid[ny, nx])
            px, py = nx, ny
        return total


__all__ = ["COST_SCALE", "Coord", "MapVersion", "compute_version_id"]
