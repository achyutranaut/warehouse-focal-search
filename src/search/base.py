"""Core search result dataclass and planner protocol contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Protocol, runtime_checkable

from src.env.grid_map import Coord, MapVersion

NO_PATH_COST: int = -1
HeuristicFn = Callable[[MapVersion, Coord, Coord], float]


def weight_to_fraction(
    w: float | int | Fraction | tuple[int, int],
) -> tuple[int, int]:
    """Convert a suboptimality weight w >= 1 into an exact reduced integer ratio (w_num, w_den)."""
    if isinstance(w, tuple):
        if len(w) != 2:
            raise ValueError(f"Weight tuple must have length 2, got {w}.")
        w_num, w_den = int(w[0]), int(w[1])
        if w_den <= 0 or w_num < w_den:
            raise ValueError(f"Weight ratio must satisfy w_num >= w_den > 0, got ({w_num}, {w_den}).")
        frac = Fraction(w_num, w_den)
        return frac.numerator, frac.denominator

    if isinstance(w, Fraction):
        if w < 1:
            raise ValueError(f"Weight must be >= 1, got {w}.")
        return w.numerator, w.denominator

    if isinstance(w, int) and not isinstance(w, bool):
        if w < 1:
            raise ValueError(f"Weight must be >= 1, got {w}.")
        return w, 1

    if isinstance(w, float):
        if not math.isfinite(w) or w < 1.0:
            raise ValueError(f"Weight must be finite and >= 1.0, got {w}.")
        frac = Fraction(repr(w))
        return frac.numerator, frac.denominator

    raise TypeError(f"Unsupported weight type: {type(w).__name__}")


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Standardized immutable output contract returned by every planner.

    Costs are exact ``int`` values in ``COST_SCALE = 2`` units (``NO_PATH_COST = -1``
    when ``found=False``). Suboptimality bounds are represented via exact integers
    ``(w_num, w_den)`` and checked via ``cost * w_den <= w_num * optimal_cost`` with
    zero floating-point tolerance.
    """

    found: bool
    path: tuple[Coord, ...]
    cost: int
    expansions: int
    generated: int = 0
    reopenings: int = 0
    runtime_ms: float = 0.0
    preproc_time_ns: int = 0
    inference_calls: int = 0
    inference_ms: float = 0.0
    search_only_ms: float | None = None
    w_num: int = 1
    w_den: int = 1
    planner_name: str = ""
    map_version_id: str = ""
    optimal_cost: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized_path = tuple((int(x), int(y)) for x, y in self.path)
        object.__setattr__(self, "path", normalized_path)

        if not _is_exact_int(self.cost):
            raise ValueError(
                f"SearchResult.cost must be exact int in COST_SCALE units, got {type(self.cost).__name__}."
            )
        if not (_is_exact_int(self.w_num) and _is_exact_int(self.w_den)):
            raise ValueError("w_num and w_den must be exact integers.")
        if self.w_den <= 0 or self.w_num < self.w_den:
            raise ValueError(
                f"Suboptimality weight ratio must satisfy w_num >= w_den > 0, got {self.w_num}/{self.w_den}."
            )

        for count_name, val in (
            ("expansions", self.expansions),
            ("generated", self.generated),
            ("reopenings", self.reopenings),
            ("preproc_time_ns", self.preproc_time_ns),
            ("inference_calls", self.inference_calls),
        ):
            if not _is_exact_int(val) or val < 0:
                raise ValueError(f"SearchResult.{count_name} must be a non-negative int, got {val}.")

        if not math.isfinite(self.runtime_ms) or self.runtime_ms < 0.0:
            raise ValueError(f"runtime_ms must be finite and >= 0, got {self.runtime_ms}.")
        if not math.isfinite(self.inference_ms) or self.inference_ms < 0.0:
            raise ValueError(f"inference_ms must be finite and >= 0, got {self.inference_ms}.")
        if self.search_only_ms is not None and (
            not math.isfinite(self.search_only_ms) or self.search_only_ms < 0.0
        ):
            raise ValueError(
                f"search_only_ms must be finite and >= 0, got {self.search_only_ms}."
            )

        if self.optimal_cost is not None:
            if not _is_exact_int(self.optimal_cost) or (
                self.optimal_cost < 0 and self.optimal_cost != NO_PATH_COST
            ):
                raise ValueError(
                    f"optimal_cost must be int >= 0 or NO_PATH_COST ({NO_PATH_COST}), got {self.optimal_cost}."
                )

        if self.found:
            if len(normalized_path) < 1:
                raise ValueError("SearchResult with found=True must have at least 1 state in path.")
            if self.cost < 0:
                raise ValueError(
                    f"SearchResult with found=True must have cost >= 0, got {self.cost}."
                )
        else:
            if len(normalized_path) != 0:
                raise ValueError("SearchResult with found=False must have an empty path.")
            if self.cost != NO_PATH_COST:
                raise ValueError(
                    f"SearchResult with found=False must have NO_PATH_COST ({NO_PATH_COST}), got {self.cost}."
                )

    @property
    def w(self) -> float:
        """Floating-point view of w_num / w_den."""
        return self.w_num / self.w_den

    def suboptimality_ratio(self, optimal_cost: int | None = None) -> float | None:
        """Return C / C*, or None if no finite optimal reference cost is available."""
        ref = self.optimal_cost if optimal_cost is None else optimal_cost
        if ref is None:
            return None
        if not _is_exact_int(ref) or (ref < 0 and ref != NO_PATH_COST):
            raise ValueError(f"optimal_cost must be int >= 0 or NO_PATH_COST, got {ref}.")
        if not self.found:
            return 1.0 if ref == NO_PATH_COST else math.inf
        if ref == NO_PATH_COST:
            return None
        if ref == 0:
            return 1.0 if self.cost == 0 else math.inf
        return self.cost / ref

    def satisfies_bound(self, optimal_cost: int | None = None) -> bool | None:
        """Check exact integer bound: cost * w_den <= w_num * C* (zero float tolerance)."""
        ref = self.optimal_cost if optimal_cost is None else optimal_cost
        if ref is None:
            return None
        if not _is_exact_int(ref) or (ref < 0 and ref != NO_PATH_COST):
            raise ValueError(f"optimal_cost must be int >= 0 or NO_PATH_COST, got {ref}.")
        if ref == NO_PATH_COST:
            return not self.found
        if not self.found:
            return False
        return self.cost * self.w_den <= self.w_num * ref

    def verify_path_valid(self, grid_map: MapVersion, start: Coord, goal: Coord) -> bool:
        """Verify endpoints, 4-connectivity, traversability, and exact integer path cost."""
        if not self.found:
            return False
        if self.path[0] != start or self.path[-1] != goal:
            return False
        computed_cost = grid_map.path_cost(self.path)
        return computed_cost != NO_PATH_COST and computed_cost == self.cost


@runtime_checkable
class Planner(Protocol):
    """Protocol implemented by all search planners (B1-B6 and ablations)."""

    name: str

    def plan(
        self,
        grid_map: MapVersion,
        start: Coord,
        goal: Coord,
        w_num: int = 1,
        w_den: int = 1,
    ) -> SearchResult:
        """Plan a path from start to goal on grid_map under exact weight w_num / w_den."""
        ...


__all__ = ["HeuristicFn", "NO_PATH_COST", "Planner", "SearchResult", "weight_to_fraction"]
