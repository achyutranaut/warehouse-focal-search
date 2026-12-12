"""Dynamic warehouse perturbation scenarios (S0-S4) and stratified instance generation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from src.env.grid_map import COST_SCALE, Coord, MapVersion

VALID_SCENARIOS: tuple[str, ...] = ("S0", "S1", "S2", "S3", "S4")
DEFAULT_K_SWEEP: tuple[float, ...] = (0.01, 0.05, 0.10)
S2_MULTIPLIERS: tuple[float, ...] = (1.5, 2.0, 4.0)
S1_SEGMENT_LENGTHS: tuple[int, ...] = (5, 10, 20)


@dataclass(frozen=True, slots=True)
class DynamicEventResult:
    """Immutable snapshot and audit metadata produced by a dynamic scenario step."""

    map_version: MapVersion
    scenario: str
    k_target: float
    changed_cells: int
    changed_fraction: float
    events_applied: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StratifiedInstance:
    """Single start/goal benchmark query annotated with distance stratum and reachability."""

    start: Coord
    goal: Coord
    stratum: str
    manhattan_cells: int
    reachable: bool


@dataclass(frozen=True, slots=True)
class StratifiedInstanceBatch:
    """Stratified query set with recorded pre-filter reachability statistics."""

    instances: tuple[StratifiedInstance, ...]
    total_attempted: int
    unreachable_count: int
    unreachable_rate: float
    strata_counts: dict[str, int]


def _protected_mask(grid_map: MapVersion, protected_cells: set[Coord] | None) -> np.ndarray:
    mask = np.zeros((grid_map.height, grid_map.width), dtype=np.bool_)
    if protected_cells:
        for x, y in protected_cells:
            if grid_map.in_bounds(x, y):
                mask[y, x] = True
    return mask


def is_reachable_bfs(grid_map: MapVersion, start: Coord, goal: Coord) -> bool:
    """Verify exact 4-connected reachability between start and goal on grid_map."""
    sx, sy = start
    gx, gy = goal
    if not (grid_map.is_traversable(sx, sy) and grid_map.is_traversable(gx, gy)):
        return False
    if start == goal:
        return True
    w, h = grid_map.width, grid_map.height
    obs = grid_map.obstacles
    visited = np.zeros((h, w), dtype=np.bool_)
    visited[sy, sx] = True
    q: deque[tuple[int, int]] = deque([(sy, sx)])
    while q:
        r, c = q.popleft()
        for nr, nc in ((r, c + 1), (r, c - 1), (r + 1, c), (r - 1, c)):
            if 0 <= nr < h and 0 <= nc < w and obs[nr, nc] == 0 and not visited[nr, nc]:
                if nr == gy and nc == gx:
                    return True
                visited[nr, nc] = True
                q.append((nr, nc))
    return False


def _validate_k(k: float) -> None:
    if not (0.0 <= k <= 1.0):
        raise ValueError(f"Perturbation fraction k must be in [0.0, 1.0], got {k}.")


def apply_s0_static(grid_map: MapVersion) -> DynamicEventResult:
    """S0: Static control (no modifications, unit COST_SCALE on all free cells)."""
    return DynamicEventResult(
        map_version=grid_map.with_updates(scenario_tag="S0"),
        scenario="S0",
        k_target=0.0,
        changed_cells=0,
        changed_fraction=0.0,
        events_applied=0,
    )


def apply_s1_blocked_aisles(
    grid_map: MapVersion,
    k: float = 0.05,
    seed: int = 0,
    segment_lengths: Sequence[int] = S1_SEGMENT_LENGTHS,
    num_events: int | None = None,
    protected_cells: set[Coord] | None = None,
) -> DynamicEventResult:
    """S1: Inject 1-5 blocked aisle segments (length in {5, 10, 20}) up to k * free_cells."""
    _validate_k(k)
    if grid_map.free_cells == 0 or k == 0.0:
        return DynamicEventResult(grid_map.with_updates(scenario_tag="S1"), "S1", k, 0, 0.0, 0)

    rng = np.random.default_rng(seed)
    obs = grid_map.obstacles.copy()
    costs = grid_map.cost_grid.copy()
    prot = _protected_mask(grid_map, protected_cells)
    h, w = obs.shape

    budget = max(1, int(round(k * grid_map.free_cells)))
    target_events = int(rng.integers(1, 6)) if num_events is None else max(1, int(num_events))

    free_ys, free_xs = np.where((obs == 0) & (~prot))
    if len(free_xs) == 0:
        return DynamicEventResult(grid_map.with_updates(scenario_tag="S1"), "S1", k, 0, 0.0, 0)

    blocked_total = 0
    events_done = 0
    seg_choices = [int(s) for s in segment_lengths if int(s) >= 1]
    attempts = 0
    max_attempts = max(40, target_events * 15)

    # First ensure we execute up to target_events segments; if budget still permits and < target_events, keep going.
    while blocked_total < budget and attempts < max_attempts:
        if events_done >= target_events and blocked_total >= max(1, budget // 2):
            break
        attempts += 1
        pick = int(rng.integers(0, len(free_xs)))
        sr, sc = int(free_ys[pick]), int(free_xs[pick])
        seg_len = min(int(seg_choices[int(rng.integers(0, len(seg_choices)))]), budget - blocked_total)
        horizontal = bool(rng.integers(0, 2))
        dr, dc = (0, 1) if horizontal else (1, 0)
        if rng.random() < 0.5:
            dr, dc = -dr, -dc

        placed_this_seg = 0
        for step in range(seg_len):
            rr = sr + step * dr
            cc = sc + step * dc
            if not (0 <= rr < h and 0 <= cc < w):
                break
            if obs[rr, cc] == 1 or prot[rr, cc]:
                continue
            obs[rr, cc] = 1
            costs[rr, cc] = 0
            blocked_total += 1
            placed_this_seg += 1
            if blocked_total >= budget:
                break
        if placed_this_seg > 0:
            events_done += 1

    updated = grid_map.with_updates(obstacles=obs, cost_grid=costs, scenario_tag="S1")
    return DynamicEventResult(
        map_version=updated,
        scenario="S1",
        k_target=k,
        changed_cells=blocked_total,
        changed_fraction=blocked_total / max(1, grid_map.free_cells),
        events_applied=events_done,
    )


def relax_s1_segments(
    current_map: MapVersion,
    base_map: MapVersion,
    coords_to_unblock: Sequence[Coord],
) -> MapVersion:
    """Restore previously blocked cells back to free traversable state at base cost >= COST_SCALE."""
    obs = current_map.obstacles.copy()
    costs = current_map.cost_grid.copy()
    for x, y in coords_to_unblock:
        if current_map.in_bounds(x, y) and base_map.obstacles[y, x] == 0:
            obs[y, x] = 0
            costs[y, x] = max(COST_SCALE, int(base_map.cost_grid[y, x]))
    return current_map.with_updates(obstacles=obs, cost_grid=costs, scenario_tag=current_map.scenario_tag)


def apply_s2_hotspots(
    grid_map: MapVersion,
    k: float = 0.05,
    seed: int = 0,
    multipliers: Sequence[float] = S2_MULTIPLIERS,
    relax_fraction: float = 0.0,
) -> DynamicEventResult:
    """S2: Inject rectangular congestion zones with exact COST_SCALE multipliers (>= 1.0)."""
    _validate_k(k)
    if grid_map.free_cells == 0 or k == 0.0:
        return DynamicEventResult(grid_map.with_updates(scenario_tag="S2"), "S2", k, 0, 0.0, 0)

    rng = np.random.default_rng(seed)
    obs = grid_map.obstacles
    costs = grid_map.cost_grid.copy()
    h, w = obs.shape

    # Optional relaxation of previously elevated cells back down to 1.0x (COST_SCALE = 2).
    if relax_fraction > 0.0:
        elev_ys, elev_xs = np.where((obs == 0) & (costs > COST_SCALE))
        if len(elev_xs) > 0:
            n_relax = max(1, int(round(relax_fraction * len(elev_xs))))
            chosen = rng.choice(len(elev_xs), size=min(n_relax, len(elev_xs)), replace=False)
            for idx in chosen:
                costs[int(elev_ys[idx]), int(elev_xs[idx])] = COST_SCALE

    budget = max(1, int(round(k * grid_map.free_cells)))
    free_ys, free_xs = np.where(obs == 0)
    if len(free_xs) == 0:
        return DynamicEventResult(grid_map.with_updates(scenario_tag="S2"), "S2", k, 0, 0.0, 0)

    int_mults = [int(round(float(m) * COST_SCALE)) for m in multipliers]
    for m_int in int_mults:
        if m_int < COST_SCALE:
            raise ValueError(f"All congestion multipliers must be >= 1.0 (cost >= {COST_SCALE}), got {m_int}.")

    modified = np.zeros((h, w), dtype=np.bool_)
    modified_cnt = 0
    zones = 0
    attempts = 0
    max_attempts = 80

    while modified_cnt < budget and attempts < max_attempts:
        attempts += 1
        pick = int(rng.integers(0, len(free_xs)))
        cr, cc = int(free_ys[pick]), int(free_xs[pick])
        zh = int(rng.integers(3, 10))
        zw = int(rng.integers(3, 10))
        r0 = max(0, cr - zh // 2)
        r1 = min(h - 1, r0 + zh - 1)
        c0 = max(0, cc - zw // 2)
        c1 = min(w - 1, c0 + zw - 1)
        zone_cost = int(int_mults[int(rng.integers(0, len(int_mults)))])

        zone_changed = False
        for rr in range(r0, r1 + 1):
            for cc2 in range(c0, c1 + 1):
                if obs[rr, cc2] == 0 and not modified[rr, cc2]:
                    costs[rr, cc2] = zone_cost
                    modified[rr, cc2] = True
                    modified_cnt += 1
                    zone_changed = True
                    if modified_cnt >= budget:
                        break
            if modified_cnt >= budget:
                break
        if zone_changed:
            zones += 1

    updated = grid_map.with_updates(cost_grid=costs, scenario_tag="S2")
    return DynamicEventResult(
        map_version=updated,
        scenario="S2",
        k_target=k,
        changed_cells=modified_cnt,
        changed_fraction=modified_cnt / max(1, grid_map.free_cells),
        events_applied=zones,
    )


def apply_s3_moving_blockers(
    grid_map: MapVersion,
    k: float = 0.05,
    seed: int = 0,
    blocker_count_range: tuple[int, int] = (5, 20),
    walk_steps: int = 6,
    protected_cells: set[Coord] | None = None,
    previous_blockers: Sequence[Coord] | None = None,
) -> DynamicEventResult:
    """S3: Random-walk j=5..20 moving blocker cells; previous positions revert to COST_SCALE."""
    _validate_k(k)
    if grid_map.free_cells == 0 or k == 0.0:
        return DynamicEventResult(grid_map.with_updates(scenario_tag="S3"), "S3", k, 0, 0.0, 0)

    rng = np.random.default_rng(seed)
    obs = grid_map.obstacles.copy()
    costs = grid_map.cost_grid.copy()
    prot = _protected_mask(grid_map, protected_cells)
    h, w = obs.shape

    # Restore previous moving blockers cleanly to base traversable cost = COST_SCALE (never < 2).
    if previous_blockers:
        for bx, by in previous_blockers:
            if 0 <= by < h and 0 <= bx < w:
                obs[by, bx] = 0
                costs[by, bx] = COST_SCALE

    free_ys, free_xs = np.where((obs == 0) & (~prot))
    if len(free_xs) == 0:
        return DynamicEventResult(grid_map.with_updates(scenario_tag="S3"), "S3", k, 0, 0.0, 0)

    j_min, j_max = blocker_count_range
    budget = max(1, int(round(k * grid_map.free_cells)))
    j_target = min(int(rng.integers(j_min, j_max + 1)), budget, len(free_xs))

    start_indices = rng.choice(len(free_xs), size=j_target, replace=False)
    positions: list[Coord] = [(int(free_xs[idx]), int(free_ys[idx])) for idx in start_indices]

    # Random walk each blocker over walk_steps; final occupied positions + optional wake footprint stay <= budget.
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1), (0, 0))
    for _ in range(max(1, walk_steps)):
        new_positions: list[Coord] = []
        occupied_set = set(positions)
        for x, y in positions:
            dx, dy = dirs[int(rng.integers(0, len(dirs)))]
            nx, ny = x + dx, y + dy
            if (
                0 <= nx < w
                and 0 <= ny < h
                and obs[ny, nx] == 0
                and not prot[ny, nx]
                and (nx, ny) not in occupied_set
            ):
                occupied_set.discard((x, y))
                occupied_set.add((nx, ny))
                new_positions.append((nx, ny))
            else:
                new_positions.append((x, y))
        positions = new_positions

    changed = 0
    for bx, by in positions:
        if obs[by, bx] == 0 and not prot[by, bx]:
            obs[by, bx] = 1
            costs[by, bx] = 0
            changed += 1

    # Add transient wake-zone congestion around blockers (cost >= COST_SCALE) up to budget.
    wake_cost = int(2 * COST_SCALE)  # 2.0x multiplier -> 4
    for bx, by in positions:
        if changed >= budget:
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            wx, wy = bx + dx, by + dy
            if 0 <= wx < w and 0 <= wy < h and obs[wy, wx] == 0 and costs[wy, wx] < wake_cost:
                costs[wy, wx] = wake_cost
                changed += 1
                if changed >= budget:
                    break

    updated = grid_map.with_updates(obstacles=obs, cost_grid=costs, scenario_tag="S3")
    return DynamicEventResult(
        map_version=updated,
        scenario="S3",
        k_target=k,
        changed_cells=changed,
        changed_fraction=changed / max(1, grid_map.free_cells),
        events_applied=len(positions),
        metadata={"blocker_positions": tuple(positions), "num_blockers": len(positions)},
    )


def apply_s4_mixed(
    grid_map: MapVersion,
    k: float = 0.05,
    seed: int = 0,
    protected_cells: set[Coord] | None = None,
) -> DynamicEventResult:
    """S4: Mixed disruptions combining S1 blocked aisles + S2 hotspots + S3 moving blockers."""
    _validate_k(k)
    if grid_map.free_cells == 0 or k == 0.0:
        return DynamicEventResult(grid_map.with_updates(scenario_tag="S4"), "S4", k, 0, 0.0, 0)

    k_s1 = 0.35 * k
    k_s2 = 0.40 * k
    k_s3 = max(0.0, k - k_s1 - k_s2)

    res1 = apply_s1_blocked_aisles(
        grid_map, k=k_s1, seed=seed + 101, num_events=1, protected_cells=protected_cells
    )
    res2 = apply_s2_hotspots(res1.map_version, k=k_s2, seed=seed + 202)
    res3 = apply_s3_moving_blockers(
        res2.map_version,
        k=k_s3,
        seed=seed + 303,
        blocker_count_range=(5, 12),
        walk_steps=5,
        protected_cells=protected_cells,
    )
    final_map = res3.map_version.with_updates(scenario_tag="S4")
    total_changed = res1.changed_cells + res2.changed_cells + res3.changed_cells
    total_events = res1.events_applied + res2.events_applied + res3.events_applied
    return DynamicEventResult(
        map_version=final_map,
        scenario="S4",
        k_target=k,
        changed_cells=total_changed,
        changed_fraction=total_changed / max(1, grid_map.free_cells),
        events_applied=total_events,
        metadata={
            "s1_changed": res1.changed_cells,
            "s2_changed": res2.changed_cells,
            "s3_changed": res3.changed_cells,
            "blocker_positions": res3.metadata.get("blocker_positions", ()),
        },
    )


def apply_dynamic_scenario(
    grid_map: MapVersion,
    scenario: str,
    k: float = 0.05,
    seed: int = 0,
    protected_cells: set[Coord] | None = None,
) -> DynamicEventResult:
    """Dispatch S0-S4 dynamic perturbation scenario on grid_map."""
    sc = scenario.upper()
    if sc == "S0":
        return apply_s0_static(grid_map)
    if sc == "S1":
        return apply_s1_blocked_aisles(grid_map, k=k, seed=seed, protected_cells=protected_cells)
    if sc == "S2":
        return apply_s2_hotspots(grid_map, k=k, seed=seed)
    if sc == "S3":
        return apply_s3_moving_blockers(grid_map, k=k, seed=seed, protected_cells=protected_cells)
    if sc == "S4":
        return apply_s4_mixed(grid_map, k=k, seed=seed, protected_cells=protected_cells)
    raise ValueError(f"Unknown scenario '{scenario}'; expected one of {VALID_SCENARIOS}.")


def generate_stratified_instances(
    grid_map: MapVersion,
    count_per_stratum: int = 10,
    seed: int = 0,
    ensure_reachable: bool = True,
    max_attempts_multiplier: int = 30,
) -> StratifiedInstanceBatch:
    """Generate start/goal pairs stratified by Manhattan distance with BFS reachability tracking."""
    if count_per_stratum < 1:
        raise ValueError(f"count_per_stratum must be >= 1, got {count_per_stratum}.")

    rng = np.random.default_rng(seed)
    free_ys, free_xs = np.where(grid_map.obstacles == 0)
    n_free = len(free_xs)
    if n_free < 2:
        return StratifiedInstanceBatch(
            instances=(),
            total_attempted=0,
            unreachable_count=0,
            unreachable_rate=0.0,
            strata_counts={"short": 0, "medium": 0, "long": 0},
        )

    max_span = max(3, grid_map.width + grid_map.height - 2)
    short_lo, short_hi = max(2, int(0.08 * max_span)), max(4, int(0.28 * max_span))
    med_lo, med_hi = short_hi + 1, max(short_hi + 3, int(0.55 * max_span))
    long_lo = med_hi + 1

    def classify_stratum(dist: int) -> str | None:
        if short_lo <= dist <= short_hi:
            return "short"
        if med_lo <= dist <= med_hi:
            return "medium"
        if dist >= long_lo:
            return "long"
        return None

    buckets: dict[str, list[StratifiedInstance]] = {"short": [], "medium": [], "long": []}
    seen_pairs: set[tuple[Coord, Coord]] = set()
    attempted = 0
    unreachable = 0
    max_attempts = count_per_stratum * 3 * max_attempts_multiplier

    while (
        any(len(v) < count_per_stratum for v in buckets.values())
        and attempted < max_attempts
    ):
        i, j = rng.integers(0, n_free, size=2)
        if i == j:
            continue
        start = (int(free_xs[i]), int(free_ys[i]))
        goal = (int(free_xs[j]), int(free_ys[j]))
        if (start, goal) in seen_pairs:
            continue

        dist = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
        stratum = classify_stratum(dist)
        if stratum is None or len(buckets[stratum]) >= count_per_stratum:
            continue

        seen_pairs.add((start, goal))
        attempted += 1
        reachable = is_reachable_bfs(grid_map, start, goal)
        if not reachable:
            unreachable += 1
            if ensure_reachable:
                continue

        buckets[stratum].append(
            StratifiedInstance(
                start=start,
                goal=goal,
                stratum=stratum,
                manhattan_cells=dist,
                reachable=reachable,
            )
        )

    all_instances = tuple(buckets["short"] + buckets["medium"] + buckets["long"])
    strata_counts = {k_name: len(v) for k_name, v in buckets.items()}
    unreachable_rate = (unreachable / attempted) if attempted > 0 else 0.0
    return StratifiedInstanceBatch(
        instances=all_instances,
        total_attempted=attempted,
        unreachable_count=unreachable,
        unreachable_rate=unreachable_rate,
        strata_counts=strata_counts,
    )


__all__ = [
    "DEFAULT_K_SWEEP",
    "DynamicEventResult",
    "S1_SEGMENT_LENGTHS",
    "S2_MULTIPLIERS",
    "StratifiedInstance",
    "StratifiedInstanceBatch",
    "VALID_SCENARIOS",
    "apply_dynamic_scenario",
    "apply_s0_static",
    "apply_s1_blocked_aisles",
    "apply_s2_hotspots",
    "apply_s3_moving_blockers",
    "apply_s4_mixed",
    "generate_stratified_instances",
    "is_reachable_bfs",
    "relax_s1_segments",
]
