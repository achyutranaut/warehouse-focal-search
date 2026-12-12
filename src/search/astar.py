"""Baseline search planners: B1 (A*), B2 (Weighted A*), B3 (GBFS), and Backward Dijkstra."""

from __future__ import annotations

import heapq
import time

import numpy as np

from src.env.grid_map import COST_SCALE, Coord, MapVersion
from src.search.base import NO_PATH_COST, SearchResult, weight_to_fraction

_INF_G: int = 1 << 60


def _reconstruct_path_and_cost(
    parent: list[int],
    start_u: int,
    goal_u: int,
    width: int,
    cost_mv: memoryview,
) -> tuple[tuple[Coord, ...], int]:
    coords: list[Coord] = []
    total_cost = 0
    cur = goal_u
    while cur != -1:
        r, c = divmod(cur, width)
        coords.append((c, r))
        if cur == start_u:
            break
        total_cost += cost_mv[cur]
        cur = parent[cur]
    coords.reverse()
    return tuple(coords), total_cost


def _validate_endpoints(grid_map: MapVersion, start: Coord, goal: Coord) -> tuple[int, int] | None:
    sx, sy = start
    gx, gy = goal
    if not (grid_map.is_traversable(sx, sy) and grid_map.is_traversable(gx, gy)):
        return None
    return grid_map.to_index(sx, sy), grid_map.to_index(gx, gy)


def _unfound_result(
    grid_map: MapVersion,
    planner_name: str,
    w_num: int,
    w_den: int,
    expansions: int,
    generated: int,
    reopenings: int,
    t0: int,
    metadata: dict[str, object] | None = None,
) -> SearchResult:
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    return SearchResult(
        found=False,
        path=(),
        cost=NO_PATH_COST,
        expansions=expansions,
        generated=generated,
        reopenings=reopenings,
        runtime_ms=elapsed_ms,
        preproc_time_ns=0,
        w_num=w_num,
        w_den=w_den,
        planner_name=planner_name,
        map_version_id=grid_map.version_id,
        metadata=metadata or {},
    )


def astar(
    grid_map: MapVersion,
    start: Coord,
    goal: Coord,
    capture_trace: bool = False,
) -> SearchResult:
    """B1: Exact optimal A* search in integer COST_SCALE space."""
    t0 = time.perf_counter_ns()
    endpoints = _validate_endpoints(grid_map, start, goal)
    if endpoints is None:
        meta = {"expansion_trace": ()} if capture_trace else None
        return _unfound_result(grid_map, "B1_AStar", 1, 1, 0, 0, 0, t0, metadata=meta)

    start_u, goal_u = endpoints
    w = grid_map.width
    h = grid_map.height
    n_cells = w * h
    if start_u == goal_u:
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return SearchResult(
            found=True,
            path=(start,),
            cost=0,
            expansions=1,
            generated=1,
            reopenings=0,
            runtime_ms=elapsed_ms,
            preproc_time_ns=0,
            w_num=1,
            w_den=1,
            planner_name="B1_AStar",
            map_version_id=grid_map.version_id,
            metadata={"expansion_trace": (start_u,)} if capture_trace else {},
        )

    obs_mv = grid_map.obs_flat_mv
    cost_mv = grid_map.cost_flat_mv
    rg, cg = divmod(goal_u, w)

    best_g = [_INF_G] * n_cells
    parent = [-1] * n_cells
    closed = bytearray(n_cells)

    h0 = COST_SCALE * (abs((start_u // w) - rg) + abs((start_u % w) - cg))
    best_g[start_u] = 0
    heap: list[tuple[int, int, int, int]] = [(h0, h0, 0, start_u)]
    expansions = 0
    generated = 1
    trace: list[int] | None = [] if capture_trace else None

    while heap:
        _, _, g_u, u = heapq.heappop(heap)
        if closed[u] or g_u != best_g[u]:
            continue
        closed[u] = 1
        expansions += 1
        if trace is not None:
            trace.append(u)
        if u == goal_u:
            path, true_cost = _reconstruct_path_and_cost(parent, start_u, goal_u, w, cost_mv)
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            return SearchResult(
                found=True,
                path=path,
                cost=true_cost,
                expansions=expansions,
                generated=generated,
                reopenings=0,
                runtime_ms=elapsed_ms,
                preproc_time_ns=0,
                w_num=1,
                w_den=1,
                planner_name="B1_AStar",
                map_version_id=grid_map.version_id,
                metadata={"expansion_trace": tuple(trace)} if trace is not None else {},
            )

        ru, cu = divmod(u, w)
        # 4-connected neighbor expansion
        for nr, nc in ((ru, cu + 1), (ru, cu - 1), (ru + 1, cu), (ru - 1, cu)):
            if 0 <= nr < h and 0 <= nc < w:
                v = nr * w + nc
                if obs_mv[v] or closed[v]:
                    continue
                g_new = g_u + cost_mv[v]
                if g_new < best_g[v]:
                    best_g[v] = g_new
                    parent[v] = u
                    generated += 1
                    hv = COST_SCALE * (abs(nr - rg) + abs(nc - cg))
                    heapq.heappush(heap, (g_new + hv, hv, g_new, v))

    meta = {"expansion_trace": tuple(trace)} if trace is not None else None
    return _unfound_result(grid_map, "B1_AStar", 1, 1, expansions, generated, 0, t0, metadata=meta)


def weighted_astar(
    grid_map: MapVersion,
    start: Coord,
    goal: Coord,
    w_num: int = 1,
    w_den: int = 1,
    reopen: bool = True,
    capture_trace: bool = False,
) -> SearchResult:
    """B2: Weighted A* with exact integer priority f_w = g * w_den + w_num * h_adm."""
    t0 = time.perf_counter_ns()
    if w_den <= 0 or w_num < w_den:
        raise ValueError(f"Weight must satisfy w_num >= w_den > 0, got {w_num}/{w_den}.")
    endpoints = _validate_endpoints(grid_map, start, goal)
    if endpoints is None:
        meta = {"expansion_trace": ()} if capture_trace else None
        return _unfound_result(grid_map, "B2_WeightedAStar", w_num, w_den, 0, 0, 0, t0, metadata=meta)

    start_u, goal_u = endpoints
    w = grid_map.width
    h = grid_map.height
    n_cells = w * h
    if start_u == goal_u:
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return SearchResult(
            found=True,
            path=(start,),
            cost=0,
            expansions=1,
            generated=1,
            reopenings=0,
            runtime_ms=elapsed_ms,
            preproc_time_ns=0,
            w_num=w_num,
            w_den=w_den,
            planner_name="B2_WeightedAStar",
            map_version_id=grid_map.version_id,
            metadata={"expansion_trace": (start_u,)} if capture_trace else {},
        )

    obs_mv = grid_map.obs_flat_mv
    cost_mv = grid_map.cost_flat_mv
    rg, cg = divmod(goal_u, w)

    best_g = [_INF_G] * n_cells
    parent = [-1] * n_cells
    closed = bytearray(n_cells)

    h0 = COST_SCALE * (abs((start_u // w) - rg) + abs((start_u % w) - cg))
    best_g[start_u] = 0
    heap: list[tuple[int, int, int, int]] = [(w_num * h0, h0, 0, start_u)]
    expansions = 0
    generated = 1
    reopenings = 0
    trace: list[int] | None = [] if capture_trace else None

    while heap:
        _, _, g_u, u = heapq.heappop(heap)
        if g_u != best_g[u]:
            continue
        if closed[u]:
            continue
        closed[u] = 1
        expansions += 1
        if trace is not None:
            trace.append(u)
        if u == goal_u:
            path, true_cost = _reconstruct_path_and_cost(parent, start_u, goal_u, w, cost_mv)
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            return SearchResult(
                found=True,
                path=path,
                cost=true_cost,
                expansions=expansions,
                generated=generated,
                reopenings=reopenings,
                runtime_ms=elapsed_ms,
                preproc_time_ns=0,
                w_num=w_num,
                w_den=w_den,
                planner_name="B2_WeightedAStar",
                map_version_id=grid_map.version_id,
                metadata={"expansion_trace": tuple(trace)} if trace is not None else {},
            )

        ru, cu = divmod(u, w)
        for nr, nc in ((ru, cu + 1), (ru, cu - 1), (ru + 1, cu), (ru - 1, cu)):
            if 0 <= nr < h and 0 <= nc < w:
                v = nr * w + nc
                if obs_mv[v]:
                    continue
                if not reopen and closed[v]:
                    continue
                g_new = g_u + cost_mv[v]
                if g_new < best_g[v]:
                    if closed[v]:
                        closed[v] = 0
                        reopenings += 1
                    best_g[v] = g_new
                    parent[v] = u
                    generated += 1
                    hv = COST_SCALE * (abs(nr - rg) + abs(nc - cg))
                    heapq.heappush(heap, (g_new * w_den + w_num * hv, hv, g_new, v))

    meta = {"expansion_trace": tuple(trace)} if trace is not None else None
    return _unfound_result(grid_map, "B2_WeightedAStar", w_num, w_den, expansions, generated, reopenings, t0, metadata=meta)


def greedy_best_first(
    grid_map: MapVersion,
    start: Coord,
    goal: Coord,
    capture_trace: bool = False,
) -> SearchResult:
    """B3: Unbounded Greedy Best-First Search minimizing h_adm."""
    t0 = time.perf_counter_ns()
    endpoints = _validate_endpoints(grid_map, start, goal)
    if endpoints is None:
        meta: dict[str, object] = {"bounded": False}
        if capture_trace:
            meta["expansion_trace"] = ()
        return SearchResult(
            found=False,
            path=(),
            cost=NO_PATH_COST,
            expansions=0,
            generated=0,
            reopenings=0,
            runtime_ms=(time.perf_counter_ns() - t0) / 1_000_000.0,
            preproc_time_ns=0,
            w_num=1,
            w_den=1,
            planner_name="B3_GreedyBestFirst",
            map_version_id=grid_map.version_id,
            metadata=meta,
        )

    start_u, goal_u = endpoints
    w = grid_map.width
    h = grid_map.height
    n_cells = w * h
    if start_u == goal_u:
        meta = {"bounded": False}
        if capture_trace:
            meta["expansion_trace"] = (start_u,)
        return SearchResult(
            found=True,
            path=(start,),
            cost=0,
            expansions=1,
            generated=1,
            reopenings=0,
            runtime_ms=(time.perf_counter_ns() - t0) / 1_000_000.0,
            preproc_time_ns=0,
            w_num=1,
            w_den=1,
            planner_name="B3_GreedyBestFirst",
            map_version_id=grid_map.version_id,
            metadata=meta,
        )

    obs_mv = grid_map.obs_flat_mv
    cost_mv = grid_map.cost_flat_mv
    rg, cg = divmod(goal_u, w)

    seen = bytearray(n_cells)
    parent = [-1] * n_cells
    g_cost = [0] * n_cells

    h0 = COST_SCALE * (abs((start_u // w) - rg) + abs((start_u % w) - cg))
    seen[start_u] = 1
    heap: list[tuple[int, int, int]] = [(h0, 0, start_u)]
    expansions = 0
    generated = 1
    trace: list[int] | None = [] if capture_trace else None

    while heap:
        _, g_u, u = heapq.heappop(heap)
        expansions += 1
        if trace is not None:
            trace.append(u)
        if u == goal_u:
            path, true_cost = _reconstruct_path_and_cost(parent, start_u, goal_u, w, cost_mv)
            meta = {"bounded": False}
            if trace is not None:
                meta["expansion_trace"] = tuple(trace)
            return SearchResult(
                found=True,
                path=path,
                cost=true_cost,
                expansions=expansions,
                generated=generated,
                reopenings=0,
                runtime_ms=(time.perf_counter_ns() - t0) / 1_000_000.0,
                preproc_time_ns=0,
                w_num=1,
                w_den=1,
                planner_name="B3_GreedyBestFirst",
                map_version_id=grid_map.version_id,
                metadata=meta,
            )

        ru, cu = divmod(u, w)
        for nr, nc in ((ru, cu + 1), (ru, cu - 1), (ru + 1, cu), (ru - 1, cu)):
            if 0 <= nr < h and 0 <= nc < w:
                v = nr * w + nc
                if obs_mv[v] or seen[v]:
                    continue
                seen[v] = 1
                g_v = g_u + cost_mv[v]
                g_cost[v] = g_v
                parent[v] = u
                generated += 1
                hv = COST_SCALE * (abs(nr - rg) + abs(nc - cg))
                heapq.heappush(heap, (hv, g_v, v))

    meta = {"bounded": False}
    if trace is not None:
        meta["expansion_trace"] = tuple(trace)
    return SearchResult(
        found=False,
        path=(),
        cost=NO_PATH_COST,
        expansions=expansions,
        generated=generated,
        reopenings=0,
        runtime_ms=(time.perf_counter_ns() - t0) / 1_000_000.0,
        preproc_time_ns=0,
        w_num=1,
        w_den=1,
        planner_name="B3_GreedyBestFirst",
        map_version_id=grid_map.version_id,
        metadata=meta,
    )


def backward_dijkstra(grid_map: MapVersion, goal: Coord) -> np.ndarray:
    """Compute exact optimal cost-to-go d*(u -> goal) for all cells via Backward UCS.

    Because entering cell ``v`` from predecessor ``u`` costs ``cost_grid[v]``,
    relaxing predecessor ``u`` from ``v`` adds ``cost_grid[v]`` (the forward step cost).
    Unreachable or blocked cells have value ``NO_PATH_COST (-1)``.
    """
    gx, gy = goal
    w = grid_map.width
    h = grid_map.height
    n_cells = w * h
    dist = np.full(n_cells, NO_PATH_COST, dtype=np.int64)
    if not grid_map.is_traversable(gx, gy):
        return dist

    goal_u = gy * w + gx
    obs_mv = grid_map.obs_flat_mv
    cost_mv = grid_map.cost_flat_mv

    best_d = [_INF_G] * n_cells
    best_d[goal_u] = 0
    heap: list[tuple[int, int]] = [(0, goal_u)]

    while heap:
        d_v, v = heapq.heappop(heap)
        if d_v != best_d[v]:
            continue
        dist[v] = d_v
        step_enter_v = cost_mv[v]
        rv, cv = divmod(v, w)
        for nr, nc in ((rv, cv + 1), (rv, cv - 1), (rv + 1, cv), (rv - 1, cv)):
            if 0 <= nr < h and 0 <= nc < w:
                u = nr * w + nc
                if obs_mv[u]:
                    continue
                d_new = d_v + step_enter_v
                if d_new < best_d[u]:
                    best_d[u] = d_new
                    heapq.heappush(heap, (d_new, u))

    return dist


class AStarPlanner:
    """B1 planner wrapper implementing the Planner protocol."""

    name = "B1_AStar"

    def plan(
        self,
        grid_map: MapVersion,
        start: Coord,
        goal: Coord,
        w_num: int = 1,
        w_den: int = 1,
        capture_trace: bool = False,
    ) -> SearchResult:
        return astar(grid_map, start, goal, capture_trace=capture_trace)


class WeightedAStarPlanner:
    """B2 planner wrapper implementing the Planner protocol."""

    name = "B2_WeightedAStar"

    def __init__(self, reopen: bool = True) -> None:
        self.reopen = reopen

    def plan(
        self,
        grid_map: MapVersion,
        start: Coord,
        goal: Coord,
        w_num: int = 1,
        w_den: int = 1,
        capture_trace: bool = False,
    ) -> SearchResult:
        return weighted_astar(
            grid_map,
            start,
            goal,
            w_num=w_num,
            w_den=w_den,
            reopen=self.reopen,
            capture_trace=capture_trace,
        )


class GreedyBestFirstPlanner:
    """B3 planner wrapper implementing the Planner protocol."""

    name = "B3_GreedyBestFirst"

    def plan(
        self,
        grid_map: MapVersion,
        start: Coord,
        goal: Coord,
        w_num: int = 1,
        w_den: int = 1,
        capture_trace: bool = False,
    ) -> SearchResult:
        return greedy_best_first(grid_map, start, goal, capture_trace=capture_trace)


def plan_with_weight(
    planner: AStarPlanner | WeightedAStarPlanner | GreedyBestFirstPlanner,
    grid_map: MapVersion,
    start: Coord,
    goal: Coord,
    w: float = 1.0,
) -> SearchResult:
    """Helper converting float weight w to exact (w_num, w_den) before calling planner.plan."""
    w_num, w_den = weight_to_fraction(w)
    return planner.plan(grid_map, start, goal, w_num=w_num, w_den=w_den)


__all__ = [
    "AStarPlanner",
    "GreedyBestFirstPlanner",
    "WeightedAStarPlanner",
    "astar",
    "backward_dijkstra",
    "greedy_best_first",
    "plan_with_weight",
    "weighted_astar",
]
