"""FastAPI application exposing simulation, heuristic inspection, and Phase 3 benchmarks."""

from __future__ import annotations

import csv
import json
import math
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from src import CONFIGS_DIR, DATA_DIR, PROJECT_ROOT
from src.api.schemas import (
    BenchmarksResponse,
    CompareRequest,
    CompareResponse,
    CreateSessionRequest,
    HealthResponse,
    InspectCellRequest,
    InspectCellResponse,
    MapSummary,
    MapsListResponse,
    ModelPredictionInfo,
    PlannerName,
    PlannerRunResult,
    PlannerRunStatus,
    SessionEventRequest,
    SessionEventResponse,
    SessionResponse,
)
from src.env.dynamic_events import apply_dynamic_scenario, generate_stratified_instances, is_reachable_bfs
from src.env.grid_map import COST_SCALE, Coord, MapVersion
from src.env.movingai_loader import DEFAULT_PHASE1_MAPS, load_configured_movingai_map
from src.env.synthetic_gen import generate_split_maps
from src.ml.features import FEATURE_NAMES, QueryFeatureContext
from src.ml.inference import HeuristicModel, load_exported_model
from src.search.astar import AStarPlanner, GreedyBestFirstPlanner, WeightedAStarPlanner, astar
from src.search.base import NO_PATH_COST, SearchResult, weight_to_fraction
from src.search.focal_search import FocalSearchPlanner

PLANNER_ORDER: tuple[PlannerName, ...] = (
    "B1_AStar",
    "B2_WAStar",
    "B3_Greedy",
    "B4_FocalAdm",
    "B4b_Tuned",
    "B5_HeavyMLP",
    "B5_Batch",
    "B6a_SGD",
    "B6a_Ridge",
    "B6b_LinSVR",
    "B6c_MLP16",
    "RBF_SVR",
)

PLANNER_TO_MODEL_STEM: dict[str, str] = {
    "B4b_Tuned": "B4b_tuned_linear",
    "B5_HeavyMLP": "B5_heavy_mlp",
    "B5_Batch": "B5_heavy_mlp",
    "B6a_SGD": "B6a_sgd",
    "B6a_Ridge": "B6a_ridge",
    "B6b_LinSVR": "B6b_linear_svr",
    "B6c_MLP16": "B6c_mlp_16",
    "RBF_SVR": "rbf_svr",
}

INSPECT_MODELS: tuple[tuple[str, str], ...] = (
    ("B6a_SGD", "B6a_sgd"),
    ("B6a_Ridge", "B6a_ridge"),
    ("B6b_LinSVR", "B6b_linear_svr"),
    ("B6c_MLP16", "B6c_mlp_16"),
    ("B5_HeavyMLP", "B5_heavy_mlp"),
)

REQUIRED_RESULT_FILES: tuple[str, ...] = (
    "benchmark_summary.json",
    "replay_profile.json",
    "ablations.json",
    "ablation7_wa_crossover.csv",
    "ablation1_models.csv",
    "ablation5_ds_features.csv",
)

MAX_SESSIONS: int = 256
WEB_DIR: Path = PROJECT_ROOT / "src" / "web"


@dataclass
class WarehouseSession:
    session_id: str
    map_id: str
    base_map: MapVersion
    current_map: MapVersion
    painted_base_map: MapVersion
    default_start: Coord
    default_goal: Coord
    current_start: Coord
    current_goal: Coord
    seed: int
    version_num: int = 1
    event_step: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


def _rc_to_xy(rc: list[int] | tuple[int, int]) -> Coord:
    return int(rc[1]), int(rc[0])


def _xy_to_rc(xy: Coord) -> list[int]:
    return [int(xy[1]), int(xy[0])]


def _validate_rc_in_bounds(grid_map: MapVersion, rc: list[int], name: str) -> tuple[int, int]:
    r, c = int(rc[0]), int(rc[1])
    if not (0 <= r < grid_map.height and 0 <= c < grid_map.width):
        raise HTTPException(
            status_code=422,
            detail=f"{name} cell [{r}, {c}] out of bounds for map {grid_map.height}x{grid_map.width}.",
        )
    return r, c


def _pick_default_start_goal(base_map: MapVersion, seed: int) -> tuple[Coord, Coord]:
    batch = generate_stratified_instances(
        base_map,
        count_per_stratum=2,
        seed=seed,
        ensure_reachable=True,
        max_attempts_multiplier=40,
    )
    if batch.instances:
        for stratum in ("long", "medium", "short"):
            for inst in batch.instances:
                if inst.stratum == stratum and is_reachable_bfs(base_map, inst.start, inst.goal):
                    return inst.start, inst.goal
        inst = batch.instances[0]
        return inst.start, inst.goal

    # Fallback: find any two distinct, mutually reachable free cells.
    free_rc = np.argwhere(base_map.obstacles == 0)
    if len(free_rc) < 2:
        raise ValueError(f"Map {base_map.name} does not contain 2 free cells.")

    for i in range(len(free_rc)):
        start = (int(free_rc[i][1]), int(free_rc[i][0]))
        for j in range(len(free_rc) - 1, i, -1):
            goal = (int(free_rc[j][1]), int(free_rc[j][0]))
            if goal != start and is_reachable_bfs(base_map, start, goal):
                return start, goal

    raise ValueError(f"Map {base_map.name} does not contain 2 reachable free cells.")


def _compute_map_overlay_diff(
    base_map: MapVersion,
    prev_map: MapVersion,
    curr_map: MapVersion,
) -> tuple[list[list[int]], list[list[int]], list[list[float]], list[list[int]]]:
    base_obs = base_map.obstacles
    curr_obs = curr_map.obstacles
    curr_cost = curr_map.cost_grid

    dyn_obs_rc = np.argwhere((curr_obs == 1) & (base_obs == 0))
    unblocked_rc = np.argwhere((curr_obs == 0) & (base_obs == 1))
    cong_rc = np.argwhere((curr_obs == 0) & (curr_cost > COST_SCALE))
    changed_rc = np.argwhere((curr_obs != prev_map.obstacles) | (curr_cost != prev_map.cost_grid))

    dynamic_obstacles = [[int(r), int(c)] for r, c in dyn_obs_rc]
    unblocked_cells = [[int(r), int(c)] for r, c in unblocked_rc]
    congestion_cells = [
        [int(r), int(c), float(curr_cost[int(r), int(c)]) / float(COST_SCALE)]
        for r, c in cong_rc
    ]
    changed_cells = [[int(r), int(c)] for r, c in changed_rc]
    return dynamic_obstacles, unblocked_cells, congestion_cells, changed_cells


def _parse_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            parsed: dict[str, Any] = {}
            for k, v in raw.items():
                if v is None or v == "":
                    parsed[k] = v
                    continue
                try:
                    iv = int(v)
                    parsed[k] = iv
                    continue
                except ValueError:
                    pass
                try:
                    fv = float(v)
                    parsed[k] = fv if math.isfinite(fv) else None
                    continue
                except ValueError:
                    pass
                parsed[k] = v
            rows.append(parsed)
    return rows


class WarehouseBackendState:
    """Thread-safe holder of cached maps, loaded models, sessions, and planners."""

    def __init__(
        self,
        configs_dir: Path | None = None,
        root_dir: Path | None = None,
        models_dir: Path | None = None,
        results_dir: Path | None = None,
    ) -> None:
        self.configs_dir = configs_dir or CONFIGS_DIR
        self.root_dir = root_dir or PROJECT_ROOT
        self.models_dir = models_dir or (DATA_DIR / "processed" / "models")
        self.results_dir = results_dir or (PROJECT_ROOT / "results")
        self._lock = threading.RLock()
        self._maps: dict[str, tuple[str, MapVersion]] = {}
        self._models: dict[str, tuple[HeuristicModel, dict[str, Any]]] = {}
        self._planners: dict[PlannerName, Any] = {}
        self._sessions: OrderedDict[str, WarehouseSession] = OrderedDict()

    def _ensure_loaded(self) -> None:
        with self._lock:
            if not self._maps:
                for map_id in DEFAULT_PHASE1_MAPS:
                    try:
                        m = load_configured_movingai_map(
                            map_id, configs_dir=self.configs_dir, root_dir=self.root_dir
                        )
                        self._maps[map_id] = ("movingai", m)
                    except FileNotFoundError:
                        continue
                try:
                    for m in generate_split_maps("set_c_test", configs_dir=self.configs_dir):
                        self._maps[m.name] = ("set_c_test", m)
                except FileNotFoundError:
                    pass

            if not self._models:
                for stem in sorted(set(PLANNER_TO_MODEL_STEM.values())):
                    candidate = self.models_dir / f"{stem}.npz"
                    if candidate.is_file() and (self.models_dir / f"{stem}.json").is_file():
                        model, meta = load_exported_model(candidate)
                        self._models[stem] = (model, meta)

            if not self._planners:
                self._planners = {
                    "B1_AStar": AStarPlanner(),
                    "B2_WAStar": WeightedAStarPlanner(reopen=True),
                    "B3_Greedy": GreedyBestFirstPlanner(),
                    "B4_FocalAdm": FocalSearchPlanner(name="B4_FocalAdm", focal_key_mode="h_adm"),
                }
                for pname, stem in PLANNER_TO_MODEL_STEM.items():
                    if stem in self._models:
                        model_obj = self._models[stem][0]
                        self._planners[pname] = FocalSearchPlanner(  # type: ignore[index]
                            name=pname,
                            model=model_obj,
                            focal_key_mode="h_hat",
                            batch_eval=(pname == "B5_Batch"),
                        )

    def map_ids(self) -> list[str]:
        self._ensure_loaded()
        return list(self._maps.keys())

    def model_ids(self) -> list[str]:
        self._ensure_loaded()
        return sorted(self._models.keys())

    def planner_ids(self) -> list[str]:
        self._ensure_loaded()
        return [p for p in PLANNER_ORDER if p in self._planners]

    def list_maps(self) -> list[MapSummary]:
        self._ensure_loaded()
        out: list[MapSummary] = []
        for map_id, (cat, m) in self._maps.items():
            out.append(
                MapSummary(
                    map_id=map_id,
                    category="movingai" if cat == "movingai" else "set_c_test",
                    width=m.width,
                    height=m.height,
                    free_cells=m.free_cells,
                )
            )
        return out

    def create_session(self, req: CreateSessionRequest) -> SessionResponse:
        self._ensure_loaded()
        if req.map_id not in self._maps:
            raise HTTPException(status_code=404, detail=f"Unknown map_id '{req.map_id}'.")
        _, base_map = self._maps[req.map_id]
        start_xy, goal_xy = _pick_default_start_goal(base_map, seed=req.seed)
        session_id = uuid.uuid4().hex[:16]
        sess = WarehouseSession(
            session_id=session_id,
            map_id=req.map_id,
            base_map=base_map,
            current_map=base_map,
            painted_base_map=base_map,
            default_start=start_xy,
            default_goal=goal_xy,
            current_start=start_xy,
            current_goal=goal_xy,
            seed=req.seed,
            version_num=1,
            event_step=0,
        )
        with self._lock:
            self._sessions[session_id] = sess
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)

        return SessionResponse(
            session_id=session_id,
            map_id=req.map_id,
            version_id=base_map.version_id,
            version_num=sess.version_num,
            width=base_map.width,
            height=base_map.height,
            free_cells=base_map.free_cells,
            cost_scale=COST_SCALE,
            obstacles=base_map.obstacles.ravel().astype(int).tolist(),
            cost_grid=base_map.cost_grid.ravel().astype(int).tolist(),
            default_start=_xy_to_rc(start_xy),
            default_goal=_xy_to_rc(goal_xy),
            preproc_ns=int(base_map.preproc_ns),
            preproc_time_ns=int(base_map.preproc_ns),
        )

    def _get_session(self, session_id: str) -> WarehouseSession:
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
            self._sessions.move_to_end(session_id)
            return sess

    def apply_event(self, session_id: str, req: SessionEventRequest) -> SessionEventResponse:
        self._ensure_loaded()
        sess = self._get_session(session_id)

        with sess.lock:
            prev_map = sess.current_map
            prev_painted = sess.painted_base_map

            is_full_reset = req.mode == "reset" or req.scenario == "S0"
            endpoint_check_map = sess.base_map if is_full_reset else prev_map

            next_start = sess.current_start
            if req.start is not None:
                sr_st, sc_st = _validate_rc_in_bounds(endpoint_check_map, req.start, "start")
                if endpoint_check_map.obstacles[sr_st, sc_st] != 0:
                    raise HTTPException(status_code=400, detail="Start cell is blocked.")
                next_start = (sc_st, sr_st)

            next_goal = sess.current_goal
            if req.goal is not None:
                gr_st, gc_st = _validate_rc_in_bounds(endpoint_check_map, req.goal, "goal")
                if endpoint_check_map.obstacles[gr_st, gc_st] != 0:
                    raise HTTPException(status_code=400, detail="Goal cell is blocked.")
                next_goal = (gc_st, gr_st)

            if (req.start is not None or req.goal is not None) and next_start == next_goal:
                raise HTTPException(
                    status_code=400,
                    detail="Start and goal must be distinct free cells.",
                )

            sess.current_start = next_start
            sess.current_goal = next_goal

            if req.scenario is not None:
                protected: set[Coord] = {next_start, next_goal}
                reach_starts: list[Coord] = [next_start]
                for rc in req.protected_cells:
                    r, c = _validate_rc_in_bounds(prev_map, rc, "protected_cell")
                    coord = (c, r)
                    protected.add(coord)
                    if coord != next_goal and coord not in reach_starts:
                        reach_starts.append(coord)

                if req.scenario == "S0":
                    next_map = sess.base_map
                    sess.painted_base_map = sess.base_map
                    sess.event_step = 0
                else:
                    target_map = prev_painted if req.reset_first else prev_map
                    sess.event_step += 1
                    step_offset = (sess.event_step - 1) * 97
                    active_starts = [
                        st
                        for st in reach_starts
                        if target_map.is_traversable(st[0], st[1])
                    ]
                    check_goal_free = target_map.is_traversable(next_goal[0], next_goal[1])
                    chosen_map: MapVersion | None = None
                    last_map: MapVersion | None = None
                    for attempt in range(10):
                        trial_seed = int(req.seed) + step_offset + attempt
                        ev = apply_dynamic_scenario(
                            target_map,
                            scenario=req.scenario,
                            k=req.k,
                            seed=trial_seed,
                            protected_cells=protected,
                        )
                        cand_map = ev.map_version
                        last_map = cand_map
                        if not check_goal_free or not active_starts:
                            chosen_map = cand_map
                            break
                        if all(is_reachable_bfs(cand_map, st, next_goal) for st in active_starts):
                            chosen_map = cand_map
                            break
                    if chosen_map is None:
                        if check_goal_free and all(
                            is_reachable_bfs(target_map, st, next_goal) for st in active_starts
                        ):
                            chosen_map = apply_dynamic_scenario(
                                target_map,
                                scenario="S2",
                                k=req.k,
                                seed=int(req.seed) + step_offset,
                                protected_cells=protected,
                            ).map_version
                        else:
                            chosen_map = last_map if last_map is not None else target_map
                    next_map = chosen_map
            else:
                mode = req.mode
                assert mode is not None
                if mode == "reset":
                    next_map = sess.base_map
                    sess.painted_base_map = sess.base_map
                    sess.event_step = 0
                else:
                    obs = prev_map.obstacles.copy()
                    costs = prev_map.cost_grid.copy()
                    p_obs = prev_painted.obstacles.copy()
                    p_costs = prev_painted.cost_grid.copy()
                    protected_endpoints = {next_start, next_goal}
                    for rc in req.cells:
                        r, c = _validate_rc_in_bounds(prev_map, rc, "edit")
                        if mode == "block" and (c, r) in protected_endpoints:
                            raise HTTPException(
                                status_code=400,
                                detail="Cannot block the active start or goal cell.",
                            )
                        if mode == "block":
                            obs[r, c] = 1
                            costs[r, c] = 0
                            p_obs[r, c] = 1
                            p_costs[r, c] = 0
                        elif mode == "unblock":
                            obs[r, c] = 0
                            costs[r, c] = COST_SCALE
                            p_obs[r, c] = 0
                            p_costs[r, c] = COST_SCALE
                        elif mode == "congestion_1.5":
                            if obs[r, c] == 0:
                                costs[r, c] = 3  # 1.5 * COST_SCALE
                            if p_obs[r, c] == 0:
                                p_costs[r, c] = 3
                        elif mode == "congestion_2":
                            if obs[r, c] == 0:
                                costs[r, c] = 4  # 2.0 * COST_SCALE
                            if p_obs[r, c] == 0:
                                p_costs[r, c] = 4
                        elif mode == "congestion_4":
                            if obs[r, c] == 0:
                                costs[r, c] = 8  # 4.0 * COST_SCALE
                            if p_obs[r, c] == 0:
                                p_costs[r, c] = 8
                    next_map = prev_map.with_updates(
                        obstacles=obs,
                        cost_grid=costs,
                        scenario_tag=f"edit:{mode}",
                    )
                    sess.painted_base_map = prev_painted.with_updates(
                        obstacles=p_obs,
                        cost_grid=p_costs,
                        scenario_tag=f"edit:{mode}",
                    )

            sess.current_map = next_map
            sess.version_num += 1
            ver_num = sess.version_num

            dyn_obs, unblocked, congestion, changed = _compute_map_overlay_diff(
                sess.base_map, prev_map, next_map
            )
            preproc_ns = int(next_map.preproc_ns)
            return SessionEventResponse(
                session_id=session_id,
                version_id=next_map.version_id,
                version_num=ver_num,
                scenario_tag=next_map.scenario_tag,
                free_cells=next_map.free_cells,
                dynamic_obstacles=dyn_obs,
                unblocked_cells=unblocked,
                congestion_cells=congestion,
                changed_cells=changed,
                preproc_ns=preproc_ns,
                search_time_ns=0,
                preproc_time_ns=preproc_ns,
                total_time_ns=preproc_ns,
            )

    def _run_planner(
        self,
        planner_name: PlannerName,
        grid_map: MapVersion,
        start_xy: Coord,
        goal_xy: Coord,
        w_num: int,
        w_den: int,
        capture_trace: bool,
    ) -> SearchResult:
        planner = self._planners.get(planner_name)
        if planner is None:
            raise HTTPException(
                status_code=503,
                detail=f"Planner '{planner_name}' is unavailable (model weights not loaded).",
            )
        return planner.plan(
            grid_map,
            start_xy,
            goal_xy,
            w_num=w_num,
            w_den=w_den,
            capture_trace=capture_trace,
        )

    def _format_planner_run(
        self,
        planner_name: PlannerName,
        res: SearchResult,
        c_star: int,
        w: float,
        w_num: int,
        w_den: int,
        width: int,
    ) -> PlannerRunResult:
        bounded = planner_name != "B3_Greedy"
        search_time_ms = float(res.runtime_ms)
        preproc_time_ns = int(res.preproc_time_ns)
        preproc_time_ms = float(preproc_time_ns) / 1_000_000.0
        search_time_ns = int(round(search_time_ms * 1_000_000.0))
        total_time_ns = search_time_ns + preproc_time_ns
        total_time_ms = search_time_ms + preproc_time_ms

        ratio = res.suboptimality_ratio(c_star)
        if ratio is not None and not math.isfinite(ratio):
            ratio = None

        if c_star == NO_PATH_COST or not res.found:
            cost_out: int | None = None
            c_star_out: int | None = None if c_star == NO_PATH_COST else int(c_star)
            ratio = None
            bound_pass_out: bool | None = None
            status_out: PlannerRunStatus = "unreachable"
        elif planner_name == "B3_Greedy":
            cost_out = int(res.cost)
            c_star_out = int(c_star)
            bound_pass_out = None
            status_out = "unbounded"
        else:
            cost_out = int(res.cost)
            c_star_out = int(c_star)
            ok = bool(res.cost * res.w_den <= res.w_num * c_star)
            bound_pass_out = ok
            status_out = "bound_pass" if ok else "bound_fail"

        raw_trace = res.metadata.get("expansion_trace", ())
        expanded_cells = [[int(u // width), int(u % width)] for u in raw_trace]
        path_rc = [_xy_to_rc(pt) for pt in res.path]

        return PlannerRunResult(
            planner=planner_name,
            bounded=bounded,
            found=res.found,
            status=status_out,
            path=path_rc,
            expanded_cells=expanded_cells,
            cost=cost_out,
            c_star=c_star_out,
            w=float(w),
            w_num=int(w_num),
            w_den=int(w_den),
            suboptimality_ratio=ratio,
            bound_pass=bound_pass_out,
            expansions=int(res.expansions),
            reopenings=int(res.reopenings),
            model_calls=int(res.inference_calls),
            search_time_ns=search_time_ns,
            preproc_time_ns=preproc_time_ns,
            total_time_ns=total_time_ns,
            search_time_ms=search_time_ms,
            preproc_time_ms=preproc_time_ms,
            total_time_ms=total_time_ms,
        )

    def compare(self, session_id: str, req: CompareRequest) -> CompareResponse:
        self._ensure_loaded()
        sess = self._get_session(session_id)
        with sess.lock:
            grid_map = sess.current_map
            sr, sc = _validate_rc_in_bounds(grid_map, req.start, "start")
            gr, gc = _validate_rc_in_bounds(grid_map, req.goal, "goal")

            if sr == gr and sc == gc:
                raise HTTPException(
                    status_code=400,
                    detail="Start and goal must be distinct free cells.",
                )
            if grid_map.obstacles[sr, sc] != 0 or grid_map.obstacles[gr, gc] != 0:
                raise HTTPException(
                    status_code=400,
                    detail="Start or goal cell is blocked.",
                )

            start_xy = _rc_to_xy(req.start)
            goal_xy = _rc_to_xy(req.goal)
            sess.current_start = start_xy
            sess.current_goal = goal_xy

        w_num, w_den = weight_to_fraction(req.w)

        left_res = self._run_planner(
            req.left_planner, grid_map, start_xy, goal_xy, w_num, w_den, req.capture_trace
        )
        right_res = self._run_planner(
            req.right_planner, grid_map, start_xy, goal_xy, w_num, w_den, req.capture_trace
        )

        if req.left_planner == "B1_AStar":
            c_star = int(left_res.cost)
        elif req.right_planner == "B1_AStar":
            c_star = int(right_res.cost)
        else:
            opt_res = astar(grid_map, start_xy, goal_xy, capture_trace=False)
            c_star = int(opt_res.cost)

        left_out = self._format_planner_run(
            req.left_planner, left_res, c_star, req.w, w_num, w_den, grid_map.width
        )
        right_out = self._format_planner_run(
            req.right_planner, right_res, c_star, req.w, w_num, w_den, grid_map.width
        )

        speedup_total = (
            left_out.total_time_ms / right_out.total_time_ms
            if right_out.total_time_ms > 0.0
            else None
        )
        speedup_search = (
            left_out.search_time_ms / right_out.search_time_ms
            if right_out.search_time_ms > 0.0
            else None
        )

        return CompareResponse(
            session_id=session_id,
            map_id=sess.map_id,
            version_id=grid_map.version_id,
            start=list(req.start),
            goal=list(req.goal),
            w=float(req.w),
            w_num=int(w_num),
            w_den=int(w_den),
            c_star=(None if c_star == NO_PATH_COST else int(c_star)),
            reachable=(c_star != NO_PATH_COST),
            left=left_out,
            right=right_out,
            speedup_left_over_right=speedup_total,
            search_speedup_left_over_right=speedup_search,
        )

    def inspect_cell(self, session_id: str, req: InspectCellRequest) -> InspectCellResponse:
        self._ensure_loaded()
        sess = self._get_session(session_id)
        grid_map = sess.current_map
        r, c = _validate_rc_in_bounds(grid_map, req.cell, "cell")
        gr, gc = _validate_rc_in_bounds(grid_map, req.goal, "goal")

        cell_u = grid_map.rc_to_index(r, c)
        goal_u = grid_map.rc_to_index(gr, gc)

        ctx = QueryFeatureContext(grid_map, goal_u)
        feats_tuple = ctx.extract(cell_u)
        feats_list = [float(v) for v in feats_tuple]
        feats_dict = {name: val for name, val in zip(FEATURE_NAMES, feats_list)}
        h_adm_val = float(grid_map.h_adm(cell_u, goal_u))

        preds: list[ModelPredictionInfo] = []
        for display_name, stem in INSPECT_MODELS:
            entry = self._models.get(stem)
            if entry is None:
                continue
            model_obj, _ = entry
            h_hat_val = float(model_obj.predict_one(feats_tuple))
            pred_delta = max(0.0, h_hat_val - h_adm_val)
            preds.append(
                ModelPredictionInfo(
                    model=display_name,
                    backend=getattr(model_obj, "backend", "python"),
                    h_adm=h_adm_val,
                    pred_delta_h=pred_delta,
                    h_hat=h_hat_val,
                )
            )

        is_blocked = bool(grid_map.obstacles[r, c] != 0)
        step_cost = int(grid_map.cost_grid[r, c])
        mult = 0.0 if is_blocked else float(step_cost) / float(COST_SCALE)

        return InspectCellResponse(
            session_id=session_id,
            version_id=grid_map.version_id,
            cell=[r, c],
            goal=[gr, gc],
            is_blocked=is_blocked,
            step_cost=step_cost,
            congestion_multiplier=mult,
            h_adm=h_adm_val,
            features=feats_dict,
            feature_vector=feats_list,
            predictions=preds,
        )

    def available_result_files(self) -> list[str]:
        found: list[str] = []
        for rel in REQUIRED_RESULT_FILES:
            if (self.results_dir / rel).is_file():
                found.append(rel)
        if (self.results_dir / "tables" / "table4_dynamic_s1_s4.csv").is_file():
            found.append("tables/table4_dynamic_s1_s4.csv")
        return found

    def get_benchmarks(self) -> BenchmarksResponse:
        summary_path = self.results_dir / "benchmark_summary.json"
        replay_path = self.results_dir / "replay_profile.json"
        ablations_path = self.results_dir / "ablations.json"

        benchmark_summary = (
            json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else None
        )
        replay_profile = (
            json.loads(replay_path.read_text(encoding="utf-8")) if replay_path.is_file() else []
        )
        ablations = (
            json.loads(ablations_path.read_text(encoding="utf-8")) if ablations_path.is_file() else None
        )

        return BenchmarksResponse(
            benchmark_summary=benchmark_summary,
            replay_profile=replay_profile,
            ablations=ablations,
            ablation7_wa_crossover=_parse_csv_rows(self.results_dir / "ablation7_wa_crossover.csv"),
            ablation1_models=_parse_csv_rows(self.results_dir / "ablation1_models.csv"),
            ablation5_ds_features=_parse_csv_rows(self.results_dir / "ablation5_ds_features.csv"),
            dynamic_replan_s1_s4=_parse_csv_rows(
                self.results_dir / "tables" / "table4_dynamic_s1_s4.csv"
            ),
        )


def create_app(
    configs_dir: Path | None = None,
    root_dir: Path | None = None,
    models_dir: Path | None = None,
    results_dir: Path | None = None,
    web_dir: Path | None = None,
) -> FastAPI:
    """Create configured FastAPI app serving simulation API and static 3D frontend."""
    state = WarehouseBackendState(
        configs_dir=configs_dir,
        root_dir=root_dir,
        models_dir=models_dir,
        results_dir=results_dir,
    )
    resolved_web_dir = web_dir or WEB_DIR
    resolved_web_dir.mkdir(parents=True, exist_ok=True)

    application = FastAPI(
        title="Warehouse Focal Search 3D Digital Twin API",
        version="0.1.0",
        description="Latency-Aware Focal Search with Lightweight ML Heuristics",
    )
    application.state.backend = state

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next: Any) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @application.get("/api/health", response_model=HealthResponse)
    def api_health() -> HealthResponse:
        files = state.available_result_files()
        return HealthResponse(
            status="ok",
            map_ids=state.map_ids(),
            model_ids=state.model_ids(),
            planner_ids=state.planner_ids(),
            results_available=all(req_file in files for req_file in REQUIRED_RESULT_FILES),
            available_result_files=files,
        )

    @application.get("/api/maps", response_model=MapsListResponse)
    def api_maps() -> MapsListResponse:
        return MapsListResponse(maps=state.list_maps())

    @application.post("/api/session", response_model=SessionResponse)
    def api_create_session(req: CreateSessionRequest) -> SessionResponse:
        return state.create_session(req)

    @application.post("/api/session/{session_id}/event", response_model=SessionEventResponse)
    def api_session_event(session_id: str, req: SessionEventRequest) -> SessionEventResponse:
        return state.apply_event(session_id, req)

    @application.post("/api/session/{session_id}/compare", response_model=CompareResponse)
    def api_compare(session_id: str, req: CompareRequest) -> CompareResponse:
        return state.compare(session_id, req)

    @application.post("/api/session/{session_id}/inspect-cell", response_model=InspectCellResponse)
    def api_inspect_cell(session_id: str, req: InspectCellRequest) -> InspectCellResponse:
        return state.inspect_cell(session_id, req)

    @application.get("/api/benchmarks", response_model=BenchmarksResponse)
    def api_benchmarks() -> BenchmarksResponse:
        return state.get_benchmarks()

    dist_dir = resolved_web_dir / "dist"
    dist_assets_dir = dist_dir / "assets"

    @application.get("/")
    def serve_index() -> FileResponse:
        dist_index = dist_dir / "index.html"
        if dist_index.is_file():
            return FileResponse(dist_index)
        index_path = resolved_web_dir / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(index_path)

    @application.get("/favicon.ico")
    def serve_favicon() -> Response:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">'
            '<rect x="2" y="2" width="12" height="12" fill="#18181B"/>'
            '<rect x="5" y="5" width="6" height="6" fill="#FF7A1A"/></svg>'
        )
        return Response(content=svg, media_type="image/svg+xml")

    if dist_assets_dir.is_dir():
        application.mount("/assets", StaticFiles(directory=str(dist_assets_dir)), name="assets")
    if dist_dir.is_dir():
        application.mount("/static", StaticFiles(directory=str(dist_dir)), name="static")
    return application


app = create_app()
