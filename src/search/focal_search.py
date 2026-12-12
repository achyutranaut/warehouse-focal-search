"""3-heap Focal Search (B4/B4b/B5/B6), naive-scan ablation, and 2-run replay profiler."""

from __future__ import annotations

import heapq
import time
from dataclasses import replace
from typing import Any, Callable, Literal

import numpy as np

from src.env.grid_map import COST_SCALE, Coord, MapVersion
from src.ml.features import (
    DEFAULT_LOOKAHEAD_L,
    DEFAULT_WINDOW_K,
    QueryFeatureContext,
    extract_features_naive,
)
from src.ml.inference import HeuristicModel
from src.search.base import NO_PATH_COST, SearchResult

FocalKeyMode = Literal["h_hat", "g_plus_h_hat", "h_adm"]
_INF_G: int = 1 << 60


def _reconstruct_path_and_cost(
    parent: list[int],
    start_u: int,
    goal_u: int,
    width: int,
    cost_mv: memoryview,
) -> tuple[tuple[Coord, ...], int]:
    """Reconstruct path and compute its exact cost (handles upstream parent improvements)."""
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


def _compute_h_hat(
    grid_map: MapVersion,
    u: int,
    goal_u: int,
    h_adm_u: int,
    model: HeuristicModel | None,
    custom_h_hat_fn: Callable[[MapVersion, int, int], float] | None,
    feature_ctx: QueryFeatureContext | None,
    use_integral_images: bool,
    window_k: int,
    lookahead_l: int,
) -> float:
    if custom_h_hat_fn is not None:
        return float(custom_h_hat_fn(grid_map, u, goal_u))
    if model is None:
        return float(h_adm_u)
    if use_integral_images:
        assert feature_ctx is not None
        feats = feature_ctx.extract(u)
    else:
        feats = extract_features_naive(grid_map, u, goal_u, k=window_k, lookahead=lookahead_l)
    return float(model.predict_one(feats))


def _focal_key_value(mode: FocalKeyMode, g_val: int, h_adm_val: int, h_hat_val: float) -> float:
    if mode == "h_hat":
        return h_hat_val
    if mode == "h_adm":
        return float(h_adm_val)
    if mode == "g_plus_h_hat":
        return float(g_val) + h_hat_val
    raise ValueError(f"Unsupported focal_key_mode: {mode!r}")


def focal_search(
    grid_map: MapVersion,
    start: Coord,
    goal: Coord,
    w_num: int = 1,
    w_den: int = 1,
    model: HeuristicModel | None = None,
    custom_h_hat_fn: Callable[[MapVersion, int, int], float] | None = None,
    focal_key_mode: FocalKeyMode = "h_hat",
    reopen: bool = True,
    lazy_eval: bool = True,
    use_integral_images: bool = True,
    batch_eval: bool = False,
    window_k: int = DEFAULT_WINDOW_K,
    lookahead_l: int = DEFAULT_LOOKAHEAD_L,
    planner_name: str = "FocalSearch",
    precomputed_h_hat: dict[int, float] | None = None,
    precomputed_features: dict[int, tuple[float, ...]] | None = None,
    capture_replay_data: bool = False,
    capture_trace: bool = False,
) -> SearchResult:
    """3-heap Focal Search (OPEN_F, WAIT, FOCAL) with reopening and stale-head cleanup."""
    if w_den <= 0 or w_num < w_den:
        raise ValueError(f"Weight must satisfy w_num >= w_den > 0, got {w_num}/{w_den}.")
    if focal_key_mode not in ("h_hat", "g_plus_h_hat", "h_adm"):
        raise ValueError(f"Invalid focal_key_mode: {focal_key_mode!r}")

    uses_ml_features = focal_key_mode != "h_adm"
    preproc_ns = grid_map.preproc_ns if (uses_ml_features and use_integral_images) else 0

    t0 = time.perf_counter_ns()
    sx, sy = start
    gx, gy = goal
    if not (grid_map.is_traversable(sx, sy) and grid_map.is_traversable(gx, gy)):
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return SearchResult(
            found=False,
            path=(),
            cost=NO_PATH_COST,
            expansions=0,
            generated=0,
            reopenings=0,
            runtime_ms=elapsed_ms,
            preproc_time_ns=preproc_ns,
            inference_calls=0,
            w_num=w_num,
            w_den=w_den,
            planner_name=planner_name,
            map_version_id=grid_map.version_id,
        )

    w = grid_map.width
    h = grid_map.height
    n_cells = w * h
    start_u = sy * w + sx
    goal_u = gy * w + gx

    if start_u == goal_u:
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        meta: dict[str, Any] = {}
        if capture_replay_data:
            meta["h_hat_cache"] = {}
            meta["features_cache"] = {}
        if capture_replay_data or capture_trace:
            meta["expansion_trace"] = (start_u,)
        return SearchResult(
            found=True,
            path=(start,),
            cost=0,
            expansions=1,
            generated=1,
            reopenings=0,
            runtime_ms=elapsed_ms,
            preproc_time_ns=preproc_ns,
            inference_calls=0,
            w_num=w_num,
            w_den=w_den,
            planner_name=planner_name,
            map_version_id=grid_map.version_id,
            metadata=meta,
        )

    obs_mv = grid_map.obs_flat_mv
    cost_mv = grid_map.cost_flat_mv
    rg, cg = gy, gx

    use_fast_ctx = (
        uses_ml_features
        and use_integral_images
        and model is not None
        and custom_h_hat_fn is None
        and precomputed_h_hat is None
        and precomputed_features is None
    )
    feature_ctx = QueryFeatureContext(grid_map, goal_u, k=window_k, lookahead=lookahead_l) if use_fast_ctx else None
    extract_fn = feature_ctx.extract if feature_ctx is not None else None
    predict_fn = model.predict_one if model is not None else None

    h_hat_cache: dict[int, float] = precomputed_h_hat if precomputed_h_hat is not None else {}
    features_cache: dict[int, tuple[float, ...]] | None = {} if (capture_replay_data and precomputed_features is None) else None
    replay_mode = precomputed_h_hat is not None
    inference_calls = 0

    best_g = [_INF_G] * n_cells
    parent = [-1] * n_cells
    closed = bytearray(n_cells)
    ver = [0] * n_cells

    open_f: list[tuple[int, int, int, int]] = []
    wait_q: list[tuple[int, int, int, int]] = []
    focal_q: list[tuple[float, int, int, int, int, int]] = []  # (fkey, f, -g, g, u, v_id)
    heappush = heapq.heappush
    heappop = heapq.heappop

    def get_h_hat_scalar(u: int, h_adm_u: int) -> float:
        nonlocal inference_calls
        if not uses_ml_features:
            return float(h_adm_u)
        cached = h_hat_cache.get(u)
        if cached is not None:
            return cached
        if precomputed_features is not None and predict_fn is not None:
            val = round(float(predict_fn(precomputed_features[u])), 7)
        elif extract_fn is not None and predict_fn is not None:
            feats = extract_fn(u)
            if features_cache is not None:
                features_cache[u] = feats
            val = round(float(predict_fn(feats)), 7)
        else:
            raw_val = _compute_h_hat(
                grid_map=grid_map,
                u=u,
                goal_u=goal_u,
                h_adm_u=h_adm_u,
                model=model,
                custom_h_hat_fn=custom_h_hat_fn,
                feature_ctx=feature_ctx,
                use_integral_images=use_integral_images,
                window_k=window_k,
                lookahead_l=lookahead_l,
            )
            val = round(float(raw_val), 7) if (model is not None and custom_h_hat_fn is None) else raw_val
        h_hat_cache[u] = val
        if not replay_mode and (model is not None or custom_h_hat_fn is not None):
            inference_calls += 1
        return val

    def fill_h_hat_batch(nodes_with_h: list[tuple[int, int]]) -> None:
        nonlocal inference_calls
        if not uses_ml_features or replay_mode:
            return
        missing: list[tuple[int, int]] = []
        seen_u: set[int] = set()
        for u, hu in nodes_with_h:
            if u not in h_hat_cache and u not in seen_u:
                seen_u.add(u)
                missing.append((u, hu))
        if not missing:
            return
        if model is not None and custom_h_hat_fn is None and len(missing) > 1:
            u_list = [u for u, _ in missing]
            if precomputed_features is not None:
                X = np.asarray([precomputed_features[u] for u in u_list], dtype=np.float64)
            elif use_integral_images:
                assert feature_ctx is not None
                X = feature_ctx.extract_batch(u_list)
            else:
                X = np.asarray(
                    [
                        extract_features_naive(grid_map, u, goal_u, k=window_k, lookahead=lookahead_l)
                        for u in u_list
                    ],
                    dtype=np.float64,
                )
            preds = model.predict_batch(X)
            for idx, (u, _) in enumerate(missing):
                h_hat_cache[u] = round(float(preds[idx]), 7)
                if features_cache is not None:
                    features_cache[u] = tuple(float(v) for v in X[idx].tolist())
            inference_calls += len(missing)
        else:
            for u, hu in missing:
                get_h_hat_scalar(u, hu)

    key_is_h_hat = focal_key_mode == "h_hat"
    key_is_h_adm = focal_key_mode == "h_adm"

    h0 = COST_SCALE * (abs(sy - rg) + abs(sx - cg))
    best_g[start_u] = 0
    ver[start_u] = 1
    heappush(open_f, (h0, h0, start_u, 1))
    if not lazy_eval:
        get_h_hat_scalar(start_u, h0)

    h_hat_0 = get_h_hat_scalar(start_u, h0) if not key_is_h_adm else float(h0)
    fkey0 = h_hat_0 if (key_is_h_hat or key_is_h_adm) else h_hat_0
    heappush(focal_q, (fkey0, h0, 0, 0, start_u, 1))

    expansions = 0
    generated = 1
    reopenings = 0
    record_trace = capture_replay_data or capture_trace
    expansion_trace: list[int] | None = [] if record_trace else None

    while True:
        # 1. Discard stale/closed heads in OPEN_F to determine live f_min.
        while open_f:
            _, _, ou, ov = open_f[0]
            if ov != ver[ou] or closed[ou]:
                heappop(open_f)
            else:
                break
        if not open_f:
            break
        f_min = open_f[0][0]
        f_limit = w_num * f_min

        # 2. Stale-head fix in WAIT -> FOCAL promotion:
        #    Discard stale/closed WAIT[0] entries BEFORE checking f_val * w_den > f_limit.
        if wait_q:
            promoted: list[tuple[int, int, int, int, int]] = []
            while wait_q:
                wf, wh, wu, wv = wait_q[0]
                if wv != ver[wu] or closed[wu]:
                    heappop(wait_q)
                    continue
                if wf * w_den > f_limit:
                    break
                heappop(wait_q)
                promoted.append((wu, best_g[wu], wh, wf, wv))

            if promoted:
                if batch_eval and len(promoted) > 1:
                    fill_h_hat_batch([(wu, wh) for wu, _, wh, _, _ in promoted])
                for wu, wg, wh, wf, wv in promoted:
                    if key_is_h_adm:
                        fkey = float(wh)
                    elif key_is_h_hat:
                        fkey = get_h_hat_scalar(wu, wh)
                    else:
                        fkey = float(wg) + get_h_hat_scalar(wu, wh)
                    heappush(focal_q, (fkey, wf, -wg, wg, wu, wv))

        # 3. Pop next live node from FOCAL.
        u = -1
        while focal_q:
            _, _, _, _, fu, fv = heappop(focal_q)
            if fv == ver[fu] and not closed[fu]:
                u = fu
                break
        if u == -1:
            continue

        closed[u] = 1
        expansions += 1
        if expansion_trace is not None:
            expansion_trace.append(u)

        g_u = best_g[u]
        if u == goal_u:
            path, true_cost = _reconstruct_path_and_cost(parent, start_u, goal_u, w, cost_mv)
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            meta = {}
            if capture_replay_data:
                meta["h_hat_cache"] = dict(h_hat_cache)
                meta["features_cache"] = dict(features_cache) if features_cache is not None else {}
            if expansion_trace is not None:
                meta["expansion_trace"] = tuple(expansion_trace)
            return SearchResult(
                found=True,
                path=path,
                cost=true_cost,
                expansions=expansions,
                generated=generated,
                reopenings=reopenings,
                runtime_ms=elapsed_ms,
                preproc_time_ns=preproc_ns,
                inference_calls=inference_calls,
                w_num=w_num,
                w_den=w_den,
                planner_name=planner_name,
                map_version_id=grid_map.version_id,
                metadata=meta,
            )

        ru = u // w
        cu = u - ru * w
        focal_candidates: list[tuple[int, int, int, int, int]] = []
        eager_candidates: list[tuple[int, int]] = []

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
                    ver[v] += 1
                    v_id = ver[v]
                    generated += 1
                    hv = COST_SCALE * (abs(nr - rg) + abs(nc - cg))
                    fv_new = g_new + hv
                    heappush(open_f, (fv_new, hv, v, v_id))
                    if not lazy_eval:
                        eager_candidates.append((v, hv))
                    if fv_new * w_den <= f_limit:
                        if batch_eval or not key_is_h_hat and not key_is_h_adm:
                            focal_candidates.append((v, g_new, hv, fv_new, v_id))
                        elif key_is_h_adm:
                            heappush(focal_q, (float(hv), fv_new, -g_new, g_new, v, v_id))
                        else:
                            # Fast scalar path for primary h_hat focal search
                            fkey = get_h_hat_scalar(v, hv)
                            heappush(focal_q, (fkey, fv_new, -g_new, g_new, v, v_id))
                    else:
                        heappush(wait_q, (fv_new, hv, v, v_id))

        if eager_candidates:
            if batch_eval and len(eager_candidates) > 1:
                fill_h_hat_batch(eager_candidates)
            else:
                for ev, e_h in eager_candidates:
                    get_h_hat_scalar(ev, e_h)

        if focal_candidates:
            if batch_eval and len(focal_candidates) > 1:
                fill_h_hat_batch([(v, hv) for v, _, hv, _, _ in focal_candidates])
            for v, g_new, hv, fv_new, v_id in focal_candidates:
                if key_is_h_adm:
                    fkey = float(hv)
                elif key_is_h_hat:
                    fkey = get_h_hat_scalar(v, hv)
                else:
                    fkey = float(g_new) + get_h_hat_scalar(v, hv)
                heappush(focal_q, (fkey, fv_new, -g_new, g_new, v, v_id))

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    meta = {}
    if capture_replay_data:
        meta["h_hat_cache"] = dict(h_hat_cache)
        meta["features_cache"] = dict(features_cache) if features_cache is not None else {}
    if expansion_trace is not None:
        meta["expansion_trace"] = tuple(expansion_trace)
    return SearchResult(
        found=False,
        path=(),
        cost=NO_PATH_COST,
        expansions=expansions,
        generated=generated,
        reopenings=reopenings,
        runtime_ms=elapsed_ms,
        preproc_time_ns=preproc_ns,
        inference_calls=inference_calls,
        w_num=w_num,
        w_den=w_den,
        planner_name=planner_name,
        map_version_id=grid_map.version_id,
        metadata=meta,
    )


def naive_focal_search(
    grid_map: MapVersion,
    start: Coord,
    goal: Coord,
    w_num: int = 1,
    w_den: int = 1,
    model: HeuristicModel | None = None,
    custom_h_hat_fn: Callable[[MapVersion, int, int], float] | None = None,
    focal_key_mode: FocalKeyMode = "h_hat",
    reopen: bool = True,
    use_integral_images: bool = True,
    window_k: int = DEFAULT_WINDOW_K,
    lookahead_l: int = DEFAULT_LOOKAHEAD_L,
    planner_name: str = "NaiveFocalScan",
) -> SearchResult:
    """Ablation baseline: O(N) linear scan of OPEN for focal selection instead of 3-heap."""
    if w_den <= 0 or w_num < w_den:
        raise ValueError(f"Weight must satisfy w_num >= w_den > 0, got {w_num}/{w_den}.")

    uses_ml_features = focal_key_mode != "h_adm"
    preproc_ns = grid_map.preproc_ns if (uses_ml_features and use_integral_images) else 0

    t0 = time.perf_counter_ns()
    sx, sy = start
    gx, gy = goal
    if not (grid_map.is_traversable(sx, sy) and grid_map.is_traversable(gx, gy)):
        return SearchResult(
            found=False,
            path=(),
            cost=NO_PATH_COST,
            expansions=0,
            runtime_ms=(time.perf_counter_ns() - t0) / 1_000_000.0,
            preproc_time_ns=preproc_ns,
            w_num=w_num,
            w_den=w_den,
            planner_name=planner_name,
            map_version_id=grid_map.version_id,
        )

    w = grid_map.width
    h = grid_map.height
    n_cells = w * h
    start_u = sy * w + sx
    goal_u = gy * w + gx
    if start_u == goal_u:
        return SearchResult(
            found=True,
            path=(start,),
            cost=0,
            expansions=1,
            generated=1,
            runtime_ms=(time.perf_counter_ns() - t0) / 1_000_000.0,
            preproc_time_ns=preproc_ns,
            w_num=w_num,
            w_den=w_den,
            planner_name=planner_name,
            map_version_id=grid_map.version_id,
        )

    obs_mv = grid_map.obs_flat_mv
    cost_mv = grid_map.cost_flat_mv
    rg, cg = gy, gx

    feature_ctx = (
        QueryFeatureContext(grid_map, goal_u, k=window_k, lookahead=lookahead_l)
        if (uses_ml_features and use_integral_images and model is not None)
        else None
    )
    h_hat_cache: dict[int, float] = {}
    inference_calls = 0

    def get_h_hat(u: int, h_adm_u: int) -> float:
        nonlocal inference_calls
        if not uses_ml_features:
            return float(h_adm_u)
        cached = h_hat_cache.get(u)
        if cached is not None:
            return cached
        val = _compute_h_hat(
            grid_map=grid_map,
            u=u,
            goal_u=goal_u,
            h_adm_u=h_adm_u,
            model=model,
            custom_h_hat_fn=custom_h_hat_fn,
            feature_ctx=feature_ctx,
            use_integral_images=use_integral_images,
            window_k=window_k,
            lookahead_l=lookahead_l,
        )
        h_hat_cache[u] = val
        if model is not None or custom_h_hat_fn is not None:
            inference_calls += 1
        return val

    best_g = [_INF_G] * n_cells
    parent = [-1] * n_cells
    closed = bytearray(n_cells)
    in_open = bytearray(n_cells)
    h_adm_arr = [0] * n_cells

    h0 = COST_SCALE * (abs(sy - rg) + abs(sx - cg))
    best_g[start_u] = 0
    h_adm_arr[start_u] = h0
    in_open[start_u] = 1
    open_nodes: list[int] = [start_u]

    expansions = 0
    generated = 1
    reopenings = 0

    while open_nodes:
        f_min = _INF_G
        for cand in open_nodes:
            f_cand = best_g[cand] + h_adm_arr[cand]
            if f_cand < f_min:
                f_min = f_cand

        best_pos = -1
        best_tuple: tuple[float, int, int, int, int] | None = None
        limit = w_num * f_min
        for idx, cand in enumerate(open_nodes):
            g_cand = best_g[cand]
            h_cand = h_adm_arr[cand]
            f_cand = g_cand + h_cand
            if f_cand * w_den <= limit:
                h_hat_val = get_h_hat(cand, h_cand)
                fkey = _focal_key_value(focal_key_mode, g_cand, h_cand, h_hat_val)
                key_tuple = (fkey, f_cand, -g_cand, g_cand, cand)
                if best_tuple is None or key_tuple < best_tuple:
                    best_tuple = key_tuple
                    best_pos = idx

        u = open_nodes[best_pos]
        open_nodes[best_pos] = open_nodes[-1]
        open_nodes.pop()
        in_open[u] = 0
        closed[u] = 1
        expansions += 1

        g_u = best_g[u]
        if u == goal_u:
            path, true_cost = _reconstruct_path_and_cost(parent, start_u, goal_u, w, cost_mv)
            return SearchResult(
                found=True,
                path=path,
                cost=true_cost,
                expansions=expansions,
                generated=generated,
                reopenings=reopenings,
                runtime_ms=(time.perf_counter_ns() - t0) / 1_000_000.0,
                preproc_time_ns=preproc_ns,
                inference_calls=inference_calls,
                w_num=w_num,
                w_den=w_den,
                planner_name=planner_name,
                map_version_id=grid_map.version_id,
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
                    hv = COST_SCALE * (abs(nr - rg) + abs(nc - cg))
                    h_adm_arr[v] = hv
                    generated += 1
                    if not in_open[v]:
                        in_open[v] = 1
                        open_nodes.append(v)

    return SearchResult(
        found=False,
        path=(),
        cost=NO_PATH_COST,
        expansions=expansions,
        generated=generated,
        reopenings=reopenings,
        runtime_ms=(time.perf_counter_ns() - t0) / 1_000_000.0,
        preproc_time_ns=preproc_ns,
        inference_calls=inference_calls,
        w_num=w_num,
        w_den=w_den,
        planner_name=planner_name,
        map_version_id=grid_map.version_id,
    )


def profile_focal_replay(
    grid_map: MapVersion,
    start: Coord,
    goal: Coord,
    w_num: int = 1,
    w_den: int = 1,
    model: HeuristicModel | None = None,
    custom_h_hat_fn: Callable[[MapVersion, int, int], float] | None = None,
    focal_key_mode: FocalKeyMode = "h_hat",
    reopen: bool = True,
    lazy_eval: bool = True,
    use_integral_images: bool = True,
    batch_eval: bool = False,
    window_k: int = DEFAULT_WINDOW_K,
    lookahead_l: int = DEFAULT_LOOKAHEAD_L,
    planner_name: str = "FocalSearch",
    replay_repeats: int = 3,
) -> SearchResult:
    """Replay profiler isolating search-only, feature-extraction, and model-inference shares."""
    if replay_repeats < 1:
        raise ValueError(f"replay_repeats must be >= 1, got {replay_repeats}.")

    run1 = focal_search(
        grid_map=grid_map,
        start=start,
        goal=goal,
        w_num=w_num,
        w_den=w_den,
        model=model,
        custom_h_hat_fn=custom_h_hat_fn,
        focal_key_mode=focal_key_mode,
        reopen=reopen,
        lazy_eval=lazy_eval,
        use_integral_images=use_integral_images,
        batch_eval=batch_eval,
        window_k=window_k,
        lookahead_l=lookahead_l,
        planner_name=planner_name,
        precomputed_h_hat=None,
        capture_replay_data=True,
    )
    cached_h_hat: dict[int, float] = run1.metadata["h_hat_cache"]
    cached_feats: dict[int, tuple[float, ...]] = run1.metadata["features_cache"]
    trace1 = run1.metadata["expansion_trace"]

    replay_search_times: list[float] = []
    replay_model_times: list[float] = []

    for _ in range(replay_repeats):
        run2 = focal_search(
            grid_map=grid_map,
            start=start,
            goal=goal,
            w_num=w_num,
            w_den=w_den,
            model=model,
            custom_h_hat_fn=custom_h_hat_fn,
            focal_key_mode=focal_key_mode,
            reopen=reopen,
            lazy_eval=lazy_eval,
            use_integral_images=use_integral_images,
            batch_eval=batch_eval,
            window_k=window_k,
            lookahead_l=lookahead_l,
            planner_name=planner_name,
            precomputed_h_hat=cached_h_hat,
            capture_replay_data=True,
        )
        if run2.metadata["expansion_trace"] != trace1:
            raise AssertionError("2-run replay trace diverged from Run 1 expansion sequence.")
        replay_search_times.append(run2.runtime_ms)

        if model is not None and custom_h_hat_fn is None and cached_feats:
            run3 = focal_search(
                grid_map=grid_map,
                start=start,
                goal=goal,
                w_num=w_num,
                w_den=w_den,
                model=model,
                custom_h_hat_fn=None,
                focal_key_mode=focal_key_mode,
                reopen=reopen,
                lazy_eval=lazy_eval,
                use_integral_images=use_integral_images,
                batch_eval=batch_eval,
                window_k=window_k,
                lookahead_l=lookahead_l,
                planner_name=planner_name,
                precomputed_h_hat=None,
                precomputed_features=cached_feats,
                capture_replay_data=True,
            )
            if run3.metadata["expansion_trace"] != trace1:
                raise AssertionError("Feature-cached replay trace diverged from Run 1 sequence.")
            replay_model_times.append(run3.runtime_ms)

    replay_search_times.sort()
    search_only_ms = replay_search_times[len(replay_search_times) // 2]

    if replay_model_times:
        replay_model_times.sort()
        search_plus_model_ms = replay_model_times[len(replay_model_times) // 2]
        model_inference_ms = max(0.0, search_plus_model_ms - search_only_ms)
        feature_ms = max(0.0, run1.runtime_ms - search_plus_model_ms)
    else:
        model_inference_ms = max(0.0, run1.runtime_ms - search_only_ms)
        feature_ms = 0.0

    combined_overhead_ms = max(0.0, run1.runtime_ms - search_only_ms)

    cleaned_meta = {
        k: v
        for k, v in run1.metadata.items()
        if k not in ("h_hat_cache", "features_cache", "expansion_trace")
    }
    cleaned_meta["replay_verified"] = True
    cleaned_meta["cached_nodes"] = len(cached_h_hat)
    cleaned_meta["model_inference_ms"] = model_inference_ms
    cleaned_meta["feature_ms"] = feature_ms
    cleaned_meta["combined_overhead_ms"] = combined_overhead_ms
    return replace(
        run1,
        inference_ms=model_inference_ms,
        search_only_ms=search_only_ms,
        metadata=cleaned_meta,
    )


class FocalSearchPlanner:
    """Planner protocol wrapper for B4, B4b, B5, B6*, and ablations."""

    def __init__(
        self,
        name: str = "B4_FocalManhattan",
        model: HeuristicModel | None = None,
        focal_key_mode: FocalKeyMode = "h_adm",
        reopen: bool = True,
        lazy_eval: bool = True,
        use_integral_images: bool = True,
        batch_eval: bool = False,
        use_3heap: bool = True,
        window_k: int = DEFAULT_WINDOW_K,
        lookahead_l: int = DEFAULT_LOOKAHEAD_L,
    ) -> None:
        self.name = name
        self.model = model
        self.focal_key_mode: FocalKeyMode = focal_key_mode
        self.reopen = reopen
        self.lazy_eval = lazy_eval
        self.use_integral_images = use_integral_images
        self.batch_eval = batch_eval
        self.use_3heap = use_3heap
        self.window_k = window_k
        self.lookahead_l = lookahead_l

    def plan(
        self,
        grid_map: MapVersion,
        start: Coord,
        goal: Coord,
        w_num: int = 1,
        w_den: int = 1,
        capture_trace: bool = False,
    ) -> SearchResult:
        if not self.use_3heap:
            return naive_focal_search(
                grid_map=grid_map,
                start=start,
                goal=goal,
                w_num=w_num,
                w_den=w_den,
                model=self.model,
                focal_key_mode=self.focal_key_mode,
                reopen=self.reopen,
                use_integral_images=self.use_integral_images,
                window_k=self.window_k,
                lookahead_l=self.lookahead_l,
                planner_name=self.name,
            )
        return focal_search(
            grid_map=grid_map,
            start=start,
            goal=goal,
            w_num=w_num,
            w_den=w_den,
            model=self.model,
            focal_key_mode=self.focal_key_mode,
            reopen=self.reopen,
            lazy_eval=self.lazy_eval,
            use_integral_images=self.use_integral_images,
            batch_eval=self.batch_eval,
            window_k=self.window_k,
            lookahead_l=self.lookahead_l,
            planner_name=self.name,
            capture_trace=capture_trace,
        )


__all__ = [
    "FocalKeyMode",
    "FocalSearchPlanner",
    "focal_search",
    "naive_focal_search",
    "profile_focal_replay",
]
