"""FastAPI backend, session lifecycle, heuristic inspection, and static asset tests."""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from src.api.server import app
from src.env.grid_map import COST_SCALE
from src.ml.features import FEATURE_NAMES, QueryFeatureContext


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def test_health_maps_and_benchmarks_endpoints(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    h = health.json()
    assert h["status"] == "ok"
    assert h["results_available"] is True
    for expected_map in (
        "warehouse-10-20-10-2-1",
        "warehouse-10-20-10-2-2",
        "warehouse-20-40-10-2-1",
    ):
        assert expected_map in h["map_ids"]
    for expected_planner in (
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
    ):
        assert expected_planner in h["planner_ids"]

    maps_res = client.get("/api/maps")
    assert maps_res.status_code == 200
    maps_by_id = {m["map_id"]: m for m in maps_res.json()["maps"]}
    assert maps_by_id["warehouse-10-20-10-2-1"]["width"] == 161
    assert maps_by_id["warehouse-10-20-10-2-1"]["height"] == 63
    assert maps_by_id["warehouse-10-20-10-2-1"]["free_cells"] == 5699
    assert any(m["category"] == "set_c_test" for m in maps_by_id.values())

    bench_res = client.get("/api/benchmarks")
    assert bench_res.status_code == 200
    bench = bench_res.json()
    assert bench["benchmark_summary"]["audit"]["total_bounded_runs"] == 43200
    assert bench["benchmark_summary"]["audit"]["violations"] == 0
    assert len(bench["replay_profile"]) >= 8
    assert len(bench["ablation7_wa_crossover"]) == 27
    assert len(bench["ablation1_models"]) >= 7
    assert len(bench["ablation5_ds_features"]) == 9
    assert len(bench["dynamic_replan_s1_s4"]) > 0


def test_full_session_lifecycle_compare_and_inspect_cell(client: TestClient) -> None:
    sess_res = client.post("/api/session", json={"map_id": "warehouse-10-20-10-2-1", "seed": 7})
    assert sess_res.status_code == 200
    sess = sess_res.json()
    sid = sess["session_id"]
    w_grid = sess["width"]
    h_grid = sess["height"]
    assert w_grid == 161 and h_grid == 63
    assert sess["cost_scale"] == COST_SCALE
    assert len(sess["obstacles"]) == w_grid * h_grid
    assert len(sess["cost_grid"]) == w_grid * h_grid
    for obs, cost in zip(sess["obstacles"], sess["cost_grid"]):
        assert obs in (0, 1)
        assert cost == (0 if obs == 1 else COST_SCALE)

    start = sess["default_start"]
    goal = sess["default_goal"]

    # Scripted S4 dynamic scenario keeping start/goal protected
    ev_s4 = client.post(
        f"/api/session/{sid}/event",
        json={"scenario": "S4", "k": 0.05, "seed": 11, "protected_cells": [start, goal]},
    )
    assert ev_s4.status_code == 200
    ev_data = ev_s4.json()
    assert ev_data["preproc_ns"] >= 0
    assert ev_data["preproc_time_ns"] == ev_data["preproc_ns"]
    assert all(mult >= 1.5 for _, _, mult in ev_data["congestion_cells"])

    # Interactive floor paint edits on an open neighbor of start (find a free cell)
    free_cells = [
        [i // w_grid, i % w_grid]
        for i, o in enumerate(sess["obstacles"])
        if o == 0 and [i // w_grid, i % w_grid] not in (start, goal)
    ]
    paint_target = free_cells[len(free_cells) // 2]

    ev_cong = client.post(
        f"/api/session/{sid}/event",
        json={"mode": "congestion_4", "cells": [paint_target]},
    )
    assert ev_cong.status_code == 200
    assert any(r == paint_target[0] and c == paint_target[1] and mult == 4.0 for r, c, mult in ev_cong.json()["congestion_cells"])

    # Compare B5_HeavyMLP vs B6a_SGD on modified map
    cmp_res = client.post(
        f"/api/session/{sid}/compare",
        json={
            "left_planner": "B5_HeavyMLP",
            "right_planner": "B6a_SGD",
            "start": start,
            "goal": goal,
            "w": 1.5,
            "capture_trace": True,
        },
    )
    assert cmp_res.status_code == 200
    cmp = cmp_res.json()
    assert cmp["reachable"] is True
    assert cmp["w_num"] == 3 and cmp["w_den"] == 2
    for side_key in ("left", "right"):
        side = cmp[side_key]
        assert side["found"] is True
        assert side["bound_pass"] is True
        assert side["cost"] * cmp["w_den"] <= cmp["w_num"] * side["c_star"]
        assert side["path"][0] == start and side["path"][-1] == goal
        assert len(side["expanded_cells"]) == side["expansions"]
        assert side["total_time_ns"] == side["search_time_ns"] + side["preproc_time_ns"]

    # Inspect cell exact parity against QueryFeatureContext
    inspect_cell = free_cells[10]
    insp_res = client.post(
        f"/api/session/{sid}/inspect-cell",
        json={"cell": inspect_cell, "goal": goal},
    )
    assert insp_res.status_code == 200
    insp = insp_res.json()
    assert list(insp["features"].keys()) == list(FEATURE_NAMES)
    backend_state = app.state.backend
    current_map = backend_state._get_session(sid).current_map
    ctx = QueryFeatureContext(current_map, current_map.rc_to_index(goal[0], goal[1]))
    expected_vec = list(ctx.extract(current_map.rc_to_index(inspect_cell[0], inspect_cell[1])))
    for got_v, exp_v in zip(insp["feature_vector"], expected_vec):
        assert abs(got_v - exp_v) < 1e-12

    pred_models = {p["model"]: p for p in insp["predictions"]}
    for expected_m in ("B6a_SGD", "B6a_Ridge", "B6b_LinSVR", "B6c_MLP16", "B5_HeavyMLP"):
        assert expected_m in pred_models
        p = pred_models[expected_m]
        assert p["h_hat"] >= p["h_adm"] - 1e-9

    # Reset restores baseline obstacles/costs
    ev_reset = client.post(f"/api/session/{sid}/event", json={"mode": "reset", "cells": []})
    assert ev_reset.status_code == 200
    reset_data = ev_reset.json()
    assert reset_data["dynamic_obstacles"] == []
    assert reset_data["congestion_cells"] == []
    assert reset_data["free_cells"] == 5699


def test_negative_edge_cases_and_unreachable_handling(client: TestClient) -> None:
    # 404 unknown session / map
    assert client.post("/api/session", json={"map_id": "nonexistent-map"}).status_code == 404
    assert (
        client.post("/api/session/missing123/event", json={"scenario": "S1", "k": 0.05}).status_code
        == 404
    )
    assert (
        client.post(
            "/api/session/missing123/compare",
            json={"start": [1, 1], "goal": [2, 2], "w": 1.5},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/session/missing123/inspect-cell",
            json={"cell": [1, 1], "goal": [2, 2]},
        ).status_code
        == 404
    )

    sess = client.post("/api/session", json={"map_id": "warehouse-10-20-10-2-1", "seed": 3}).json()
    sid = sess["session_id"]
    h_grid, w_grid = sess["height"], sess["width"]
    start = sess["default_start"]
    goal = sess["default_goal"]

    # Out-of-bounds 422
    assert (
        client.post(
            f"/api/session/{sid}/event",
            json={"mode": "block", "cells": [[h_grid, 0]]},
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/session/{sid}/compare",
            json={"start": [-1, 0], "goal": goal, "w": 1.5},
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/session/{sid}/inspect-cell",
            json={"cell": [0, w_grid + 5], "goal": goal},
        ).status_code
        == 422
    )

    # Invalid w / k / mutually exclusive mode & scenario
    assert (
        client.post(
            f"/api/session/{sid}/compare",
            json={"start": start, "goal": goal, "w": 0.8},
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/session/{sid}/event",
            json={"scenario": "S1", "k": 0.25},
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/session/{sid}/event",
            json={"scenario": "S1", "mode": "reset"},
        ).status_code
        == 422
    )

    # Unreachable goal (wall off goal's 4 neighbors in bounds)
    sr, sc = goal
    neighbors = [
        [nr, nc]
        for nr, nc in ((sr + 1, sc), (sr - 1, sc), (sr, sc + 1), (sr, sc - 1))
        if 0 <= nr < h_grid and 0 <= nc < w_grid and [nr, nc] != start
    ]
    assert client.post(f"/api/session/{sid}/event", json={"mode": "block", "cells": neighbors}).status_code == 200
    unreach = client.post(
        f"/api/session/{sid}/compare",
        json={
            "left_planner": "B1_AStar",
            "right_planner": "B6b_LinSVR",
            "start": start,
            "goal": goal,
            "w": 1.2,
        },
    )
    assert unreach.status_code == 200
    udata = unreach.json()
    assert udata["reachable"] is False
    assert udata["c_star"] is None
    assert (
        udata["left"]["found"] is False
        and udata["left"]["cost"] is None
        and udata["left"]["bound_pass"] is None
        and udata["left"]["suboptimality_ratio"] is None
        and udata["left"]["status"] == "unreachable"
        and udata["left"]["path"] == []
    )
    assert (
        udata["right"]["found"] is False
        and udata["right"]["cost"] is None
        and udata["right"]["bound_pass"] is None
        and udata["right"]["suboptimality_ratio"] is None
        and udata["right"]["status"] == "unreachable"
    )

    # Reject start == goal with 400
    assert (
        client.post(
            f"/api/session/{sid}/compare",
            json={"start": start, "goal": start, "w": 1.5},
        ).status_code
        == 400
    )

    # Reject manually blocking active start or goal cell with 400
    assert (
        client.post(
            f"/api/session/{sid}/event",
            json={"mode": "block", "cells": [start]},
        ).status_code
        == 400
    )
    assert (
        client.post(
            f"/api/session/{sid}/event",
            json={"mode": "block", "cells": [goal]},
        ).status_code
        == 400
    )

    # Reject compare when start or goal cell is blocked (from previous wall-off neighbor) with 400
    if neighbors:
        assert (
            client.post(
                f"/api/session/{sid}/compare",
                json={"start": neighbors[0], "goal": goal, "w": 1.5},
            ).status_code
            == 400
        )


def test_static_frontend_assets_served(client: TestClient) -> None:
    index = client.get("/")
    assert index.status_code == 200
    assert "Warehouse Focal Search" in index.text
    assert 'type="checkbox"' not in index.text
    assert "FOCAL-TWIN" not in index.text
    assert "MISSION CONTROL" not in index.text
    assert client.get("/favicon.ico").status_code == 200

    # Verify built Vite /assets/ JS & CSS bundles are served cleanly
    asset_urls = re.findall(r'(?:src|href)="(/assets/[^"]+)"', index.text)
    assert any(url.endswith(".js") for url in asset_urls), f"Expected Vite JS bundle in {index.text}"
    assert any(url.endswith(".css") for url in asset_urls), f"Expected Vite CSS bundle in {index.text}"

    css_joined = ""
    for url in asset_urls:
        res = client.get(url)
        assert res.status_code == 200, f"Built asset {url} failed"
        assert len(res.text) > 100
        if url.endswith(".css"):
            css_joined += res.text

    assert "#eceae4" in css_joined.lower()
    assert "#1d4ed8" in css_joined.lower()
    assert "#ff7a1a" in css_joined.lower()


def test_all_scenarios_paint_modes_and_planners_on_movingai_and_synthetic(
    client: TestClient,
) -> None:
    maps = client.get("/api/maps").json()["maps"]
    synth_map_id = next(m["map_id"] for m in maps if m["category"] == "set_c_test")

    sess = client.post("/api/session", json={"map_id": synth_map_id, "seed": 19}).json()
    sid = sess["session_id"]
    w_grid = sess["width"]
    start = sess["default_start"]
    goal = sess["default_goal"]

    # Protected start/goal remain free across S1-S3 + S0 reset
    for sc in ("S1", "S2", "S3", "S0"):
        ev = client.post(
            f"/api/session/{sid}/event",
            json={"scenario": sc, "k": 0.01, "seed": 5, "protected_cells": [start, goal]},
        )
        assert ev.status_code == 200
        dyn_obs = ev.json()["dynamic_obstacles"]
        assert start not in dyn_obs and goal not in dyn_obs

    free_cell = next(
        [i // w_grid, i % w_grid]
        for i, o in enumerate(sess["obstacles"])
        if o == 0 and [i // w_grid, i % w_grid] not in (start, goal)
    )
    for mode, expected_mult in (("congestion_1.5", 1.5), ("congestion_2", 2.0)):
        ev_m = client.post(f"/api/session/{sid}/event", json={"mode": mode, "cells": [free_cell]})
        assert ev_m.status_code == 200
        assert any(
            r == free_cell[0] and c == free_cell[1] and abs(mult - expected_mult) < 1e-9
            for r, c, mult in ev_m.json()["congestion_cells"]
        )

    ev_clear = client.post(
        f"/api/session/{sid}/event", json={"mode": "unblock", "cells": [free_cell]}
    )
    assert ev_clear.status_code == 200
    assert not any(
        r == free_cell[0] and c == free_cell[1] for r, c, _ in ev_clear.json()["congestion_cells"]
    )

    cmp_all = client.post(
        f"/api/session/{sid}/compare",
        json={
            "left_planner": "B4b_Tuned",
            "right_planner": "B6c_MLP16",
            "start": start,
            "goal": goal,
            "w": 1.5,
        },
    )
    assert cmp_all.status_code == 200
    data = cmp_all.json()
    assert data["left"]["bound_pass"] is True and data["right"]["bound_pass"] is True

    cmp_greedy = client.post(
        f"/api/session/{sid}/compare",
        json={
            "left_planner": "B3_Greedy",
            "right_planner": "RBF_SVR",
            "start": start,
            "goal": goal,
            "w": 2.0,
        },
    )
    assert cmp_greedy.status_code == 200
    gdata = cmp_greedy.json()
    assert gdata["left"]["bounded"] is False
    assert gdata["left"]["bound_pass"] is None
    assert gdata["left"]["status"] == "unbounded"
    assert gdata["right"]["bounded"] is True
    assert gdata["right"]["bound_pass"] is True


def test_repeated_s4_events_remain_reachable_without_stacking(client: TestClient) -> None:
    sess = client.post("/api/session", json={"map_id": "synth_set_c_test_00_s3000", "seed": 5}).json()
    sid = sess["session_id"]
    base_free = sess["free_cells"]
    start = sess["default_start"]
    goal = sess["default_goal"]

    free_counts: list[int] = []
    for _ in range(6):
        ev = client.post(
            f"/api/session/{sid}/event",
            json={
                "scenario": "S4",
                "k": 0.10,
                "seed": 0,
                "start": start,
                "goal": goal,
                "protected_cells": [start, goal],
            },
        )
        assert ev.status_code == 200
        ev_data = ev.json()
        free_counts.append(ev_data["free_cells"])
        # Applied onto base_map rather than infinitely stacking obstacles down to 0
        assert ev_data["free_cells"] >= int(base_free * 0.78)

        cmp_res = client.post(
            f"/api/session/{sid}/compare",
            json={
                "left_planner": "B5_Batch",
                "right_planner": "B6a_Ridge",
                "start": start,
                "goal": goal,
                "w": 1.5,
                "capture_trace": False,
            },
        )
        assert cmp_res.status_code == 200
        cmp_data = cmp_res.json()
        assert cmp_data["reachable"] is True
        assert cmp_data["left"]["found"] is True
        assert cmp_data["right"]["found"] is True
        assert cmp_data["left"]["bound_pass"] is True
        assert cmp_data["right"]["bound_pass"] is True


def test_concurrent_edits_painted_base_persistence_validation_and_security_headers(
    client: TestClient,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    # Security headers on / and /api/health (B11)
    for url in ("/", "/api/health"):
        resp = client.get(url)
        assert resp.status_code == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "DENY"
        assert resp.headers.get("Referrer-Policy") == "no-referrer"

    sess = client.post("/api/session", json={"map_id": "warehouse-10-20-10-2-1", "seed": 7}).json()
    sid = sess["session_id"]
    w_grid = sess["width"]
    start = sess["default_start"]
    goal = sess["default_goal"]

    free_cells = [
        [i // w_grid, i % w_grid]
        for i, o in enumerate(sess["obstacles"])
        if o == 0 and [i // w_grid, i % w_grid] not in (start, goal)
    ]
    blocked_cell = next(
        [i // w_grid, i % w_grid]
        for i, o in enumerate(sess["obstacles"])
        if o == 1
    )

    # Concurrent apply_event "block" edits on two distinct cells preserve BOTH (B2)
    cell_a = free_cells[12]
    cell_b = free_cells[24]
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(
            lambda: client.post(f"/api/session/{sid}/event", json={"mode": "block", "cells": [cell_a]})
        )
        fut_b = pool.submit(
            lambda: client.post(f"/api/session/{sid}/event", json={"mode": "block", "cells": [cell_b]})
        )
        res_a, res_b = fut_a.result(), fut_b.result()
    assert res_a.status_code == 200 and res_b.status_code == 200

    # Verify both cell_a and cell_b survived in the latest state + painted wall persists across S4 (B4)
    ev_s4 = client.post(
        f"/api/session/{sid}/event",
        json={
            "scenario": "S4",
            "k": 0.05,
            "seed": 3,
            "start": start,
            "goal": goal,
            "reset_first": True,
        },
    )
    assert ev_s4.status_code == 200
    dyn_obs = ev_s4.json()["dynamic_obstacles"]
    assert cell_a in dyn_obs and cell_b in dyn_obs

    # Reset clears both scripted and painted edits back to base_map (B4)
    ev_reset = client.post(f"/api/session/{sid}/event", json={"mode": "reset", "cells": []})
    assert ev_reset.status_code == 200
    assert ev_reset.json()["dynamic_obstacles"] == []

    # Reject blocked start or goal supplied to apply_event with 400 (B7)
    assert (
        client.post(
            f"/api/session/{sid}/event",
            json={"scenario": "S1", "k": 0.05, "start": blocked_cell, "goal": goal},
        ).status_code
        == 400
    )
    assert (
        client.post(
            f"/api/session/{sid}/event",
            json={"scenario": "S1", "k": 0.05, "start": start, "goal": blocked_cell},
        ).status_code
        == 400
    )

    # Reject oversized cells payload (>5000) with 422 (B9)
    oversized = [free_cells[0]] * 5001
    assert (
        client.post(
            f"/api/session/{sid}/event",
            json={"mode": "congestion_4", "cells": oversized},
        ).status_code
        == 422
    )

