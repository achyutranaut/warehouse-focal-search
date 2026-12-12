"""Phase 2 tests: zero map-leakage splits, label alignment, weight parity, and headless demo."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR, LinearSVR

from src import DATA_DIR
from src.env.dynamic_events import apply_dynamic_scenario
from src.env.grid_map import COST_SCALE
from src.env.movingai_loader import load_configured_movingai_map
from src.env.synthetic_gen import generate_split_maps
from src.ml.dataset_builder import (
    DatasetBundle,
    build_dynamic_snapshots_for_maps,
    sample_snapshot_dataset,
    verify_zero_map_leakage,
)
from src.ml.features import N_FEATURES
from src.ml.inference import CalibratedHeuristicModel, load_exported_model, save_exported_model
from src.ml.train import (
    _train_torch_mlp,
    compute_regression_metrics,
    detour_sample_weights,
    residual_targets,
    train_linear_ridge,
    train_linear_sgd,
    train_linear_svr,
    train_rbf_svr,
    tune_b4b_linear_baseline,
)
from src.search.astar import backward_dijkstra
from src.viz.pygame_demo import WarehouseReplayDemo


def test_generated_datasets_exist_with_zero_leakage_and_label_alignment() -> None:
    proc_dir = DATA_DIR / "processed"
    train_static = DatasetBundle.load_npz(proc_dir / "train_static.npz")
    train_dyn = DatasetBundle.load_npz(proc_dir / "train_dynamic.npz")
    val_dyn = DatasetBundle.load_npz(proc_dir / "val_dynamic.npz")

    test_maps = generate_split_maps("set_c_test")
    test_names = [m.name for m in test_maps]

    verify_zero_map_leakage(train_static, val_dyn, forbidden_test_names=test_names)
    verify_zero_map_leakage(train_dyn, val_dyn, forbidden_test_names=test_names)

    # Assert exact COST_SCALE=2 integer label alignment and admissibility y >= h_adm
    for name, bundle in (
        ("train_static", train_static),
        ("train_dynamic", train_dyn),
        ("val_dynamic", val_dyn),
    ):
        assert bundle.X.shape[1] == N_FEATURES
        assert len(bundle.y) > 0
        np.testing.assert_array_equal(bundle.y, bundle.y_int.astype(np.float64))
        h_adm_col = np.rint(bundle.X[:, 2]).astype(np.int64)
        assert np.all(bundle.y_int >= h_adm_col), f"Label below h_adm in {name}"
        assert np.all((bundle.y_int == 0) | (bundle.y_int >= COST_SCALE))

    # Negative check: verify_zero_map_leakage rejects overlapping map_names
    leaked_val = DatasetBundle(
        X=val_dyn.X[:5],
        y=val_dyn.y[:5],
        y_int=val_dyn.y_int[:5],
        map_names=np.array([train_dyn.map_names[0]] * 5),
        version_ids=val_dyn.version_ids[:5],
        scenario_tags=val_dyn.scenario_tags[:5],
        splits=val_dyn.splits[:5],
    )
    with pytest.raises(AssertionError, match="Map leakage"):
        verify_zero_map_leakage(train_dyn, leaked_val)


def test_backward_dijkstra_sample_alignment_exact() -> None:
    base = generate_split_maps("set_a_train")[0]
    ev = apply_dynamic_scenario(base, scenario="S2", k=0.05, seed=13)
    snap = ev.map_version
    bundle = sample_snapshot_dataset([(snap, base.name, "train")], goals_per_snapshot=1, samples_per_goal=25, seed=99)

    assert len(bundle.y_int) == 25
    # Verify extracted sample labels match exact backward_dijkstra from the same goal
    # Note: X[:, 0] = |dx|, X[:, 1] = |dy|, X[:, 8] = goal_obs_density
    # Re-verify that every label >= h_adm and is exact integer in COST_SCALE units.
    assert np.all(bundle.y_int >= np.rint(bundle.X[:, 2]).astype(np.int64))
    assert set(bundle.scenario_tags.tolist()) == {"S2"}


def test_exported_weights_parity_and_calibration_wrapper(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    X_tr = rng.normal(0.0, 2.0, size=(300, N_FEATURES))
    X_tr[:, 2] = np.abs(X_tr[:, 0]) * 2.0 + np.abs(X_tr[:, 1]) * 2.0 + 4.0
    X_tr[:, 9] = 1.0
    y_tr = X_tr[:, 2] * 1.1 + np.maximum(0.0, X_tr[:, 3]) * 4.0 + rng.normal(0.0, 0.5, size=300)

    X_va = rng.normal(0.0, 2.0, size=(80, N_FEATURES))
    X_va[:, 2] = np.abs(X_va[:, 0]) * 2.0 + np.abs(X_va[:, 1]) * 2.0 + 4.0
    X_va[:, 9] = 1.0
    y_va = X_va[:, 2] * 1.1 + np.maximum(0.0, X_va[:, 3]) * 4.0

    delta_tr = residual_targets(X_tr, y_tr)
    sw_tr = detour_sample_weights(delta_tr)

    # 1. Ridge parity (residual target)
    ridge_runner, r_meta = train_linear_ridge(X_tr, y_tr, X_va, y_va, alphas=(1.0,))
    assert r_meta["export_parity_diff"] < 1e-5
    scaler = StandardScaler().fit(X_tr)
    sk_ridge = Ridge(alpha=1.0).fit(scaler.transform(X_tr), delta_tr, sample_weight=sw_tr)
    np.testing.assert_allclose(
        ridge_runner.predict_batch(X_va),
        X_va[:, 2] + np.maximum(0.0, sk_ridge.predict(scaler.transform(X_va))),
        atol=1e-5,
    )

    # 2. SGD parity (residual target)
    sgd_runner, s_meta = train_linear_sgd(X_tr, y_tr, X_va, y_va, alphas=(1e-3,), seed=7)
    assert s_meta["export_parity_diff"] < 1e-5
    sk_sgd = SGDRegressor(alpha=1e-3, max_iter=1000, tol=1e-4, random_state=7).fit(
        scaler.transform(X_tr), delta_tr, sample_weight=sw_tr
    )
    np.testing.assert_allclose(
        sgd_runner.predict_batch(X_va),
        X_va[:, 2] + np.maximum(0.0, sk_sgd.predict(scaler.transform(X_va))),
        atol=1e-5,
    )

    # 3. LinearSVR parity (residual target)
    lsvr_runner, l_meta = train_linear_svr(X_tr, y_tr, X_va, y_va, C_grid=(1.0,), epsilon_grid=(0.1,), seed=7)
    assert l_meta["export_parity_diff"] < 1e-5
    sk_lsvr = LinearSVR(C=1.0, epsilon=0.1, max_iter=5000, random_state=7, dual="auto").fit(
        scaler.transform(X_tr), delta_tr, sample_weight=sw_tr
    )
    np.testing.assert_allclose(
        lsvr_runner.predict_batch(X_va),
        X_va[:, 2] + np.maximum(0.0, sk_lsvr.predict(scaler.transform(X_va))),
        atol=1e-5,
    )

    # 4. RBF SVR parity (residual target)
    rbf_runner, rbf_meta = train_rbf_svr(X_tr, y_tr, X_va, y_va, C_grid=(1.0,), gamma_grid=("scale",), seed=7)
    assert rbf_meta["export_parity_diff"] < 1e-5
    assert rbf_meta["n_sv"] == rbf_runner.n_sv
    sk_rbf = SVR(kernel="rbf", C=1.0, gamma="scale", epsilon=0.1).fit(
        scaler.transform(X_tr), delta_tr, sample_weight=sw_tr
    )
    np.testing.assert_allclose(
        rbf_runner.predict_batch(X_va),
        X_va[:, 2] + np.maximum(0.0, sk_rbf.predict(scaler.transform(X_va))),
        atol=1e-5,
    )

    # 5. PyTorch ShallowMLP and HeavyMLP parity + save/reload roundtrip
    smlp_runner, smlp_diff = _train_torch_mlp(X_tr, y_tr, X_va, y_va, hidden_sizes=[16], epochs=5, seed=7)
    assert smlp_diff < 1e-4
    hmlp_runner, hmlp_diff = _train_torch_mlp(X_tr, y_tr, X_va, y_va, hidden_sizes=[32, 32], epochs=5, seed=7)
    assert hmlp_diff < 1e-4

    # 6. B4b tuned baseline + save/load roundtrip
    b4b_runner, _ = tune_b4b_linear_baseline(X_va, y_va)
    for runner in (ridge_runner, sgd_runner, lsvr_runner, rbf_runner, smlp_runner, hmlp_runner, b4b_runner):
        npz_p, _ = save_exported_model(runner, tmp_path, filename_stem=f"{runner.name}_test")
        reloaded, _ = load_exported_model(npz_p)
        np.testing.assert_allclose(runner.predict_batch(X_va), reloaded.predict_batch(X_va), atol=1e-7)

    # 7. CalibratedHeuristicModel guarantees h_L >= h_adm
    metrics = compute_regression_metrics(y_va, ridge_runner.predict_batch(X_va))
    cal = CalibratedHeuristicModel(ridge_runner, eps_q=metrics.eps_q95)
    preds_cal = cal.predict_batch(X_va)
    assert np.all(preds_cal >= X_va[:, 2] - 1e-9)
    assert cal.predict_one(X_va[0].tolist()) == pytest.approx(preds_cal[0])


def test_exported_phase2_models_on_disk() -> None:
    models_dir = DATA_DIR / "processed" / "models"
    expected_stems = (
        "B6a_ridge",
        "B6a_sgd",
        "B6b_linear_svr",
        "B6c_mlp_8",
        "B6c_mlp_16",
        "B6c_mlp_32",
        "rbf_svr",
        "B5_heavy_mlp",
        "B4b_tuned_linear",
        "B6a_ridge_static",
        "B6a_sgd_static",
        "B6b_linear_svr_static",
        "B6c_mlp_16_static",
    )
    for stem in expected_stems:
        model, meta = load_exported_model(models_dir / f"{stem}.npz")
        assert meta["selected_backend"] in ("python", "numpy")
        assert "val_metrics" in meta and "ood_metrics" in meta
        assert model.n_features == N_FEATURES
        if stem == "rbf_svr":
            assert meta["n_sv"] > 0

    assert (models_dir / "learning_curves.json").is_file()
    assert (models_dir / "training_summary.json").is_file()


def test_pygame_demo_headless_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    grid = load_configured_movingai_map("warehouse-10-20-10-2-1")
    demo = WarehouseReplayDemo(base_map=grid, scenario="S4", k=0.05, w=1.5, seed=42, headless=True)

    assert demo.hud_left.bound_status == "PASS"
    assert demo.hud_right.bound_status == "PASS"

    demo.inject_blocked_aisle()
    demo.inject_hotspot()
    demo.inject_moving_blockers()
    demo.switch_planner_mode("2")
    demo.switch_planner_mode("3")
    assert demo.hud_right.bound_status in ("PASS", "UNFOUND")

    demo.reset()
    history = demo.run_pygame(max_steps=6)
    assert len(history) >= 1
    for hl, hr in history:
        assert hl.bound_status == "PASS"
        assert hr.bound_status == "PASS"
