"""Phase 1 tests: pure-Python vs NumPy inference parity (< 1e-6) across all 4 model families."""

from __future__ import annotations

import numpy as np
import pytest

from src.eval.microbench import build_dummy_model_suite, run_microbenchmark_suite
from src.ml.features import N_FEATURES
from src.ml.inference import HeavyMLP, HeuristicModel, LinearModel, RBFSVR, ShallowMLP


def test_pure_python_vs_numpy_inference_parity_all_families() -> None:
    suite = build_dummy_model_suite(n_features=N_FEATURES, shallow_width=16, rbf_svs=200, seed=77)
    rng = np.random.default_rng(88)
    X = rng.normal(2.5, 4.0, size=(32, N_FEATURES))

    assert len(suite) == 4
    for name, (py_model, np_model) in suite.items():
        assert isinstance(py_model, HeuristicModel)
        assert isinstance(np_model, HeuristicModel)

        # Scalar parity (< 1e-6)
        for row in X.tolist():
            y_py = py_model.predict_one(row)
            y_np = np_model.predict_one(row)
            assert abs(y_py - y_np) < 1e-6, f"{name} scalar parity failed: {y_py} vs {y_np}"

        # Batch parity (< 1e-6)
        batch_py = py_model.predict_batch(X)
        batch_np = np_model.predict_batch(X)
        assert batch_py.shape == (32,)
        assert batch_np.shape == (32,)
        max_diff = float(np.max(np.abs(batch_py - batch_np)))
        assert max_diff < 1e-6, f"{name} batch parity failed: max_diff={max_diff}"


def test_configurable_shallow_mlp_widths_and_unscaled_models() -> None:
    rng = np.random.default_rng(19)
    X = rng.normal(0.0, 1.0, size=(10, N_FEATURES))

    for width in (8, 16, 32):
        W1 = rng.normal(0.0, 0.5, size=(width, N_FEATURES))
        b1 = rng.normal(0.0, 0.2, size=width)
        w2 = rng.normal(0.0, 0.5, size=width)
        b2 = 0.25
        m_py = ShallowMLP(W1, b1, w2, b2, backend="python", name=f"Shallow_{width}")
        m_np = m_py.with_backend("numpy")
        np.testing.assert_allclose(m_py.predict_batch(X), m_np.predict_batch(X), atol=1e-9)

    lin_py = LinearModel([0.1 * i for i in range(N_FEATURES)], bias=-1.5, backend="python")
    lin_np = lin_py.with_backend("numpy")
    np.testing.assert_allclose(lin_py.predict_batch(X), lin_np.predict_batch(X), atol=1e-9)

    rbf_py = RBFSVR(
        support_vectors=rng.normal(size=(15, N_FEATURES)),
        dual_coef=rng.normal(size=15),
        intercept=0.3,
        gamma=0.2,
        backend="python",
    )
    rbf_np = rbf_py.with_backend("numpy")
    np.testing.assert_allclose(rbf_py.predict_batch(X), rbf_np.predict_batch(X), atol=1e-9)

    h_py = HeavyMLP(
        weights=[rng.normal(size=(12, N_FEATURES)), rng.normal(size=(1, 12))],
        biases=[rng.normal(size=12), rng.normal(size=1)],
        backend="python",
    )
    h_np = h_py.with_backend("numpy")
    np.testing.assert_allclose(h_py.predict_batch(X), h_np.predict_batch(X), atol=1e-9)

    with pytest.raises(ValueError, match="Expected X shape"):
        lin_py.predict_batch(np.zeros((3, 5)))


def test_microbenchmark_suite_smoke() -> None:
    rows = run_microbenchmark_suite(iterations_fast=50, iterations_heavy=10, warmup=5, seed=42)
    assert len(rows) == 8  # 4 model families x 2 backends
    for r in rows:
        assert r.mean_us > 0.0
        assert r.median_us > 0.0
        assert r.p95_us >= r.median_us


def test_b5_batch_vs_heavy_mlp_search_parity() -> None:
    """B5_Batch and B5_HeavyMLP must match on expansions, cost, and path on MovingAI and set_c_test."""
    from src import DATA_DIR
    from src.env.dynamic_events import apply_dynamic_scenario, generate_stratified_instances
    from src.env.movingai_loader import load_configured_movingai_map
    from src.env.synthetic_gen import generate_split_maps
    from src.ml.inference import load_exported_model
    from src.search.focal_search import FocalSearchPlanner, focal_search

    model_path = DATA_DIR / "processed" / "models" / "B5_heavy_mlp.npz"
    assert model_path.is_file(), f"Missing exported model at {model_path}"

    heavy_model, _ = load_exported_model(model_path)
    p_single = FocalSearchPlanner(name="B5_HeavyMLP", model=heavy_model, batch_eval=False)
    p_batch = FocalSearchPlanner(name="B5_Batch", model=heavy_model, batch_eval=True)

    movingai = load_configured_movingai_map("warehouse-10-20-10-2-1")
    synth_test = generate_split_maps("set_c_test")[1]
    assert movingai is not None and synth_test is not None

    test_cases = [
        (synth_test, 1, (43, 44), (157, 37), 11, 10),
        (movingai, 7, None, None, 3, 2),
    ]
    for base_map, ev_seed, fixed_start, fixed_goal, w_num, w_den in test_cases:
        dyn = apply_dynamic_scenario(base_map, scenario="S2", k=0.05, seed=ev_seed).map_version
        if fixed_start is not None and fixed_goal is not None:
            pairs = [(fixed_start, fixed_goal)]
        else:
            batch = generate_stratified_instances(dyn, count_per_stratum=1, seed=ev_seed)
            pairs = [(inst.start, inst.goal) for inst in batch.instances]

        for start, goal in pairs:
            r_single = p_single.plan(dyn, start, goal, w_num=w_num, w_den=w_den)
            r_batch = p_batch.plan(dyn, start, goal, w_num=w_num, w_den=w_den)
            assert r_single.found == r_batch.found
            assert r_single.expansions == r_batch.expansions
            assert r_single.reopenings == r_batch.reopenings
            assert r_single.cost == r_batch.cost
            assert r_single.path == r_batch.path

            raw_s = focal_search(
                dyn, start, goal, w_num=w_num, w_den=w_den, model=heavy_model, batch_eval=False, capture_replay_data=True
            )
            raw_b = focal_search(
                dyn, start, goal, w_num=w_num, w_den=w_den, model=heavy_model, batch_eval=True, capture_replay_data=True
            )
            cs = raw_s.metadata["h_hat_cache"]
            cb = raw_b.metadata["h_hat_cache"]
            assert set(cs.keys()) == set(cb.keys())
            max_h_diff = max((abs(cs[k] - cb[k]) for k in cs), default=0.0)
            assert max_h_diff < 1e-5
