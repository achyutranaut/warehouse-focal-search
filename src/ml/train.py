"""Training, hyperparameter calibration, quantile extraction, and weight export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR, LinearSVR
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src import DATA_DIR, load_yaml_config
from src.env.grid_map import COST_SCALE
from src.env.movingai_loader import load_configured_movingai_map
from src.eval.microbench import benchmark_predict_one
from src.ml.dataset_builder import (
    DatasetBundle,
    build_dynamic_snapshots_for_maps,
    sample_snapshot_dataset,
    verify_zero_map_leakage,
)
from src.ml.features import N_FEATURES
from src.ml.inference import (
    HeavyMLP,
    LinearModel,
    RBFSVR,
    ShallowMLP,
    load_exported_model,
    save_exported_model,
)


@dataclass(frozen=True, slots=True)
class EvalMetrics:
    """Regression & calibration error summary for a trained heuristic model."""

    rmse: float
    mae: float
    median_rel_err_pct: float
    mean_rel_err_pct: float
    eps_q95: float
    eps_q95_abs: float


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> EvalMetrics:
    """Compute RMSE, MAE, relative error %, and 95th-percentile overestimation quantile."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    err = yp - yt
    abs_err = np.abs(err)

    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(abs_err))

    nonzero = yt >= COST_SCALE
    if np.any(nonzero):
        rel_pct = (abs_err[nonzero] / yt[nonzero]) * 100.0
        med_rel = float(np.median(rel_pct))
        mean_rel = float(np.mean(rel_pct))
    else:
        med_rel = 0.0
        mean_rel = 0.0

    eps_q95 = float(np.quantile(err, 0.95))
    eps_q95_abs = float(np.quantile(abs_err, 0.95))
    return EvalMetrics(
        rmse=rmse,
        mae=mae,
        median_rel_err_pct=med_rel,
        mean_rel_err_pct=mean_rel,
        eps_q95=eps_q95,
        eps_q95_abs=eps_q95_abs,
    )


def residual_targets(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute non-negative detour/congestion residual delta_h = max(0, y - h_adm)."""
    return np.maximum(0.0, np.asarray(y, dtype=np.float64) - np.asarray(X[:, 2], dtype=np.float64))


def detour_sample_weights(delta_y: np.ndarray) -> np.ndarray:
    """Emphasize non-trivial detour/congestion samples (delta_h > 0) during training."""
    return np.where(delta_y > 0.0, 2.0, 0.5).astype(np.float64)


def _select_fastest_backend(
    model_obj: LinearModel | ShallowMLP | HeavyMLP | RBFSVR,
    sample_X: np.ndarray,
) -> tuple[str, float, float]:
    """Benchmark python vs numpy predict_one and return (selected_backend, py_us, np_us)."""
    rows = [tuple(float(v) for v in row) for row in sample_X[:64].tolist()]
    py_model = model_obj.with_backend("python")
    np_model = model_obj.with_backend("numpy")
    if isinstance(model_obj, (HeavyMLP, RBFSVR)):
        py_iters, np_iters = 15, 200
    else:
        py_iters, np_iters = 1000, 1000
    py_row = benchmark_predict_one(py_model, "python", rows, iterations=py_iters, warmup=min(5, py_iters))
    np_row = benchmark_predict_one(np_model, "numpy", rows, iterations=np_iters, warmup=min(20, np_iters))
    selected = "python" if py_row.median_us <= np_row.median_us else "numpy"
    return selected, py_row.median_us, np_row.median_us


class _TorchMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_sizes: Sequence[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, int(h)))
            layers.append(nn.ReLU())
            prev = int(h)
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _train_torch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hidden_sizes: Sequence[int],
    lr: float = 3e-3,
    epochs: int = 35,
    batch_size: int = 256,
    seed: int = 42,
    name: str = "TorchMLP",
    residual_target: bool = True,
) -> tuple[ShallowMLP | HeavyMLP, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    target_tr = residual_targets(X_train, y_train) if residual_target else y_train.astype(np.float64)
    sw_tr = detour_sample_weights(target_tr) if residual_target else np.ones_like(target_tr)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train).astype(np.float32)
    X_va_s = scaler.transform(X_val).astype(np.float32)

    ds = TensorDataset(
        torch.from_numpy(X_tr_s),
        torch.from_numpy(target_tr.astype(np.float32)),
        torch.from_numpy(sw_tr.astype(np.float32)),
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)

    net = _TorchMLP(X_train.shape[1], hidden_sizes)
    eff_lr = max(float(lr), 3e-3) if len(hidden_sizes) == 1 else float(lr)
    opt = torch.optim.Adam(net.parameters(), lr=eff_lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    X_va_t = torch.from_numpy(X_va_s)
    y_va_np = y_val.astype(np.float64)
    h_adm_va = X_val[:, 2].astype(np.float64)

    best_val_rmse = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for _ in range(epochs):
        net.train()
        for xb, yb, wb in loader:
            opt.zero_grad(set_to_none=True)
            pred = net(xb)
            diff = pred - yb
            loss = torch.mean(wb * diff * diff)
            loss.backward()
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            va_raw = net(X_va_t).numpy().astype(np.float64)
        va_hat = (h_adm_va + np.maximum(0.0, va_raw)) if residual_target else va_raw
        va_rmse = float(np.sqrt(np.mean((va_hat - y_va_np) ** 2)))
        if va_rmse < best_val_rmse:
            best_val_rmse = va_rmse
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()

    with torch.no_grad():
        torch_raw = net(X_va_t[:128]).numpy().astype(np.float64)
    torch_preds = (X_val[:128, 2] + np.maximum(0.0, torch_raw)) if residual_target else torch_raw

    linear_layers = [m for m in net.net if isinstance(m, nn.Linear)]
    weights = [layer.weight.detach().numpy().astype(np.float64) for layer in linear_layers]
    biases = [layer.bias.detach().numpy().astype(np.float64) for layer in linear_layers]

    if len(hidden_sizes) == 1:
        exported: ShallowMLP | HeavyMLP = ShallowMLP(
            W1=weights[0],
            b1=biases[0],
            w2=weights[1].ravel(),
            b2=float(biases[1][0]),
            backend="python",
            name=name,
            mean=scaler.mean_,
            scale=scaler.scale_,
            residual_mode=residual_target,
        )
    else:
        exported = HeavyMLP(
            weights=weights,
            biases=biases,
            backend="numpy",
            name=name,
            mean=scaler.mean_,
            scale=scaler.scale_,
            residual_mode=residual_target,
        )

    runner_preds = exported.predict_batch(X_val[:128])
    max_diff = float(np.max(np.abs(torch_preds - runner_preds)))
    if max_diff >= 1e-4:
        raise AssertionError(f"{name} export parity diff={max_diff} >= 1e-4")

    return exported, max_diff


def train_linear_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    alphas: Sequence[float] = (0.01, 0.1, 1.0, 10.0, 100.0),
    name: str = "B6a_ridge",
    residual_target: bool = True,
) -> tuple[LinearModel, dict[str, Any]]:
    target_tr = residual_targets(X_train, y_train) if residual_target else y_train
    sw_tr = detour_sample_weights(target_tr) if residual_target else None

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_va_s = scaler.transform(X_val)

    best_alpha = float(alphas[0])
    best_rmse = float("inf")
    best_est: Ridge | None = None
    for alpha in alphas:
        est = Ridge(alpha=float(alpha))
        est.fit(X_tr_s, target_tr, sample_weight=sw_tr)
        raw = est.predict(X_va_s)
        pred = (X_val[:, 2] + np.maximum(0.0, raw)) if residual_target else raw
        rmse = float(np.sqrt(np.mean((pred - y_val) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_alpha = float(alpha)
            best_est = est
    assert best_est is not None

    exported = LinearModel(
        weights=best_est.coef_,
        bias=float(best_est.intercept_),
        backend="python",
        name=name,
        mean=scaler.mean_,
        scale=scaler.scale_,
        residual_mode=residual_target,
    )
    sk_raw = best_est.predict(X_va_s[:128])
    sk_pred = (X_val[:128, 2] + np.maximum(0.0, sk_raw)) if residual_target else sk_raw
    max_diff = float(np.max(np.abs(sk_pred - exported.predict_batch(X_val[:128]))))
    return exported, {"alpha": best_alpha, "export_parity_diff": max_diff, "residual_mode": residual_target}


def train_linear_sgd(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    alphas: Sequence[float] = (1e-4, 1e-3, 1e-2),
    max_iter: int = 1000,
    seed: int = 42,
    name: str = "B6a_sgd",
    residual_target: bool = True,
) -> tuple[LinearModel, dict[str, Any]]:
    target_tr = residual_targets(X_train, y_train) if residual_target else y_train
    sw_tr = detour_sample_weights(target_tr) if residual_target else None

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_va_s = scaler.transform(X_val)

    best_alpha = float(alphas[0])
    best_rmse = float("inf")
    best_est: SGDRegressor | None = None
    for alpha in alphas:
        est = SGDRegressor(alpha=float(alpha), max_iter=max_iter, tol=1e-4, random_state=seed)
        est.fit(X_tr_s, target_tr, sample_weight=sw_tr)
        raw = est.predict(X_va_s)
        pred = (X_val[:, 2] + np.maximum(0.0, raw)) if residual_target else raw
        rmse = float(np.sqrt(np.mean((pred - y_val) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_alpha = float(alpha)
            best_est = est
    assert best_est is not None

    exported = LinearModel(
        weights=best_est.coef_,
        bias=float(best_est.intercept_[0]),
        backend="python",
        name=name,
        mean=scaler.mean_,
        scale=scaler.scale_,
        residual_mode=residual_target,
    )
    sk_raw = best_est.predict(X_va_s[:128])
    sk_pred = (X_val[:128, 2] + np.maximum(0.0, sk_raw)) if residual_target else sk_raw
    max_diff = float(np.max(np.abs(sk_pred - exported.predict_batch(X_val[:128]))))
    return exported, {"alpha": best_alpha, "export_parity_diff": max_diff, "residual_mode": residual_target}


def train_linear_svr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    C_grid: Sequence[float] = (0.01, 0.1, 1.0, 10.0),
    epsilon_grid: Sequence[float] = (0.05, 0.1),
    max_iter: int = 5000,
    seed: int = 42,
    name: str = "B6b_linear_svr",
    residual_target: bool = True,
) -> tuple[LinearModel, dict[str, Any]]:
    target_tr = residual_targets(X_train, y_train) if residual_target else y_train
    sw_tr = detour_sample_weights(target_tr) if residual_target else None

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_va_s = scaler.transform(X_val)

    best_params = (float(C_grid[0]), float(epsilon_grid[0]))
    best_rmse = float("inf")
    best_est: LinearSVR | None = None
    for c_val in C_grid:
        for eps in epsilon_grid:
            est = LinearSVR(
                C=float(c_val),
                epsilon=float(eps),
                max_iter=max_iter,
                random_state=seed,
                dual="auto",
            )
            est.fit(X_tr_s, target_tr, sample_weight=sw_tr)
            raw = est.predict(X_va_s)
            pred = (X_val[:, 2] + np.maximum(0.0, raw)) if residual_target else raw
            rmse = float(np.sqrt(np.mean((pred - y_val) ** 2)))
            if rmse < best_rmse:
                best_rmse = rmse
                best_params = (float(c_val), float(eps))
                best_est = est
    assert best_est is not None

    exported = LinearModel(
        weights=best_est.coef_,
        bias=float(best_est.intercept_[0]),
        backend="python",
        name=name,
        mean=scaler.mean_,
        scale=scaler.scale_,
        residual_mode=residual_target,
    )
    sk_raw = best_est.predict(X_va_s[:128])
    sk_pred = (X_val[:128, 2] + np.maximum(0.0, sk_raw)) if residual_target else sk_raw
    max_diff = float(np.max(np.abs(sk_pred - exported.predict_batch(X_val[:128]))))
    return exported, {
        "C": best_params[0],
        "epsilon": best_params[1],
        "export_parity_diff": max_diff,
        "residual_mode": residual_target,
    }


def train_rbf_svr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    C_grid: Sequence[float] = (1.0, 10.0),
    gamma_grid: Sequence[Any] = ("scale", 0.1),
    epsilon: float = 0.1,
    max_train_samples: int = 4000,
    seed: int = 42,
    name: str = "rbf_svr",
    residual_target: bool = True,
) -> tuple[RBFSVR, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    target_all = residual_targets(X_train, y_train) if residual_target else y_train
    if len(target_all) > max_train_samples:
        idx = rng.choice(len(target_all), size=max_train_samples, replace=False)
        X_sub, target_sub = X_train[idx], target_all[idx]
    else:
        X_sub, target_sub = X_train, target_all

    sw_sub = detour_sample_weights(target_sub) if residual_target else None
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_sub)
    X_va_s = scaler.transform(X_val)

    best_rmse = float("inf")
    best_cfg: dict[str, Any] = {}
    best_est: SVR | None = None
    for c_val in C_grid:
        for g_val in gamma_grid:
            est = SVR(kernel="rbf", C=float(c_val), gamma=g_val, epsilon=float(epsilon))
            est.fit(X_tr_s, target_sub, sample_weight=sw_sub)
            raw = est.predict(X_va_s)
            pred = (X_val[:, 2] + np.maximum(0.0, raw)) if residual_target else raw
            rmse = float(np.sqrt(np.mean((pred - y_val) ** 2)))
            if rmse < best_rmse:
                best_rmse = rmse
                best_cfg = {"C": float(c_val), "gamma_arg": str(g_val)}
                best_est = est
    assert best_est is not None

    gamma_num = float(best_est._gamma)
    exported = RBFSVR(
        support_vectors=best_est.support_vectors_,
        dual_coef=best_est.dual_coef_.ravel(),
        intercept=float(best_est.intercept_[0]),
        gamma=gamma_num,
        backend="numpy",
        name=name,
        mean=scaler.mean_,
        scale=scaler.scale_,
        residual_mode=residual_target,
    )
    sk_raw = best_est.predict(X_va_s[:128])
    sk_pred = (X_val[:128, 2] + np.maximum(0.0, sk_raw)) if residual_target else sk_raw
    max_diff = float(np.max(np.abs(sk_pred - exported.predict_batch(X_val[:128]))))
    best_cfg["n_sv"] = exported.n_sv
    best_cfg["gamma"] = gamma_num
    best_cfg["train_samples_used"] = int(len(target_sub))
    best_cfg["export_parity_diff"] = max_diff
    best_cfg["residual_mode"] = residual_target
    return exported, best_cfg


def tune_b4b_linear_baseline(
    X_val: np.ndarray,
    y_val: np.ndarray,
    name: str = "B4b_tuned_linear",
    residual_target: bool = True,
) -> tuple[LinearModel, dict[str, Any]]:
    """Hand-structured residual focal key on local/lookahead congestion tuned on set_b_val only."""
    h_adm = X_val[:, 2]
    loc_obs = X_val[:, 3]
    loc_cong = np.maximum(0.0, X_val[:, 4] - 1.0)
    la_obs = X_val[:, 5] + X_val[:, 6]
    la_cong = np.maximum(0.0, X_val[:, 7] - 1.0)

    best_rmse = float("inf")
    best_params = (0.0, 0.0, 0.0, 0.0, 0.0)
    for w_obs in (0.0, 8.0, 16.0, 32.0):
        for w_cong in (0.0, 8.0, 16.0, 32.0):
            for w_la_obs in (0.0, 4.0, 8.0, 16.0):
                for w_la_cong in (0.0, 4.0, 12.0, 24.0):
                    for bias in (0.0, 2.0):
                        delta = (
                            w_obs * loc_obs
                            + w_cong * loc_cong
                            + w_la_obs * la_obs
                            + w_la_cong * la_cong
                            + bias
                        )
                        pred = (h_adm + np.maximum(0.0, delta)) if residual_target else (h_adm + delta)
                        rmse = float(np.sqrt(np.mean((pred - y_val) ** 2)))
                        if rmse < best_rmse:
                            best_rmse = rmse
                            best_params = (w_obs, w_cong, w_la_obs, w_la_cong, bias)

    w_obs, w_cong, w_la_obs, w_la_cong, bias = best_params
    weights = np.zeros(N_FEATURES, dtype=np.float64)
    if not residual_target:
        weights[2] = 1.0
    weights[3] = w_obs
    weights[4] = w_cong
    weights[5] = w_la_obs
    weights[6] = w_la_obs
    weights[7] = w_la_cong
    eff_bias = bias - w_cong - w_la_cong

    exported = LinearModel(
        weights=weights,
        bias=eff_bias,
        backend="python",
        name=name,
        residual_mode=residual_target,
    )
    return exported, {
        "w_local_obs": w_obs,
        "w_local_cong": w_cong,
        "w_la_obs": w_la_obs,
        "w_la_cong": w_la_cong,
        "bias_offset": bias,
        "export_parity_diff": 0.0,
        "residual_mode": residual_target,
    }


def build_movingai_ood_eval_bundle(
    map_names: Sequence[str] = ("warehouse-10-20-10-2-1", "warehouse-10-20-10-2-2"),
    seed: int = 9090,
) -> DatasetBundle:
    """Build an OOD MovingAI evaluation dataset across S0/S1/S2/S4 snapshots."""
    base_maps = [load_configured_movingai_map(name) for name in map_names]
    snaps = build_dynamic_snapshots_for_maps(
        base_maps,
        split_name="movingai_ood",
        snapshots_per_map=3,
        seed=seed,
    )
    return sample_snapshot_dataset(
        snaps,
        goals_per_snapshot=2,
        samples_per_goal=200,
        seed=seed + 1,
    )


def compute_learning_curves(
    train_bundle: DatasetBundle,
    val_bundle: DatasetBundle,
    sizes: Sequence[int] = (500, 1500, 5000, 15000),
    seed: int = 42,
) -> dict[str, list[dict[str, float]]]:
    """Sweep training set size for residual Ridge and ShallowMLP_16."""
    rng = np.random.default_rng(seed)
    n_total = len(train_bundle.y)
    sweep = [s for s in sizes if s < n_total] + [n_total]
    curves: dict[str, list[dict[str, float]]] = {"B6a_ridge": [], "B6c_mlp_16": []}

    for n_sub in sweep:
        idx = rng.choice(n_total, size=n_sub, replace=False) if n_sub < n_total else np.arange(n_total)
        X_sub, y_sub = train_bundle.X[idx], train_bundle.y[idx]

        ridge, _ = train_linear_ridge(X_sub, y_sub, val_bundle.X, val_bundle.y)
        tr_m_r = compute_regression_metrics(y_sub, ridge.predict_batch(X_sub))
        va_m_r = compute_regression_metrics(val_bundle.y, ridge.predict_batch(val_bundle.X))
        curves["B6a_ridge"].append(
            {
                "train_size": float(n_sub),
                "train_rmse": tr_m_r.rmse,
                "val_rmse": va_m_r.rmse,
                "val_med_rel_pct": va_m_r.median_rel_err_pct,
            }
        )

        mlp, _ = _train_torch_mlp(
            X_sub,
            y_sub,
            val_bundle.X,
            val_bundle.y,
            hidden_sizes=[16],
            epochs=25,
            seed=seed,
            name="LC_MLP16",
        )
        tr_m_m = compute_regression_metrics(y_sub, mlp.predict_batch(X_sub))
        va_m_m = compute_regression_metrics(val_bundle.y, mlp.predict_batch(val_bundle.X))
        curves["B6c_mlp_16"].append(
            {
                "train_size": float(n_sub),
                "train_rmse": tr_m_m.rmse,
                "val_rmse": va_m_m.rmse,
                "val_med_rel_pct": va_m_m.median_rel_err_pct,
            }
        )
    return curves


def train_and_export_all_models(
    data_dir: Path | None = None,
    models_dir: Path | None = None,
    configs_dir: Path | None = None,
    seed: int = 42,
    mlp_epochs: int = 35,
) -> dict[str, Any]:
    """Train all Phase 2/3 residual models (dynamic + static ablations), calibrate, and export."""
    d_dir = data_dir if data_dir is not None else DATA_DIR / "processed"
    m_dir = models_dir if models_dir is not None else d_dir / "models"
    m_dir.mkdir(parents=True, exist_ok=True)

    train_static = DatasetBundle.load_npz(d_dir / "train_static.npz")
    train_dyn = DatasetBundle.load_npz(d_dir / "train_dynamic.npz")
    val_dyn = DatasetBundle.load_npz(d_dir / "val_dynamic.npz")

    verify_zero_map_leakage(train_static, val_dyn)
    verify_zero_map_leakage(train_dyn, val_dyn)

    ood_bundle = build_movingai_ood_eval_bundle(seed=9090)
    exp_cfg = load_yaml_config("experiments.yaml", configs_dir=configs_dir)
    models_cfg = exp_cfg["models"]

    records: list[dict[str, Any]] = []

    def finalize_and_save(
        model_obj: LinearModel | ShallowMLP | HeavyMLP | RBFSVR,
        extra_meta: dict[str, Any],
        train_split_tag: str,
        stem: str | None = None,
    ) -> None:
        sel_backend, py_us, np_us = _select_fastest_backend(model_obj, val_dyn.X)
        fast_runner = model_obj.with_backend(sel_backend)

        val_pred = fast_runner.predict_batch(val_dyn.X)
        val_m = compute_regression_metrics(val_dyn.y, val_pred)

        ood_pred = fast_runner.predict_batch(ood_bundle.X)
        ood_m = compute_regression_metrics(ood_bundle.y, ood_pred)

        meta = {
            "train_split": train_split_tag,
            "selected_backend": sel_backend,
            "python_us": py_us,
            "numpy_us": np_us,
            "val_metrics": {
                "rmse": val_m.rmse,
                "mae": val_m.mae,
                "median_rel_err_pct": val_m.median_rel_err_pct,
                "mean_rel_err_pct": val_m.mean_rel_err_pct,
                "eps_q95": val_m.eps_q95,
                "eps_q95_abs": val_m.eps_q95_abs,
            },
            "ood_metrics": {
                "rmse": ood_m.rmse,
                "mae": ood_m.mae,
                "median_rel_err_pct": ood_m.median_rel_err_pct,
                "mean_rel_err_pct": ood_m.mean_rel_err_pct,
                "eps_q95": ood_m.eps_q95,
            },
            **extra_meta,
        }
        npz_path, json_path = save_exported_model(fast_runner, m_dir, filename_stem=stem, metadata=meta)
        reloaded, _ = load_exported_model(npz_path)
        reload_diff = float(np.max(np.abs(fast_runner.predict_batch(val_dyn.X[:128]) - reloaded.predict_batch(val_dyn.X[:128]))))
        if reload_diff >= 1e-6:
            raise AssertionError(f"Reload parity mismatch for {fast_runner.name}: {reload_diff}")
        records.append({"stem": stem or fast_runner.name, "npz_path": str(npz_path), "json_path": str(json_path), **meta})

    # 1. Dynamic-trained full residual suite
    m_ridge, meta_r = train_linear_ridge(
        train_dyn.X, train_dyn.y, val_dyn.X, val_dyn.y, alphas=models_cfg["lr_ridge"]["alphas"], name="B6a_ridge"
    )
    finalize_and_save(m_ridge, meta_r, "train_dynamic")

    m_sgd, meta_s = train_linear_sgd(
        train_dyn.X,
        train_dyn.y,
        val_dyn.X,
        val_dyn.y,
        alphas=models_cfg["lr_sgd"]["alphas"],
        max_iter=int(models_cfg["lr_sgd"]["max_iter"]),
        seed=seed,
        name="B6a_sgd",
    )
    finalize_and_save(m_sgd, meta_s, "train_dynamic")

    m_lsvr, meta_lsvr = train_linear_svr(
        train_dyn.X,
        train_dyn.y,
        val_dyn.X,
        val_dyn.y,
        C_grid=models_cfg["linear_svr"]["C_grid"],
        epsilon_grid=models_cfg["linear_svr"]["epsilon_grid"],
        max_iter=int(models_cfg["linear_svr"]["max_iter"]),
        seed=seed,
        name="B6b_linear_svr",
    )
    finalize_and_save(m_lsvr, meta_lsvr, "train_dynamic")

    for width, key in ((8, "shallow_mlp_8"), (16, "shallow_mlp_16"), (32, "shallow_mlp_32")):
        cfg_m = models_cfg[key]
        m_mlp, pdiff = _train_torch_mlp(
            train_dyn.X,
            train_dyn.y,
            val_dyn.X,
            val_dyn.y,
            hidden_sizes=[width],
            lr=float(cfg_m["lr"]),
            epochs=mlp_epochs,
            batch_size=int(cfg_m["batch_size"]),
            seed=seed + width,
            name=f"B6c_mlp_{width}",
        )
        finalize_and_save(m_mlp, {"hidden_dim": width, "export_parity_diff": pdiff}, "train_dynamic")

    cfg_rbf = models_cfg["rbf_svr"]
    m_rbf, meta_rbf = train_rbf_svr(
        train_dyn.X,
        train_dyn.y,
        val_dyn.X,
        val_dyn.y,
        C_grid=cfg_rbf["C_grid"],
        gamma_grid=cfg_rbf["gamma_grid"],
        epsilon=float(cfg_rbf["epsilon_grid"][0]),
        max_train_samples=min(4000, int(cfg_rbf.get("max_train_samples", 4000))),
        seed=seed,
        name="rbf_svr",
    )
    finalize_and_save(m_rbf, meta_rbf, "train_dynamic")

    cfg_heavy = models_cfg["heavy_mlp_3x256"]
    m_heavy, pdiff_h = _train_torch_mlp(
        train_dyn.X,
        train_dyn.y,
        val_dyn.X,
        val_dyn.y,
        hidden_sizes=cfg_heavy["hidden_sizes"],
        lr=float(cfg_heavy["lr"]),
        epochs=min(mlp_epochs, 25),
        batch_size=max(512, int(cfg_heavy["batch_size"])),
        seed=seed + 256,
        name="B5_heavy_mlp",
    )
    finalize_and_save(m_heavy, {"hidden_sizes": list(cfg_heavy["hidden_sizes"]), "export_parity_diff": pdiff_h}, "train_dynamic")

    m_b4b, meta_b4b = tune_b4b_linear_baseline(val_dyn.X, val_dyn.y, name="B4b_tuned_linear")
    finalize_and_save(m_b4b, meta_b4b, "set_b_val_only")

    # 2. Static-trained ablation variants of primary lightweight models (B6a/b/c)
    m_ridge_st, meta_rs = train_linear_ridge(
        train_static.X, train_static.y, val_dyn.X, val_dyn.y, alphas=models_cfg["lr_ridge"]["alphas"], name="B6a_ridge_static"
    )
    finalize_and_save(m_ridge_st, meta_rs, "train_static")

    m_sgd_st, meta_ss = train_linear_sgd(
        train_static.X,
        train_static.y,
        val_dyn.X,
        val_dyn.y,
        alphas=models_cfg["lr_sgd"]["alphas"],
        max_iter=int(models_cfg["lr_sgd"]["max_iter"]),
        seed=seed,
        name="B6a_sgd_static",
    )
    finalize_and_save(m_sgd_st, meta_ss, "train_static")

    m_lsvr_st, meta_lsvrs = train_linear_svr(
        train_static.X,
        train_static.y,
        val_dyn.X,
        val_dyn.y,
        C_grid=models_cfg["linear_svr"]["C_grid"],
        epsilon_grid=models_cfg["linear_svr"]["epsilon_grid"],
        max_iter=int(models_cfg["linear_svr"]["max_iter"]),
        seed=seed,
        name="B6b_linear_svr_static",
    )
    finalize_and_save(m_lsvr_st, meta_lsvrs, "train_static")

    m_mlp16_st, pdiff_st = _train_torch_mlp(
        train_static.X,
        train_static.y,
        val_dyn.X,
        val_dyn.y,
        hidden_sizes=[16],
        lr=float(models_cfg["shallow_mlp_16"]["lr"]),
        epochs=mlp_epochs,
        batch_size=int(models_cfg["shallow_mlp_16"]["batch_size"]),
        seed=seed + 16,
        name="B6c_mlp_16_static",
    )
    finalize_and_save(m_mlp16_st, {"hidden_dim": 16, "export_parity_diff": pdiff_st}, "train_static")

    # 3. Learning curves
    curves = compute_learning_curves(train_dyn, val_dyn, seed=seed)
    (m_dir / "learning_curves.json").write_text(json.dumps(curves, indent=2), encoding="utf-8")

    summary = {"models": records, "learning_curves": curves}
    (m_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


__all__ = [
    "EvalMetrics",
    "build_movingai_ood_eval_bundle",
    "compute_learning_curves",
    "compute_regression_metrics",
    "detour_sample_weights",
    "residual_targets",
    "train_and_export_all_models",
    "train_linear_ridge",
    "train_linear_sgd",
    "train_linear_svr",
    "train_rbf_svr",
    "tune_b4b_linear_baseline",
]
