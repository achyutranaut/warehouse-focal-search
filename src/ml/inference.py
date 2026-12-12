"""Extracted pure-Python & NumPy weight runners plus batch evaluator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import numpy as np


@runtime_checkable
class HeuristicModel(Protocol):
    """Protocol for scalar and batched ML heuristic models used in Focal Search."""

    name: str
    n_features: int

    def predict_one(self, features: Sequence[float]) -> float:
        """Predict guidance value for a single feature vector."""
        ...

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """Predict guidance values for a batch of feature vectors of shape (N, n_features)."""
        ...


def _validate_feature_batch(X: np.ndarray, n_features: int) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != n_features:
        raise ValueError(f"Expected X shape (N, {n_features}), got {arr.shape}.")
    return arr


def _fold_affine_scaler_linear(
    weights: np.ndarray,
    bias: float,
    mean: np.ndarray | None,
    scale: np.ndarray | None,
) -> tuple[np.ndarray, float]:
    w = np.asarray(weights, dtype=np.float64).ravel()
    b = float(bias)
    if mean is not None or scale is not None:
        m = np.zeros_like(w) if mean is None else np.asarray(mean, dtype=np.float64).ravel()
        s = np.ones_like(w) if scale is None else np.asarray(scale, dtype=np.float64).ravel()
        inv_s = np.where(s != 0.0, 1.0 / s, 1.0)
        w_eff = w * inv_s
        b_eff = b - float(np.dot(w_eff, m))
        return w_eff, b_eff
    return w.copy(), b


def _fold_affine_scaler_layer(
    W1: np.ndarray,
    b1: np.ndarray,
    mean: np.ndarray | None,
    scale: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    W = np.asarray(W1, dtype=np.float64)
    b = np.asarray(b1, dtype=np.float64).ravel()
    if mean is not None or scale is not None:
        m = np.zeros(W.shape[1], dtype=np.float64) if mean is None else np.asarray(mean, dtype=np.float64).ravel()
        s = np.ones(W.shape[1], dtype=np.float64) if scale is None else np.asarray(scale, dtype=np.float64).ravel()
        inv_s = np.where(s != 0.0, 1.0 / s, 1.0)
        W_eff = W * inv_s[None, :]
        b_eff = b - W_eff @ m
        return W_eff, b_eff
    return W.copy(), b.copy()


class LinearModel:
    """Linear regression / LinearSVR model with pure-Python and NumPy weight runners."""

    def __init__(
        self,
        weights: Sequence[float] | np.ndarray,
        bias: float = 0.0,
        backend: str = "python",
        name: str = "LinearModel",
        mean: np.ndarray | None = None,
        scale: np.ndarray | None = None,
        residual_mode: bool = False,
    ) -> None:
        if backend not in ("python", "numpy"):
            raise ValueError(f"backend must be 'python' or 'numpy', got {backend!r}.")
        w_eff, b_eff = _fold_affine_scaler_linear(np.asarray(weights), bias, mean, scale)
        self.name = name
        self.backend = backend
        self.residual_mode = bool(residual_mode)
        self.n_features = int(w_eff.shape[0])
        self._w_np = w_eff
        self._b = float(b_eff)
        self._w_tup = tuple(float(v) for v in w_eff.tolist())

    def with_backend(self, backend: str) -> LinearModel:
        return LinearModel(
            self._w_np,
            self._b,
            backend=backend,
            name=self.name,
            residual_mode=self.residual_mode,
        )

    def _raw_one_python(self, features: Sequence[float]) -> float:
        w = self._w_tup
        if self.n_features == 10:
            return (
                w[0] * features[0]
                + w[1] * features[1]
                + w[2] * features[2]
                + w[3] * features[3]
                + w[4] * features[4]
                + w[5] * features[5]
                + w[6] * features[6]
                + w[7] * features[7]
                + w[8] * features[8]
                + w[9] * features[9]
                + self._b
            )
        if len(features) != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {len(features)}.")
        acc = self._b
        for wi, xi in zip(w, features):
            acc += wi * xi
        return acc

    def predict_one_python(self, features: Sequence[float]) -> float:
        raw = self._raw_one_python(features)
        if self.residual_mode:
            return float(features[2]) + (raw if raw > 0.0 else 0.0)
        return raw

    def predict_one_numpy(self, features: Sequence[float]) -> float:
        x = np.asarray(features, dtype=np.float64)
        raw = float(x @ self._w_np + self._b)
        if self.residual_mode:
            return float(features[2]) + (raw if raw > 0.0 else 0.0)
        return raw

    def predict_one(self, features: Sequence[float]) -> float:
        if self.backend == "python":
            return self.predict_one_python(features)
        return self.predict_one_numpy(features)

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        arr = _validate_feature_batch(X, self.n_features)
        if self.backend == "python":
            return np.array([self.predict_one_python(row) for row in arr.tolist()], dtype=np.float64)
        raw = arr @ self._w_np + self._b
        if self.residual_mode:
            return arr[:, 2] + np.maximum(0.0, raw)
        return raw


class ShallowMLP:
    """Single-hidden-layer ReLU MLP (default width=16) with pure-Python & NumPy runners."""

    def __init__(
        self,
        W1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: float,
        backend: str = "python",
        name: str = "ShallowMLP",
        mean: np.ndarray | None = None,
        scale: np.ndarray | None = None,
        residual_mode: bool = False,
    ) -> None:
        if backend not in ("python", "numpy"):
            raise ValueError(f"backend must be 'python' or 'numpy', got {backend!r}.")
        W1_eff, b1_eff = _fold_affine_scaler_layer(W1, b1, mean, scale)
        w2_arr = np.asarray(w2, dtype=np.float64).ravel()
        if W1_eff.ndim != 2 or W1_eff.shape[0] != b1_eff.shape[0] or W1_eff.shape[0] != w2_arr.shape[0]:
            raise ValueError("Incompatible ShallowMLP layer shapes.")

        self.name = name
        self.backend = backend
        self.residual_mode = bool(residual_mode)
        self.hidden_dim = int(W1_eff.shape[0])
        self.n_features = int(W1_eff.shape[1])

        self._W1_np = W1_eff
        self._W1_T_np = np.ascontiguousarray(W1_eff.T)
        self._b1_np = b1_eff
        self._w2_np = w2_arr
        self._b2 = float(b2)

        self._W1_py = tuple(tuple(float(v) for v in row) for row in W1_eff.tolist())
        self._b1_py = tuple(float(v) for v in b1_eff.tolist())
        self._w2_py = tuple(float(v) for v in w2_arr.tolist())

    def with_backend(self, backend: str) -> ShallowMLP:
        return ShallowMLP(
            self._W1_np,
            self._b1_np,
            self._w2_np,
            self._b2,
            backend=backend,
            name=self.name,
            residual_mode=self.residual_mode,
        )

    def _raw_one_python(self, features: Sequence[float]) -> float:
        out = self._b2
        W1_py = self._W1_py
        b1_py = self._b1_py
        w2_py = self._w2_py
        if self.n_features == 10:
            x0, x1, x2, x3, x4, x5, x6, x7, x8, x9 = (
                features[0],
                features[1],
                features[2],
                features[3],
                features[4],
                features[5],
                features[6],
                features[7],
                features[8],
                features[9],
            )
            for j in range(self.hidden_dim):
                row = W1_py[j]
                z = (
                    row[0] * x0
                    + row[1] * x1
                    + row[2] * x2
                    + row[3] * x3
                    + row[4] * x4
                    + row[5] * x5
                    + row[6] * x6
                    + row[7] * x7
                    + row[8] * x8
                    + row[9] * x9
                    + b1_py[j]
                )
                if z > 0.0:
                    out += w2_py[j] * z
            return out

        for j in range(self.hidden_dim):
            z = b1_py[j]
            for wi, xi in zip(W1_py[j], features):
                z += wi * xi
            if z > 0.0:
                out += w2_py[j] * z
        return out

    def predict_one_python(self, features: Sequence[float]) -> float:
        raw = self._raw_one_python(features)
        if self.residual_mode:
            return float(features[2]) + (raw if raw > 0.0 else 0.0)
        return raw

    def predict_one_numpy(self, features: Sequence[float]) -> float:
        x = np.asarray(features, dtype=np.float64)
        h = np.maximum(0.0, x @ self._W1_T_np + self._b1_np)
        raw = float(h @ self._w2_np + self._b2)
        if self.residual_mode:
            return float(features[2]) + (raw if raw > 0.0 else 0.0)
        return raw

    def predict_one(self, features: Sequence[float]) -> float:
        if self.backend == "python":
            return self.predict_one_python(features)
        return self.predict_one_numpy(features)

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        arr = _validate_feature_batch(X, self.n_features)
        if self.backend == "python":
            return np.array([self.predict_one_python(row) for row in arr.tolist()], dtype=np.float64)
        h = np.maximum(0.0, arr @ self._W1_T_np + self._b1_np)
        raw = h @ self._w2_np + self._b2
        if self.residual_mode:
            return arr[:, 2] + np.maximum(0.0, raw)
        return raw


class HeavyMLP:
    """Multi-layer ReLU MLP (e.g., 3x256) with pure-Python and NumPy weight runners."""

    def __init__(
        self,
        weights: Sequence[np.ndarray],
        biases: Sequence[np.ndarray],
        backend: str = "numpy",
        name: str = "HeavyMLP",
        mean: np.ndarray | None = None,
        scale: np.ndarray | None = None,
        residual_mode: bool = False,
    ) -> None:
        if backend not in ("python", "numpy"):
            raise ValueError(f"backend must be 'python' or 'numpy', got {backend!r}.")
        if len(weights) < 2 or len(weights) != len(biases):
            raise ValueError("HeavyMLP requires at least 2 layers with matching weights and biases.")

        W0_eff, b0_eff = _fold_affine_scaler_layer(weights[0], biases[0], mean, scale)
        layers_W = [W0_eff] + [np.asarray(W, dtype=np.float64).copy() for W in weights[1:]]
        layers_b = [b0_eff] + [np.asarray(b, dtype=np.float64).ravel().copy() for b in biases[1:]]

        for idx in range(len(layers_W)):
            if layers_W[idx].ndim != 2 or layers_W[idx].shape[0] != layers_b[idx].shape[0]:
                raise ValueError(f"Invalid layer {idx} shapes in HeavyMLP.")
            if idx > 0 and layers_W[idx].shape[1] != layers_W[idx - 1].shape[0]:
                raise ValueError(f"Layer dimension mismatch at layer {idx}.")
        if layers_W[-1].shape[0] != 1:
            raise ValueError(f"Output layer must have 1 output unit, got {layers_W[-1].shape[0]}.")

        self.name = name
        self.backend = backend
        self.residual_mode = bool(residual_mode)
        self.n_features = int(layers_W[0].shape[1])

        self._layers_W_np = layers_W
        self._layers_WT_np = [np.ascontiguousarray(W.T) for W in layers_W]
        self._layers_b_np = layers_b
        self._hidden_W_py = [tuple(tuple(float(v) for v in row) for row in W.tolist()) for W in layers_W[:-1]]
        self._hidden_b_py = [tuple(float(v) for v in b.tolist()) for b in layers_b[:-1]]
        self._out_w_py = tuple(float(v) for v in layers_W[-1][0].tolist())
        self._out_b_py = float(layers_b[-1][0])

    def with_backend(self, backend: str) -> HeavyMLP:
        return HeavyMLP(
            self._layers_W_np,
            self._layers_b_np,
            backend=backend,
            name=self.name,
            residual_mode=self.residual_mode,
        )

    def predict_one_python(self, features: Sequence[float]) -> float:
        act = [float(v) for v in features]
        if len(act) != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {len(act)}.")
        for W_py, b_py in zip(self._hidden_W_py, self._hidden_b_py):
            nxt: list[float] = []
            for row, bj in zip(W_py, b_py):
                z = bj
                for wi, xi in zip(row, act):
                    z += wi * xi
                nxt.append(z if z > 0.0 else 0.0)
            act = nxt
        out = self._out_b_py
        for wi, xi in zip(self._out_w_py, act):
            out += wi * xi
        if self.residual_mode:
            return float(features[2]) + (out if out > 0.0 else 0.0)
        return out

    def predict_one_numpy(self, features: Sequence[float]) -> float:
        a = np.asarray(features, dtype=np.float64)
        for WT, b in zip(self._layers_WT_np[:-1], self._layers_b_np[:-1]):
            a = np.maximum(0.0, a @ WT + b)
        raw = float((a @ self._layers_WT_np[-1])[0] + self._layers_b_np[-1][0])
        if self.residual_mode:
            return float(features[2]) + (raw if raw > 0.0 else 0.0)
        return raw

    def predict_one(self, features: Sequence[float]) -> float:
        if self.backend == "python":
            return self.predict_one_python(features)
        return self.predict_one_numpy(features)

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        arr = _validate_feature_batch(X, self.n_features)
        if self.backend == "python":
            return np.array([self.predict_one_python(row) for row in arr.tolist()], dtype=np.float64)
        a = arr
        for WT, b in zip(self._layers_WT_np[:-1], self._layers_b_np[:-1]):
            a = np.maximum(0.0, a @ WT + b)
        raw = (a @ self._layers_WT_np[-1] + self._layers_b_np[-1]).ravel()
        if self.residual_mode:
            return arr[:, 2] + np.maximum(0.0, raw)
        return raw


class RBFSVR:
    """RBF-kernel SVR runner supporting pure-Python and NumPy weight evaluation."""

    def __init__(
        self,
        support_vectors: np.ndarray,
        dual_coef: np.ndarray,
        intercept: float,
        gamma: float,
        backend: str = "numpy",
        name: str = "RBFSVR",
        mean: np.ndarray | None = None,
        scale: np.ndarray | None = None,
        residual_mode: bool = False,
    ) -> None:
        if backend not in ("python", "numpy"):
            raise ValueError(f"backend must be 'python' or 'numpy', got {backend!r}.")
        sv = np.asarray(support_vectors, dtype=np.float64)
        alpha = np.asarray(dual_coef, dtype=np.float64).ravel()
        if sv.ndim != 2 or sv.shape[0] != alpha.shape[0]:
            raise ValueError("Incompatible RBFSVR support_vectors and dual_coef shapes.")
        if gamma <= 0.0 or not math.isfinite(gamma):
            raise ValueError(f"gamma must be positive and finite, got {gamma}.")

        self.name = name
        self.backend = backend
        self.residual_mode = bool(residual_mode)
        self.n_sv = int(sv.shape[0])
        self.n_features = int(sv.shape[1])
        self.gamma = float(gamma)
        self._b = float(intercept)

        self._sv_np = np.ascontiguousarray(sv)
        self._sv_norm2_np = np.sum(self._sv_np * self._sv_np, axis=1)
        self._alpha_np = alpha

        if mean is not None or scale is not None:
            m = np.zeros(self.n_features, dtype=np.float64) if mean is None else np.asarray(mean, dtype=np.float64).ravel()
            s = np.ones(self.n_features, dtype=np.float64) if scale is None else np.asarray(scale, dtype=np.float64).ravel()
            inv_s = np.where(s != 0.0, 1.0 / s, 1.0)
            self._mean_np: np.ndarray | None = m
            self._inv_s_np: np.ndarray | None = inv_s
            self._mean_py: tuple[float, ...] | None = tuple(float(v) for v in m.tolist())
            self._inv_s_py: tuple[float, ...] | None = tuple(float(v) for v in inv_s.tolist())
        else:
            self._mean_np = None
            self._inv_s_np = None
            self._mean_py = None
            self._inv_s_py = None

        self._sv_py = tuple(tuple(float(v) for v in row) for row in self._sv_np.tolist())
        self._alpha_py = tuple(float(v) for v in alpha.tolist())

    def with_backend(self, backend: str) -> RBFSVR:
        scale = None if self._inv_s_np is None else (1.0 / self._inv_s_np)
        return RBFSVR(
            support_vectors=self._sv_np,
            dual_coef=self._alpha_np,
            intercept=self._b,
            gamma=self.gamma,
            backend=backend,
            name=self.name,
            mean=self._mean_np,
            scale=scale,
            residual_mode=self.residual_mode,
        )

    def predict_one_python(self, features: Sequence[float]) -> float:
        if len(features) != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {len(features)}.")
        if self._mean_py is not None and self._inv_s_py is not None:
            x = [(xi - mi) * si for xi, mi, si in zip(features, self._mean_py, self._inv_s_py)]
        else:
            x = [float(xi) for xi in features]

        acc = self._b
        ng = -self.gamma
        exp = math.exp
        for sv_row, a_i in zip(self._sv_py, self._alpha_py):
            d2 = 0.0
            for xj, sj in zip(x, sv_row):
                diff = xj - sj
                d2 += diff * diff
            acc += a_i * exp(ng * d2)
        if self.residual_mode:
            return float(features[2]) + (acc if acc > 0.0 else 0.0)
        return acc

    def predict_one_numpy(self, features: Sequence[float]) -> float:
        x = np.asarray(features, dtype=np.float64)
        if self._mean_np is not None and self._inv_s_np is not None:
            x = (x - self._mean_np) * self._inv_s_np
        diff = self._sv_np - x
        d2 = np.einsum("ij,ij->i", diff, diff)
        raw = float(np.exp(-self.gamma * d2) @ self._alpha_np + self._b)
        if self.residual_mode:
            return float(features[2]) + (raw if raw > 0.0 else 0.0)
        return raw

    def predict_one(self, features: Sequence[float]) -> float:
        if self.backend == "python":
            return self.predict_one_python(features)
        return self.predict_one_numpy(features)

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        arr = _validate_feature_batch(X, self.n_features)
        if self.backend == "python":
            return np.array([self.predict_one_python(row) for row in arr.tolist()], dtype=np.float64)
        arr_in = arr
        if self._mean_np is not None and self._inv_s_np is not None:
            arr_in = (arr - self._mean_np) * self._inv_s_np
        x_norm2 = np.sum(arr_in * arr_in, axis=1, keepdims=True)
        d2 = np.maximum(0.0, x_norm2 + self._sv_norm2_np[None, :] - 2.0 * (arr_in @ self._sv_np.T))
        raw = np.exp(-self.gamma * d2) @ self._alpha_np + self._b
        if self.residual_mode:
            return arr[:, 2] + np.maximum(0.0, raw)
        return raw


class CalibratedHeuristicModel:
    """Probabilistically admissible wrapper: h_L = max(h_adm, h_hat - eps_q)."""

    def __init__(self, base_model: HeuristicModel, eps_q: float, name: str | None = None) -> None:
        self.base_model = base_model
        self.eps_q = float(eps_q)
        self.n_features = base_model.n_features
        self.name = name or f"{base_model.name}_cal"

    def predict_one(self, features: Sequence[float]) -> float:
        h_adm = float(features[2])
        h_hat = self.base_model.predict_one(features)
        return max(h_adm, h_hat - self.eps_q)

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        arr = _validate_feature_batch(X, self.n_features)
        h_adm = arr[:, 2]
        h_hat = self.base_model.predict_batch(arr)
        return np.maximum(h_adm, h_hat - self.eps_q)


def save_exported_model(
    model: LinearModel | ShallowMLP | HeavyMLP | RBFSVR,
    output_dir: Path | str,
    filename_stem: str | None = None,
    metadata: dict | None = None,
) -> tuple[Path, Path]:
    """Save standalone NumPy weights (.npz) and JSON metadata (.json) without sklearn/torch."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = filename_stem or model.name
    npz_path = out_dir / f"{stem}.npz"
    json_path = out_dir / f"{stem}.json"

    meta = dict(metadata or {})
    meta["name"] = model.name
    meta["n_features"] = model.n_features
    meta["residual_mode"] = bool(model.residual_mode)
    meta.setdefault("selected_backend", getattr(model, "backend", "python"))

    if isinstance(model, LinearModel):
        meta["model_family"] = "LinearModel"
        np.savez_compressed(npz_path, weights=model._w_np, bias=np.array([model._b], dtype=np.float64))
    elif isinstance(model, ShallowMLP):
        meta["model_family"] = "ShallowMLP"
        meta["hidden_dim"] = model.hidden_dim
        np.savez_compressed(
            npz_path,
            W1=model._W1_np,
            b1=model._b1_np,
            w2=model._w2_np,
            b2=np.array([model._b2], dtype=np.float64),
        )
    elif isinstance(model, HeavyMLP):
        meta["model_family"] = "HeavyMLP"
        meta["num_layers"] = len(model._layers_W_np)
        arrays: dict[str, np.ndarray] = {}
        for idx, (W, b) in enumerate(zip(model._layers_W_np, model._layers_b_np)):
            arrays[f"W{idx}"] = W
            arrays[f"b{idx}"] = b
        np.savez_compressed(npz_path, **arrays)
    elif isinstance(model, RBFSVR):
        meta["model_family"] = "RBFSVR"
        meta["gamma"] = model.gamma
        meta["n_sv"] = model.n_sv
        arrays = {
            "support_vectors": model._sv_np,
            "dual_coef": model._alpha_np,
            "intercept": np.array([model._b], dtype=np.float64),
        }
        if model._mean_np is not None and model._inv_s_np is not None:
            arrays["mean"] = model._mean_np
            arrays["scale"] = 1.0 / model._inv_s_np
        np.savez_compressed(npz_path, **arrays)
    else:
        raise TypeError(f"Unsupported model class for export: {type(model).__name__}")

    json_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return npz_path, json_path


def load_exported_model(
    model_path: Path | str,
    backend: str | None = None,
) -> tuple[LinearModel | ShallowMLP | HeavyMLP | RBFSVR, dict]:
    """Load standalone weights (.npz + .json) directly into pure-Python or NumPy runners."""
    p = Path(model_path)
    stem = p.with_suffix("")
    npz_path = stem.with_suffix(".npz")
    json_path = stem.with_suffix(".json")
    if not npz_path.is_file() or not json_path.is_file():
        raise FileNotFoundError(f"Expected both {npz_path} and {json_path} to exist.")

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    chosen_backend = backend or str(meta.get("selected_backend", "python"))
    family = meta["model_family"]
    name = str(meta["name"])
    residual_mode = bool(meta.get("residual_mode", False))

    with np.load(npz_path, allow_pickle=False) as data:
        if family == "LinearModel":
            model: LinearModel | ShallowMLP | HeavyMLP | RBFSVR = LinearModel(
                weights=data["weights"],
                bias=float(data["bias"][0]),
                backend=chosen_backend,
                name=name,
                residual_mode=residual_mode,
            )
        elif family == "ShallowMLP":
            model = ShallowMLP(
                W1=data["W1"],
                b1=data["b1"],
                w2=data["w2"],
                b2=float(data["b2"][0]),
                backend=chosen_backend,
                name=name,
                residual_mode=residual_mode,
            )
        elif family == "HeavyMLP":
            num_layers = int(meta["num_layers"])
            weights = [data[f"W{i}"] for i in range(num_layers)]
            biases = [data[f"b{i}"] for i in range(num_layers)]
            model = HeavyMLP(
                weights=weights,
                biases=biases,
                backend=chosen_backend,
                name=name,
                residual_mode=residual_mode,
            )
        elif family == "RBFSVR":
            mean = data["mean"] if "mean" in data else None
            scale = data["scale"] if "scale" in data else None
            model = RBFSVR(
                support_vectors=data["support_vectors"],
                dual_coef=data["dual_coef"],
                intercept=float(data["intercept"][0]),
                gamma=float(meta["gamma"]),
                backend=chosen_backend,
                name=name,
                mean=mean,
                scale=scale,
                residual_mode=residual_mode,
            )
        else:
            raise ValueError(f"Unknown model_family in {json_path}: {family!r}")

    return model, meta


__all__ = [
    "CalibratedHeuristicModel",
    "HeavyMLP",
    "HeuristicModel",
    "LinearModel",
    "RBFSVR",
    "ShallowMLP",
    "load_exported_model",
    "save_exported_model",
]
