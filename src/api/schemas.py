"""Strict Pydantic v2 schemas for the FastAPI warehouse simulation & benchmark API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ScenarioName = Literal["S0", "S1", "S2", "S3", "S4"]
EditModeName = Literal["block", "unblock", "congestion_1.5", "congestion_2", "congestion_4", "reset"]
PlannerName = Literal[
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
]
ALLOWED_WEIGHTS: tuple[float, ...] = (1.1, 1.2, 1.5, 2.0)
ALLOWED_K_VALUES: tuple[float, ...] = (0.01, 0.05, 0.10)


def _validate_rc_pair(val: list[int], field_name: str = "coord") -> list[int]:
    if len(val) != 2:
        raise ValueError(f"{field_name} must be [row, col] with length 2, got length {len(val)}.")
    return [int(val[0]), int(val[1])]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    map_ids: list[str]
    model_ids: list[str]
    planner_ids: list[str]
    results_available: bool
    available_result_files: list[str]


class MapSummary(BaseModel):
    map_id: str
    category: Literal["movingai", "set_c_test"]
    width: int
    height: int
    free_cells: int


class MapsListResponse(BaseModel):
    maps: list[MapSummary]


class CreateSessionRequest(BaseModel):
    map_id: str = Field(..., min_length=1)
    seed: int = 42


class SessionResponse(BaseModel):
    session_id: str
    map_id: str
    version_id: str
    version_num: int = 1
    width: int
    height: int
    free_cells: int
    cost_scale: int
    obstacles: list[int]
    cost_grid: list[int]
    default_start: list[int]
    default_goal: list[int]
    preproc_ns: int
    preproc_time_ns: int


class SessionEventRequest(BaseModel):
    scenario: ScenarioName | None = None
    k: float = 0.05
    seed: int = 0
    reset_first: bool = True
    protected_cells: list[list[int]] = Field(default_factory=list, max_length=5000)
    start: list[int] | None = None
    goal: list[int] | None = None
    mode: EditModeName | None = None
    cells: list[list[int]] = Field(default_factory=list, max_length=5000)

    @field_validator("k")
    @classmethod
    def _check_k(cls, v: float) -> float:
        for allowed in ALLOWED_K_VALUES:
            if abs(float(v) - allowed) < 1e-9:
                return allowed
        raise ValueError(f"k must be one of {ALLOWED_K_VALUES}, got {v}.")

    @field_validator("protected_cells", "cells")
    @classmethod
    def _check_cell_pairs(cls, v: list[list[int]]) -> list[list[int]]:
        return [_validate_rc_pair(item, "cell") for item in v]

    @field_validator("start", "goal")
    @classmethod
    def _check_optional_endpoint(cls, v: list[int] | None) -> list[int] | None:
        if v is None:
            return None
        return _validate_rc_pair(v, "endpoint")

    @model_validator(mode="after")
    def _check_either_scenario_or_mode(self) -> SessionEventRequest:
        has_scenario = self.scenario is not None
        has_mode = self.mode is not None
        if has_scenario == has_mode:
            raise ValueError("Provide exactly one of 'scenario' or 'mode'.")
        if has_mode and self.mode != "reset" and len(self.cells) == 0:
            raise ValueError(f"'cells' must be non-empty when mode='{self.mode}'.")
        return self


class SessionEventResponse(BaseModel):
    session_id: str
    version_id: str
    version_num: int = 1
    scenario_tag: str
    free_cells: int
    dynamic_obstacles: list[list[int]]
    unblocked_cells: list[list[int]]
    congestion_cells: list[list[float]]
    changed_cells: list[list[int]]
    preproc_ns: int
    search_time_ns: int
    preproc_time_ns: int
    total_time_ns: int


class CompareRequest(BaseModel):
    left_planner: PlannerName = "B5_HeavyMLP"
    right_planner: PlannerName = "B6a_SGD"
    start: list[int]
    goal: list[int]
    w: float = 1.5
    capture_trace: bool = True

    @field_validator("start", "goal")
    @classmethod
    def _check_endpoints(cls, v: list[int]) -> list[int]:
        return _validate_rc_pair(v, "endpoint")

    @field_validator("w")
    @classmethod
    def _check_w(cls, v: float) -> float:
        for allowed in ALLOWED_WEIGHTS:
            if abs(float(v) - allowed) < 1e-9:
                return allowed
        raise ValueError(f"w must be one of {ALLOWED_WEIGHTS}, got {v}.")


PlannerRunStatus = Literal["bound_pass", "bound_fail", "unbounded", "unreachable"]


class PlannerRunResult(BaseModel):
    planner: PlannerName
    bounded: bool
    found: bool
    status: PlannerRunStatus
    path: list[list[int]]
    expanded_cells: list[list[int]]
    cost: int | None
    c_star: int | None
    w: float
    w_num: int
    w_den: int
    suboptimality_ratio: float | None
    bound_pass: bool | None
    expansions: int
    reopenings: int
    model_calls: int
    search_time_ns: int
    preproc_time_ns: int
    total_time_ns: int
    search_time_ms: float
    preproc_time_ms: float
    total_time_ms: float


class CompareResponse(BaseModel):
    session_id: str
    map_id: str
    version_id: str
    start: list[int]
    goal: list[int]
    w: float
    w_num: int
    w_den: int
    c_star: int | None
    reachable: bool
    left: PlannerRunResult
    right: PlannerRunResult
    speedup_left_over_right: float | None
    search_speedup_left_over_right: float | None


class InspectCellRequest(BaseModel):
    cell: list[int]
    goal: list[int]

    @field_validator("cell", "goal")
    @classmethod
    def _check_coords(cls, v: list[int]) -> list[int]:
        return _validate_rc_pair(v, "coordinate")


class ModelPredictionInfo(BaseModel):
    model: str
    backend: str
    h_adm: float
    pred_delta_h: float
    h_hat: float


class InspectCellResponse(BaseModel):
    session_id: str
    version_id: str
    cell: list[int]
    goal: list[int]
    is_blocked: bool
    step_cost: int
    congestion_multiplier: float
    h_adm: float
    features: dict[str, float]
    feature_vector: list[float]
    predictions: list[ModelPredictionInfo]


class BenchmarksResponse(BaseModel):
    benchmark_summary: dict[str, Any] | None = None
    replay_profile: list[dict[str, Any]] = Field(default_factory=list)
    ablations: dict[str, Any] | None = None
    ablation7_wa_crossover: list[dict[str, Any]] = Field(default_factory=list)
    ablation1_models: list[dict[str, Any]] = Field(default_factory=list)
    ablation5_ds_features: list[dict[str, Any]] = Field(default_factory=list)
    dynamic_replan_s1_s4: list[dict[str, Any]] = Field(default_factory=list)
