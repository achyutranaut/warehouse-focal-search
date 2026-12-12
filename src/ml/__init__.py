"""Feature extraction, dataset generation, model training, and fast inference."""

from src.ml.dataset_builder import (
    DatasetBundle,
    build_and_save_all_datasets,
    build_dynamic_snapshots_for_maps,
    sample_snapshot_dataset,
    save_synthetic_split_archives,
    verify_zero_map_leakage,
)
from src.ml.features import (
    DEFAULT_LOOKAHEAD_L,
    DEFAULT_WINDOW_K,
    FEATURE_NAMES,
    N_FEATURES,
    QueryFeatureContext,
    extract_features_naive,
    extract_features_o1,
)
from src.ml.inference import (
    CalibratedHeuristicModel,
    HeavyMLP,
    HeuristicModel,
    LinearModel,
    RBFSVR,
    ShallowMLP,
    load_exported_model,
    save_exported_model,
)

__all__ = [
    "CalibratedHeuristicModel",
    "DEFAULT_LOOKAHEAD_L",
    "DEFAULT_WINDOW_K",
    "DatasetBundle",
    "FEATURE_NAMES",
    "HeavyMLP",
    "HeuristicModel",
    "LinearModel",
    "N_FEATURES",
    "QueryFeatureContext",
    "RBFSVR",
    "ShallowMLP",
    "build_and_save_all_datasets",
    "build_dynamic_snapshots_for_maps",
    "extract_features_naive",
    "extract_features_o1",
    "load_exported_model",
    "sample_snapshot_dataset",
    "save_exported_model",
    "save_synthetic_split_archives",
    "verify_zero_map_leakage",
]
