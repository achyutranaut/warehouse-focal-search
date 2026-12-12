export const MAP_LABELS: Record<string, string> = {
  "warehouse-10-20-10-2-1": "MovingAI Small (161×63)",
  "warehouse-10-20-10-2-2": "MovingAI Medium (170×84)",
  "warehouse-20-40-10-2-1": "MovingAI Large (321×123)",
};

export function formatMapLabel(mapId: string): string {
  if (MAP_LABELS[mapId]) return MAP_LABELS[mapId];
  const synthMatch = /^synth_set_c_test_(\d+)/.exec(mapId);
  if (synthMatch) {
    const idx = Number.parseInt(synthMatch[1], 10) + 1;
    return `Synthetic Test Map #${idx}`;
  }
  return mapId;
}

export const PLANNER_FULL_LABELS: Record<string, string> = {
  B1_AStar: "A* (Optimal)",
  B2_WAStar: "Weighted A*",
  B3_Greedy: "Greedy Best-First",
  B4_FocalAdm: "Focal (Admissible)",
  B4b_Tuned: "Focal (Hand-Tuned)",
  B5_HeavyMLP: "Focal + Heavy MLP",
  B5_Batch: "Focal + Heavy MLP (Batch)",
  B6a_SGD: "Focal + Linear SGD",
  B6a_Ridge: "Focal + Linear Ridge",
  B6b_LinSVR: "Focal + Linear SVR",
  B6c_MLP16: "Focal + Shallow MLP",
  RBF_SVR: "Focal + RBF SVR",
  // Model file stems & lowercase keys from /api/benchmarks
  B4b_tuned_linear: "Focal (Hand-Tuned)",
  B5_heavy_mlp: "Focal + Heavy MLP",
  B6a_sgd: "Focal + Linear SGD",
  B6a_ridge: "Focal + Linear Ridge",
  B6b_linear_svr: "Focal + Linear SVR",
  B6c_mlp_8: "Focal + Shallow MLP (8w)",
  B6c_mlp_16: "Focal + Shallow MLP (16w)",
  B6c_mlp_32: "Focal + Shallow MLP (32w)",
  rbf_svr: "Focal + RBF SVR",
};

export const PLANNER_SHORT_LABELS: Record<string, string> = {
  B1_AStar: "A*",
  B2_WAStar: "WA*",
  B3_Greedy: "Greedy",
  B4_FocalAdm: "Admissible",
  B4b_Tuned: "Hand-Tuned",
  B5_HeavyMLP: "Heavy MLP",
  B5_Batch: "Batch MLP",
  B6a_SGD: "Linear SGD",
  B6a_Ridge: "Linear Ridge",
  B6b_LinSVR: "Linear SVR",
  B6c_MLP16: "Shallow MLP",
  RBF_SVR: "RBF SVR",
  B4b_tuned_linear: "Hand-Tuned",
  B5_heavy_mlp: "Heavy MLP",
  B6a_sgd: "Linear SGD",
  B6a_ridge: "Linear Ridge",
  B6b_linear_svr: "Linear SVR",
  B6c_mlp_8: "MLP-8",
  B6c_mlp_16: "MLP-16",
  B6c_mlp_32: "MLP-32",
  rbf_svr: "RBF SVR",
};

export function formatPlanner(id: string, short = false): string {
  if (short) return PLANNER_SHORT_LABELS[id] ?? id;
  return PLANNER_FULL_LABELS[id] ?? id;
}

export const FEATURE_LABELS: Record<string, string> = {
  abs_dx: "Horizontal Distance |dx|",
  abs_dy: "Vertical Distance |dy|",
  h_adm: "Manhattan Lower Bound",
  local_obs_density: "Local Obstacle Density",
  local_mean_congestion: "Local Congestion Avg",
  horiz_lookahead_blocked: "Horizontal Lookahead Blocked",
  vert_lookahead_blocked: "Vertical Lookahead Blocked",
  lookahead_mean_congestion: "Lookahead Congestion Avg",
  goal_obs_density: "Goal Area Obstacle Density",
  bias: "Intercept Bias",
};

export function formatFeatureName(key: string): string {
  return FEATURE_LABELS[key] ?? key;
}

export const SCENARIO_LABELS: Record<string, string> = {
  S0: "S0: Static",
  S1: "S1: Blocked Aisles",
  S2: "S2: Congestion Zones",
  S3: "S3: Moving Robots",
  S4: "S4: Mixed Events",
};

export function formatScenario(tag: string): string {
  const upper = tag.toUpperCase();
  if (SCENARIO_LABELS[upper]) return SCENARIO_LABELS[upper];
  if (tag.startsWith("edit:")) {
    const mode = tag.slice(5);
    const editMap: Record<string, string> = {
      block: "Manual Aisle Block",
      unblock: "Manual Erase",
      "congestion_1.5": "Manual 1.5× Congestion",
      congestion_2: "Manual 2.0× Congestion",
      congestion_4: "Manual 4.0× Congestion",
      reset: "S0: Static",
    };
    return editMap[mode] ?? `Manual Edit (${mode})`;
  }
  return tag;
}

export function formatMicros(val: number, digits = 2): string {
  return `${val.toFixed(digits)} \u00b5s/call`;
}

export function formatMult(val: number, digits = 2): string {
  return `${val.toFixed(digits)}\u00d7`;
}

export const DS_VARIANT_LABELS: Record<string, string> = {
  "3heap_o1_prefix": "3-Heap + O(1) Prefix Sums",
  "3heap_naive_features": "3-Heap + Naive Loop Features",
  "naive_scan_o1_prefix": "Naive Set Scan + O(1) Prefix Sums",
};

export const FOCAL_KEY_LABELS: Record<string, string> = {
  h_hat: "Predicted Residual (h\u0302)",
  g_plus_h_hat: "Path + Prediction (g + h\u0302)",
  h_adm: "Manhattan Lower Bound (h_adm)",
};
