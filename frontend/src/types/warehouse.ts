export type ScenarioName = "S0" | "S1" | "S2" | "S3" | "S4";
export type EditModeName =
  | "block"
  | "unblock"
  | "congestion_1.5"
  | "congestion_2"
  | "congestion_4"
  | "reset";

export type PlannerName =
  | "B1_AStar"
  | "B2_WAStar"
  | "B3_Greedy"
  | "B4_FocalAdm"
  | "B4b_Tuned"
  | "B5_HeavyMLP"
  | "B5_Batch"
  | "B6a_SGD"
  | "B6a_Ridge"
  | "B6b_LinSVR"
  | "B6c_MLP16"
  | "RBF_SVR";

export type FloorTool =
  | "inspect"
  | "start"
  | "goal"
  | "block"
  | "congestion_4"
  | "unblock";

export type CameraPreset = "iso" | "top" | "chase";
export type ViewMode = "overlay" | "split";
export type AppTab = "viewport" | "benchmarks";

export interface LayerVisibility {
  leftFrontier: boolean;
  rightFrontier: boolean;
  leftPath: boolean;
  rightPath: boolean;
  heatmap: boolean;
  shadowsGrid: boolean;
}

export interface HealthResponse {
  status: "ok";
  map_ids: string[];
  model_ids: string[];
  planner_ids: PlannerName[];
  results_available: boolean;
  available_result_files: string[];
}

export interface MapSummary {
  map_id: string;
  category: "movingai" | "set_c_test";
  width: number;
  height: number;
  free_cells: number;
}

export interface MapsListResponse {
  maps: MapSummary[];
}

export interface SessionResponse {
  session_id: string;
  map_id: string;
  version_id: string;
  version_num?: number;
  width: number;
  height: number;
  free_cells: number;
  cost_scale: number;
  obstacles: number[];
  cost_grid: number[];
  default_start: [number, number];
  default_goal: [number, number];
  preproc_ns: number;
  preproc_time_ns: number;
}

export interface SessionEventResponse {
  session_id: string;
  version_id: string;
  version_num?: number;
  scenario_tag: string;
  free_cells: number;
  dynamic_obstacles: [number, number][];
  unblocked_cells: [number, number][];
  congestion_cells: [number, number, number][];
  changed_cells: [number, number][];
  preproc_ns: number;
  search_time_ns: number;
  preproc_time_ns: number;
  total_time_ns: number;
}

export type PlannerRunStatus = "bound_pass" | "bound_fail" | "unbounded" | "unreachable";

export interface PlannerRunResult {
  planner: PlannerName;
  bounded: boolean;
  found: boolean;
  status: PlannerRunStatus;
  path: [number, number][];
  expanded_cells: [number, number][];
  cost: number | null;
  c_star: number | null;
  w: number;
  w_num: number;
  w_den: number;
  suboptimality_ratio: number | null;
  bound_pass: boolean | null;
  expansions: number;
  reopenings: number;
  model_calls: number;
  search_time_ns: number;
  preproc_time_ns: number;
  total_time_ns: number;
  search_time_ms: number;
  preproc_time_ms: number;
  total_time_ms: number;
}

export interface CompareResponse {
  session_id: string;
  map_id: string;
  version_id: string;
  start: [number, number];
  goal: [number, number];
  w: number;
  w_num: number;
  w_den: number;
  c_star: number | null;
  reachable: boolean;
  left: PlannerRunResult;
  right: PlannerRunResult;
  speedup_left_over_right: number | null;
  search_speedup_left_over_right: number | null;
}

export interface ModelPredictionInfo {
  model: string;
  backend: string;
  h_adm: number;
  pred_delta_h: number;
  h_hat: number;
}

export interface InspectCellResponse {
  session_id: string;
  version_id: string;
  cell: [number, number];
  goal: [number, number];
  is_blocked: boolean;
  step_cost: number;
  congestion_multiplier: number;
  h_adm: number;
  features: Record<string, number>;
  feature_vector: number[];
  predictions: ModelPredictionInfo[];
}

export interface MetricSummaryStats {
  n: number;
  median: number;
  mean: number;
  p95: number;
  iqr: number;
  ci_low: number;
  ci_high: number;
}

export interface PlannerWeightSummary {
  n: number;
  runtime_ms: MetricSummaryStats;
  expansions: MetricSummaryStats;
  c_ratio: MetricSummaryStats;
  max_c_ratio: number;
}

export interface BenchmarkSummaryData {
  instances_per_w: number;
  seeds_count: number;
  weights: number[];
  audit: {
    total_bounded_runs: number;
    violations: number;
    max_suboptimality_ratio: number;
    mean_suboptimality_ratio: number;
  };
  reachability: {
    total_attempted: number;
    total_unreachable: number;
    overall_unreachable_rate: number;
  };
  summary_by_w: Record<string, Record<string, PlannerWeightSummary>>;
}

export interface ReplayProfileRow {
  planner: string;
  queries: number;
  med_total_ms: number;
  med_search_only_ms: number;
  med_feature_ms: number;
  med_model_inference_ms: number;
  med_preproc_ms: number;
  model_inference_share_pct: number;
  combined_overhead_share_pct: number;
  med_inference_calls: number;
}

export interface CrossoverRow {
  map_size: number;
  obs_density: number;
  congestion_mult: number;
  n: number;
  med_speedup_wa_over_b6: number;
  ci_low: number;
  ci_high: number;
  med_exp_ratio_wa_over_b6: number;
  med_cost_diff_b6_minus_wa: number;
  winner: string;
}

export interface AblationModelRow {
  model: string;
  backend: string;
  py_us: number;
  np_us: number;
  n_sv: number;
  ood_med_rel_pct: number;
  n: number;
  med_exp: number;
  med_ms: number;
  p95_ms: number;
  med_c_ratio: number;
  max_c_ratio: number;
  med_calls: number;
  violations: number;
}

export interface AblationDsFeatureRow {
  map_name: string;
  cells: number;
  variant: string;
  n: number;
  med_exp: number;
  med_ms: number;
  p95_ms: number;
  med_c_ratio: number;
  max_c_ratio: number;
  med_calls: number;
  violations: number;
}

export interface DynamicReplanRow {
  scenario: string;
  k: number;
  planner: string;
  n: number;
  med_ms: number;
  p95_ms: number;
}

export interface BenchmarksResponse {
  benchmark_summary: BenchmarkSummaryData | null;
  replay_profile: ReplayProfileRow[];
  ablations: Record<string, unknown> | null;
  ablation7_wa_crossover: CrossoverRow[];
  ablation1_models: AblationModelRow[];
  ablation5_ds_features: AblationDsFeatureRow[];
  dynamic_replan_s1_s4: DynamicReplanRow[];
}
