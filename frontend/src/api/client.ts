import type {
  BenchmarksResponse,
  CompareResponse,
  EditModeName,
  HealthResponse,
  InspectCellResponse,
  MapsListResponse,
  PlannerName,
  ScenarioName,
  SessionEventResponse,
  SessionResponse,
} from "@/types/warehouse";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = (payload as { detail?: string }).detail || `HTTP ${res.status}`;
    throw new Error(detail);
  }
  return payload as T;
}

export const warehouseApi = {
  getHealth(): Promise<HealthResponse> {
    return requestJson<HealthResponse>("/api/health");
  },

  getMaps(): Promise<MapsListResponse> {
    return requestJson<MapsListResponse>("/api/maps");
  },

  createSession(map_id: string, seed = 42): Promise<SessionResponse> {
    return requestJson<SessionResponse>("/api/session", {
      method: "POST",
      body: JSON.stringify({ map_id, seed }),
    });
  },

  triggerScenarioEvent(
    sessionId: string,
    params: {
      scenario: ScenarioName;
      k: number;
      seed: number;
      start?: [number, number];
      goal?: [number, number];
      protected_cells?: [number, number][];
      reset_first?: boolean;
    },
  ): Promise<SessionEventResponse> {
    return requestJson<SessionEventResponse>(`/api/session/${sessionId}/event`, {
      method: "POST",
      body: JSON.stringify(params),
    });
  },

  editFloorCells(
    sessionId: string,
    params: {
      mode: EditModeName;
      cells: [number, number][];
    },
  ): Promise<SessionEventResponse> {
    return requestJson<SessionEventResponse>(`/api/session/${sessionId}/event`, {
      method: "POST",
      body: JSON.stringify(params),
    });
  },

  comparePlanners(
    sessionId: string,
    params: {
      left_planner: PlannerName;
      right_planner: PlannerName;
      start: [number, number];
      goal: [number, number];
      w: number;
      capture_trace?: boolean;
    },
  ): Promise<CompareResponse> {
    return requestJson<CompareResponse>(`/api/session/${sessionId}/compare`, {
      method: "POST",
      body: JSON.stringify({ capture_trace: true, ...params }),
    });
  },

  inspectCell(
    sessionId: string,
    cell: [number, number],
    goal: [number, number],
  ): Promise<InspectCellResponse> {
    return requestJson<InspectCellResponse>(`/api/session/${sessionId}/inspect-cell`, {
      method: "POST",
      body: JSON.stringify({ cell, goal }),
    });
  },

  getBenchmarks(): Promise<BenchmarksResponse> {
    return requestJson<BenchmarksResponse>("/api/benchmarks");
  },
};
