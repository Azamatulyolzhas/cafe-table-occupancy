import type { Camera, CameraZones, Session, StoredEvent, TableInfo, ZoneProblem } from "./types";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!response.ok) {
    let detail: unknown = response.statusText;
    try {
      detail = (await response.json()).detail;
    } catch {
      /* not JSON */
    }
    throw new ApiError(response.status, detail);
  }
  return response.json() as Promise<T>;
}

export class ApiError extends Error {
  constructor(
    public status: number,
    public detail: unknown,
  ) {
    super(typeof detail === "string" ? detail : `HTTP ${status}`);
  }
}

export const api = {
  cameras: () => request<Camera[]>("/api/cameras"),
  tables: () => request<TableInfo[]>("/api/tables"),
  action: (cameraId: string, tableId: string, action: "cleaned" | "reserve" | "unreserve") =>
    request<{ applied: boolean }>(`/api/tables/${cameraId}/${tableId}/actions`, {
      method: "POST",
      body: JSON.stringify({ action }),
    }),
  zones: (cameraId: string) => request<CameraZones | null>(`/api/cameras/${cameraId}/zones`),
  validateZones: (zones: CameraZones) =>
    request<ZoneProblem[]>(`/api/cameras/${zones.camera_id}/zones/validate`, {
      method: "POST",
      body: JSON.stringify(zones),
    }),
  saveZones: (zones: CameraZones) =>
    request<ZoneProblem[]>(`/api/cameras/${zones.camera_id}/zones`, { method: "PUT", body: JSON.stringify(zones) }),
  copyZones: (cameraId: string, from: string) =>
    request<CameraZones>(`/api/cameras/${cameraId}/zones/copy-from/${from}`, { method: "POST" }),
  recentEvents: (limit = 50) => request<StoredEvent[]>(`/api/events/recent?limit=${limit}`),
  sessions: (since: number) => request<Session[]>(`/api/analytics/sessions?since=${since}`),
  streamUrl: (cameraId: string) => `/api/cameras/${cameraId}/stream.mjpg`,
  snapshotUrl: (cameraId: string) => `/api/cameras/${cameraId}/snapshot.jpg?t=${Date.now()}`,
};
