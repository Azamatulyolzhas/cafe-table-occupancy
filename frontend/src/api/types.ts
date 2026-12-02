export type TableStatus = "free" | "checking" | "occupied" | "needs_cleaning" | "away" | "unknown";
export type Point = [number, number];

export interface TableInfo {
  camera_id: string;
  table_id: string;
  name: string;
  status: TableStatus;
  phase: "arriving" | "leaving" | null;
  people: number;
  reserved: boolean;
  status_since: number | null;
  session_started: number | null;
  live?: boolean;
}

export interface Camera {
  camera_id: string;
  source: "connecting" | "live" | "reconnecting" | "offline" | "ended" | "stopped";
  detect_fps: number;
  render_fps: number;
  frame_size: [number, number] | null;
  has_zones: boolean;
  device: string;
}

export interface StatusChangeEvent {
  type: "status_change";
  camera_id: string;
  table_id: string;
  old: TableStatus;
  new: TableStatus;
  at: number;
  people: number;
  source: "auto" | "manual" | "system";
  action: string | null;
}

/** A status event as stored in the database (GET /api/events/recent). */
export interface StoredEvent {
  id: number;
  camera_id: string;
  table_id: string;
  old_status: TableStatus;
  new_status: TableStatus;
  at: number;
  effective_at: number;
  people: number;
  source: "auto" | "manual" | "system";
  action: string | null;
  reserved: boolean;
}

export interface TableZone {
  id: string;
  name?: string;
  counting_polygon: Point[];
  display_polygon?: Point[] | null;
  capacity?: number | null;
  overrides?: Record<string, number | string> | null;
}

export interface IgnoreZone {
  id: string;
  name?: string;
  polygon: Point[];
}

export interface CameraZones {
  camera_id: string;
  reference_size: [number, number];
  anchor?: "bottom_center" | "center" | null;
  tables: TableZone[];
  ignore: IgnoreZone[];
}

export interface ZoneProblem {
  zone_id: string;
  severity: "error" | "warning";
  message: string;
}

export interface Session {
  camera_id: string;
  table_id: string;
  started_at: number;
  ended_at: number;
  duration: number;
  max_people: number;
  ended_by: string;
}
