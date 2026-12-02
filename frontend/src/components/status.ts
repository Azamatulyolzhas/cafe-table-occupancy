import type { TableInfo, TableStatus } from "../api/types";

export const STATUS_STYLE: Record<TableStatus, { label: string; card: string; dot: string }> = {
  free: { label: "Свободен", card: "border-green-500 bg-green-50", dot: "bg-green-500" },
  checking: { label: "Проверка", card: "border-yellow-400 bg-yellow-50", dot: "bg-yellow-400" },
  occupied: { label: "Занят", card: "border-red-500 bg-red-50", dot: "bg-red-500" },
  needs_cleaning: { label: "Нужна уборка", card: "border-orange-500 bg-orange-50", dot: "bg-orange-500" },
  away: { label: "Гости отошли", card: "border-blue-500 bg-blue-50", dot: "bg-blue-500" },
  unknown: { label: "Нет данных", card: "border-slate-400 bg-slate-100", dot: "bg-slate-400" },
};

export function statusLabel(t: Pick<TableInfo, "status" | "phase">): string {
  if (t.status === "checking") return t.phase === "leaving" ? "Уходят?" : "Садятся?";
  return STATUS_STYLE[t.status]?.label ?? t.status;
}

export function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}` : `${m}:${String(sec).padStart(2, "0")}`;
}

export function formatTime(unix: number): string {
  return new Date(unix * 1000).toLocaleTimeString();
}
