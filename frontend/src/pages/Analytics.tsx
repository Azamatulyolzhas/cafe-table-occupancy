import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { Session } from "../api/types";
import { formatDuration, formatTime } from "../components/status";

const DAY_SECONDS = 86400;
const PLANNED = [
  "Загрузка зала, %",
  "Оборот столов",
  "Среднее время посадки",
  "Загрузка по часам",
  "Время до первого подхода официанта",
  "Время уборки стола",
];

/** Stub: sessions of the last 24 h are real; the metrics are TODO (backend returns 501). */
export default function Analytics() {
  const [sessions, setSessions] = useState<Session[]>([]);
  useEffect(() => {
    api.sessions(Date.now() / 1000 - DAY_SECONDS).then(setSessions).catch(() => setSessions([]));
  }, []);
  return (
    <div className="space-y-4 p-4">
      <div className="rounded-lg bg-white p-4 shadow-sm">
        <h2 className="mb-2 font-semibold">Аналитика (в разработке)</h2>
        <ul className="grid gap-1 text-sm text-slate-500 sm:grid-cols-2">
          {PLANNED.map((m) => (
            <li key={m}>• {m}</li>
          ))}
        </ul>
      </div>
      <div className="rounded-lg bg-white p-4 shadow-sm">
        <h2 className="mb-2 font-semibold">Посадки за сутки ({sessions.length})</h2>
        <table className="w-full text-sm">
          <thead className="text-left text-slate-500">
            <tr><th>Стол</th><th>Начало</th><th>Длительность</th><th>Макс. гостей</th><th>Окончание</th></tr>
          </thead>
          <tbody>
            {sessions.slice(-100).reverse().map((s, i) => (
              <tr key={i} className="border-t border-slate-100">
                <td>{s.camera_id}/{s.table_id}</td>
                <td>{formatTime(s.started_at)}</td>
                <td>{formatDuration(s.duration)}</td>
                <td>{s.max_people}</td>
                <td>{s.ended_by === "left" ? "ушли" : s.ended_by === "offline" ? "камера офлайн" : "конец записи"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
