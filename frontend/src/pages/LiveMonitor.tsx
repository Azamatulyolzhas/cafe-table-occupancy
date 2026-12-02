import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { Camera, TableInfo } from "../api/types";
import type { LiveState } from "../api/useLive";
import { STATUS_STYLE, formatDuration, formatTime, statusLabel } from "../components/status";

const CAMERA_POLL_MS = 3000;
const SOURCE_LABEL: Record<string, string> = {
  live: "LIVE",
  connecting: "ПОДКЛЮЧЕНИЕ",
  reconnecting: "ПЕРЕПОДКЛЮЧЕНИЕ",
  offline: "ОФЛАЙН",
  ended: "ЗАВЕРШЕНО",
  stopped: "ОСТАНОВЛЕНО",
};

export default function LiveMonitor({ live }: { live: LiveState }) {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [cameraId, setCameraId] = useState<string | null>(null);
  const [, tick] = useState(0);

  useEffect(() => {
    const load = () => api.cameras().then(setCameras).catch(() => setCameras([]));
    load();
    const id = window.setInterval(load, CAMERA_POLL_MS);
    const clock = window.setInterval(() => tick((n) => n + 1), 1000); // timers on cards
    return () => {
      window.clearInterval(id);
      window.clearInterval(clock);
    };
  }, []);

  useEffect(() => {
    if (!cameraId && cameras.length) setCameraId(cameras[0].camera_id);
  }, [cameras, cameraId]);

  const camera = cameras.find((c) => c.camera_id === cameraId);
  const tables = live.tables.filter((t) => t.camera_id === cameraId);
  const free = tables.filter((t) => t.status === "free").length;
  const source = (cameraId && live.cameraSource[cameraId]) || camera?.source;

  if (!cameras.length) {
    return <p className="p-6 text-slate-500">Нет запущенных камер. Запустите бэкенд: <code>tocc run --source 0</code></p>;
  }

  return (
    <div className="grid gap-4 p-4 lg:grid-cols-[minmax(0,2fr)_minmax(320px,1fr)]">
      <section className="space-y-3">
        <div className="flex flex-wrap items-center gap-3">
          <select
            className="rounded border border-slate-300 bg-white px-2 py-1"
            value={cameraId ?? ""}
            onChange={(e) => setCameraId(e.target.value)}
          >
            {cameras.map((c) => (
              <option key={c.camera_id} value={c.camera_id}>
                {c.camera_id}
              </option>
            ))}
          </select>
          <span
            className={`rounded px-2 py-0.5 text-xs font-semibold text-white ${source === "live" ? "bg-green-600" : "bg-slate-500"}`}
          >
            {SOURCE_LABEL[source ?? ""] ?? source}
          </span>
          {camera && (
            <span className="text-sm text-slate-500">
              детекция {camera.detect_fps} к/с · видео {camera.render_fps} к/с · {camera.device}
            </span>
          )}
          <span className="ml-auto text-sm font-medium">
            Свободно {free} из {tables.length}
          </span>
        </div>
        {cameraId && (
          <img
            key={cameraId}
            src={api.streamUrl(cameraId)}
            alt={`Камера ${cameraId}`}
            className="w-full rounded-lg bg-slate-800 shadow"
          />
        )}
        {!camera?.has_zones && (
          <p className="text-sm text-amber-700">У камеры нет зон столиков: нарисуйте их на вкладке «Настройка столов».</p>
        )}
      </section>

      <aside className="space-y-4">
        <div className="grid grid-cols-2 gap-2">
          {tables.map((t) => (
            <TableCard key={t.table_id} table={t} sceneNow={live.sceneNow(t.camera_id)} />
          ))}
        </div>
        <EventLog live={live} cameraId={cameraId} names={Object.fromEntries(tables.map((t) => [t.table_id, t.name]))} />
      </aside>
    </div>
  );
}

function TableCard({ table, sceneNow }: { table: TableInfo; sceneNow: number }) {
  const [busy, setBusy] = useState(false);
  const style = STATUS_STYLE[table.status];
  const act = async (action: "cleaned" | "reserve" | "unreserve") => {
    setBusy(true);
    try {
      await api.action(table.camera_id, table.table_id, action);
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className={`rounded-lg border-l-4 p-3 shadow-sm ${style.card}`}>
      <div className="flex items-center justify-between">
        <span className="font-semibold">{table.name || table.table_id}</span>
        {table.reserved && <span className="rounded bg-violet-600 px-1.5 text-xs text-white">бронь</span>}
      </div>
      <div className="mt-1 flex items-center gap-2 text-sm">
        <span className={`h-2.5 w-2.5 rounded-full ${style.dot}`} />
        {statusLabel(table)}
        {table.people > 0 && <span className="text-slate-500">· {table.people} чел.</span>}
      </div>
      {table.session_started && (
        <div className="mt-1 text-xs text-slate-500">занят {formatDuration(sceneNow - table.session_started)}</div>
      )}
      <div className="mt-2 flex flex-wrap gap-1">
        {table.status === "needs_cleaning" && (
          <button disabled={busy} onClick={() => act("cleaned")} className="rounded bg-orange-600 px-2 py-0.5 text-xs text-white">
            Стол убран
          </button>
        )}
        <button
          disabled={busy}
          onClick={() => act(table.reserved ? "unreserve" : "reserve")}
          className="rounded border border-slate-300 bg-white px-2 py-0.5 text-xs"
        >
          {table.reserved ? "Снять бронь" : "Бронь"}
        </button>
      </div>
    </div>
  );
}

function EventLog({ live, cameraId, names }: { live: LiveState; cameraId: string | null; names: Record<string, string> }) {
  const events = live.events.filter((e) => e.camera_id === cameraId).slice(0, 20);
  const alerts = live.alerts.filter((a) => a.camera_id === cameraId).slice(0, 3);
  return (
    <div className="rounded-lg bg-white p-3 shadow-sm">
      <h3 className="mb-2 font-semibold">События</h3>
      {alerts.map((a, i) => (
        <div key={i} className="mb-1 rounded bg-red-100 px-2 py-1 text-xs text-red-800">
          {a.kind === "camera_offline" ? "Камера офлайн" : a.kind}
        </div>
      ))}
      {events.length === 0 && <p className="text-sm text-slate-400">Пока нет событий</p>}
      <ul className="space-y-1 text-sm">
        {events.map((e, i) => (
          <li key={i} className="flex gap-2">
            <span className="tabular-nums text-slate-400">{formatTime(e.at)}</span>
            <span className="font-medium">{names[e.table_id] ?? e.table_id}</span>
            <span>
              {STATUS_STYLE[e.old].label} → {STATUS_STYLE[e.new].label}
              {e.source === "manual" && e.action ? ` (${e.action})` : ""}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}
