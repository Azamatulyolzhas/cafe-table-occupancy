import { useEffect, useRef, useState } from "react";
import { api } from "./client";
import type { StatusChangeEvent, TableInfo } from "./types";

const MAX_EVENTS = 50;
const RECONNECT_MS = [1000, 2000, 5000, 10000];

export interface LiveState {
  connected: boolean;
  tables: TableInfo[];
  events: StatusChangeEvent[];
  alerts: { kind: string; camera_id: string; at: number }[];
  cameraSource: Record<string, string>;
  /** Scene time of a camera "now": server scene time + time since it was received. */
  sceneNow: (cameraId: string) => number;
}

/** Live table statuses over the /ws WebSocket, with automatic reconnect. */
export function useLive(): LiveState {
  const [connected, setConnected] = useState(false);
  const [tables, setTables] = useState<Record<string, TableInfo[]>>({});
  const [events, setEvents] = useState<StatusChangeEvent[]>([]);
  const [alerts, setAlerts] = useState<LiveState["alerts"]>([]);
  const [cameraSource, setCameraSource] = useState<Record<string, string>>({});
  const scene = useRef<Record<string, { scene: number; received: number }>>({});

  useEffect(() => {
    let socket: WebSocket | null = null;
    let attempt = 0;
    let timer: number | undefined;
    let closed = false;

    // The log starts with what happened before the page was opened.
    api
      .recentEvents()
      .then((rows) =>
        setEvents((prev) => (prev.length ? prev : rows.map((r) => ({
          type: "status_change", camera_id: r.camera_id, table_id: r.table_id, old: r.old_status, new: r.new_status,
          at: r.at, people: r.people, source: r.source, action: r.action,
        })))),
      )
      .catch(() => undefined);

    const connect = () => {
      const protocol = location.protocol === "https:" ? "wss" : "ws";
      socket = new WebSocket(`${protocol}://${location.host}/ws`);
      socket.onopen = () => {
        attempt = 0;
        setConnected(true);
      };
      socket.onclose = () => {
        setConnected(false);
        if (!closed) timer = window.setTimeout(connect, RECONNECT_MS[Math.min(attempt++, RECONNECT_MS.length - 1)]);
      };
      socket.onmessage = (message) => {
        const event = JSON.parse(message.data);
        switch (event.type) {
          case "hello": {
            const byCamera: Record<string, TableInfo[]> = {};
            for (const t of event.tables as TableInfo[]) (byCamera[t.camera_id] ??= []).push(t);
            setTables(byCamera);
            const received = Date.now() / 1000;
            for (const [cameraId, sceneTime] of Object.entries(event.scene_now ?? {}))
              scene.current[cameraId] = { scene: sceneTime as number, received };
            break;
          }
          case "tables":
            if (event.scene_now) scene.current[event.camera_id] = { scene: event.scene_now, received: Date.now() / 1000 };
            setTables((prev) => ({ ...prev, [event.camera_id]: event.tables }));
            break;
          case "status_change":
            setEvents((prev) => [event as StatusChangeEvent, ...prev].slice(0, MAX_EVENTS));
            break;
          case "camera":
            setCameraSource((prev) => ({ ...prev, [event.camera_id]: event.source }));
            break;
          case "alert":
            setAlerts((prev) => [event, ...prev].slice(0, MAX_EVENTS));
            break;
        }
      };
    };
    connect();
    return () => {
      closed = true;
      window.clearTimeout(timer);
      socket?.close();
    };
  }, []);

  const sceneNow = (cameraId: string) => {
    const s = scene.current[cameraId];
    return s ? s.scene + (Date.now() / 1000 - s.received) : Date.now() / 1000;
  };

  return { connected, tables: Object.values(tables).flat(), events, alerts, cameraSource, sceneNow };
}
