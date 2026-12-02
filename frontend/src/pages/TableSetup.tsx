import type Konva from "konva";
import { useCallback, useEffect, useRef, useState } from "react";
import { Circle, Image as KImage, Layer, Line, Stage, Text } from "react-konva";
import { ApiError, api } from "../api/client";
import type { Camera, CameraZones, Point, ZoneProblem } from "../api/types";

const VALIDATE_DEBOUNCE_MS = 400;
const TABLE_COLOR = "#22c55e";
const IGNORE_COLOR = "#94a3b8";
const DRAW_COLOR = "#f59e0b";
const SELECTED_COLOR = "#3b82f6";

type Mode = "table" | "ignore";
type Selection = { kind: Mode; id: string } | null;

function scaleZones(z: CameraZones, width: number, height: number): CameraZones {
  const [rw, rh] = z.reference_size;
  if (rw === width && rh === height) return z;
  const sx = width / rw;
  const sy = height / rh;
  const scale = (pts: Point[]): Point[] => pts.map(([x, y]) => [x * sx, y * sy]);
  return {
    ...z,
    reference_size: [width, height],
    tables: z.tables.map((t) => ({
      ...t,
      counting_polygon: scale(t.counting_polygon),
      display_polygon: t.display_polygon ? scale(t.display_polygon) : t.display_polygon,
    })),
    ignore: z.ignore.map((g) => ({ ...g, polygon: scale(g.polygon) })),
  };
}

function nextId(prefix: string, used: string[]): string {
  let n = 1;
  while (used.includes(`${prefix}${n}`)) n++;
  return `${prefix}${n}`;
}

export default function TableSetup() {
  const [cameras, setCameras] = useState<Camera[]>([]);
  const [cameraId, setCameraId] = useState<string | null>(null);
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [zones, setZones] = useState<CameraZones | null>(null);
  const [current, setCurrent] = useState<Point[]>([]);
  const [mode, setMode] = useState<Mode>("table");
  const [selected, setSelected] = useState<Selection>(null);
  const [problems, setProblems] = useState<ZoneProblem[]>([]);
  const [message, setMessage] = useState("");
  const [dirty, setDirty] = useState(false);
  const [copyFrom, setCopyFrom] = useState("");
  const box = useRef<HTMLDivElement>(null);
  const [boxWidth, setBoxWidth] = useState(960);

  useEffect(() => {
    api.cameras().then((list) => {
      setCameras(list);
      if (list.length) setCameraId(list[0].camera_id);
    });
  }, []);

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setBoxWidth(entry.contentRect.width));
    if (box.current) observer.observe(box.current);
    return () => observer.disconnect();
  }, []);

  const loadCamera = useCallback(async (id: string) => {
    setMessage("Загрузка кадра…");
    const img = new window.Image();
    await new Promise<void>((resolve) => {
      img.onload = () => resolve();
      img.onerror = () => resolve();
      img.src = api.snapshotUrl(id);
    });
    if (!img.naturalWidth) {
      setMessage("Камера ещё не дала кадр, попробуйте «Новый кадр» через пару секунд");
      return;
    }
    setImage(img);
    const stored = await api.zones(id);
    const empty: CameraZones = { camera_id: id, reference_size: [img.naturalWidth, img.naturalHeight], tables: [], ignore: [] };
    setZones(stored ? scaleZones(stored, img.naturalWidth, img.naturalHeight) : empty);
    setCurrent([]);
    setSelected(null);
    setDirty(false);
    setMessage("");
  }, []);

  useEffect(() => {
    if (cameraId) loadCamera(cameraId);
  }, [cameraId, loadCamera]);

  // Live validation (debounced).
  useEffect(() => {
    if (!zones) return;
    const timer = window.setTimeout(() => api.validateZones(zones).then(setProblems).catch(() => undefined), VALIDATE_DEBOUNCE_MS);
    return () => window.clearTimeout(timer);
  }, [zones]);

  const update = (fn: (z: CameraZones) => CameraZones) => {
    setZones((z) => (z ? fn(z) : z));
    setDirty(true);
  };

  const closePolygon = useCallback(() => {
    if (current.length < 3 || !zones) return;
    if (mode === "table") {
      const id = nextId("T", zones.tables.map((t) => t.id));
      update((z) => ({ ...z, tables: [...z.tables, { id, name: id, counting_polygon: current }] }));
      setSelected({ kind: "table", id });
    } else {
      const id = nextId("ignore", zones.ignore.map((g) => g.id));
      update((z) => ({ ...z, ignore: [...z.ignore, { id, polygon: current }] }));
      setSelected({ kind: "ignore", id });
    }
    setCurrent([]);
  }, [current, mode, zones]);

  const removeSelected = useCallback(() => {
    if (!selected) return;
    update((z) =>
      selected.kind === "table"
        ? { ...z, tables: z.tables.filter((t) => t.id !== selected.id) }
        : { ...z, ignore: z.ignore.filter((g) => g.id !== selected.id) },
    );
    setSelected(null);
  }, [selected]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement) return;
      if (e.key === "Enter") closePolygon();
      else if (e.key === "Backspace") {
        e.preventDefault();
        setCurrent((c) => c.slice(0, -1));
      } else if (e.key === "Escape") {
        setCurrent([]);
        setSelected(null);
      } else if (e.key === "Delete") removeSelected();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [closePolygon, removeSelected]);

  const save = async () => {
    if (!zones) return;
    try {
      const warnings = await api.saveZones(zones);
      setDirty(false);
      setMessage(warnings.length ? `Сохранено с предупреждениями (${warnings.length})` : "Сохранено и применено к потоку");
    } catch (err) {
      if (err instanceof ApiError && Array.isArray(err.detail)) setProblems(err.detail as ZoneProblem[]);
      setMessage(`Не сохранено: ${err instanceof Error ? err.message : err}`);
    }
  };

  const copy = async () => {
    if (!cameraId || !copyFrom || !image) return;
    try {
      const copied = await api.copyZones(cameraId, copyFrom);
      setZones(scaleZones(copied, image.naturalWidth, image.naturalHeight));
      setDirty(true);
      setMessage(`Зоны скопированы с ${copyFrom}; проверьте и сохраните`);
    } catch (err) {
      setMessage(`Не удалось скопировать: ${err instanceof Error ? err.message : err}`);
    }
  };

  const scale = image ? Math.min(1, boxWidth / image.naturalWidth) : 1;
  const flat = (pts: Point[]) => pts.flatMap(([x, y]) => [x * scale, y * scale]);
  const onStageClick = (e: Konva.KonvaEventObject<MouseEvent>) => {
    const pos = e.target.getStage()?.getPointerPosition();
    if (!pos) return;
    if (e.target !== e.target.getStage() && e.target.getClassName() !== "Image" && current.length === 0) return;
    setCurrent((c) => [...c, [pos.x / scale, pos.y / scale]]);
    setSelected(null);
  };
  const moveVertex = (kind: Mode, id: string, index: number, x: number, y: number) =>
    update((z) =>
      kind === "table"
        ? { ...z, tables: z.tables.map((t) => (t.id !== id ? t : { ...t, counting_polygon: t.counting_polygon.map((p, i) => (i === index ? [x, y] : p)) })) }
        : { ...z, ignore: z.ignore.map((g) => (g.id !== id ? g : { ...g, polygon: g.polygon.map((p, i) => (i === index ? [x, y] : p)) })) },
    );

  const selectedPoints =
    selected && zones
      ? selected.kind === "table"
        ? zones.tables.find((t) => t.id === selected.id)?.counting_polygon
        : zones.ignore.find((g) => g.id === selected.id)?.polygon
      : undefined;

  return (
    <div className="grid gap-4 p-4 lg:grid-cols-[minmax(0,1fr)_320px]">
      <section className="space-y-2">
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <select className="rounded border border-slate-300 bg-white px-2 py-1" value={cameraId ?? ""} onChange={(e) => setCameraId(e.target.value)}>
            {cameras.map((c) => (
              <option key={c.camera_id}>{c.camera_id}</option>
            ))}
          </select>
          <button onClick={() => setMode(mode === "table" ? "ignore" : "table")} className="rounded border border-slate-300 bg-white px-2 py-1">
            Режим: {mode === "table" ? "столик" : "игнор-зона"}
          </button>
          <button onClick={() => cameraId && loadCamera(cameraId)} className="rounded border border-slate-300 bg-white px-2 py-1">
            Новый кадр
          </button>
          <button onClick={save} disabled={!dirty} className="rounded bg-blue-600 px-3 py-1 text-white disabled:opacity-40">
            Сохранить
          </button>
          <span className="text-slate-600">{message}</span>
        </div>
        <p className="text-xs text-slate-500">
          Клик — угол · Enter — замкнуть · Backspace — убрать точку · Esc — отмена · Delete — удалить выбранную зону · углы
          выбранной зоны можно перетаскивать. Обводите стол вместе со стульями.
        </p>
        <div ref={box} className="overflow-hidden rounded-lg bg-slate-800">
          {image && zones && (
            <Stage width={image.naturalWidth * scale} height={image.naturalHeight * scale} onClick={onStageClick}>
              <Layer>
                <KImage image={image} width={image.naturalWidth * scale} height={image.naturalHeight * scale} />
                {zones.ignore.map((g) => (
                  <Line key={g.id} points={flat(g.polygon)} closed stroke={selected?.id === g.id ? SELECTED_COLOR : IGNORE_COLOR}
                    strokeWidth={2} dash={[8, 6]} fill="rgba(148,163,184,0.25)"
                    onClick={(e) => { if (!current.length) { e.cancelBubble = true; setSelected({ kind: "ignore", id: g.id }); } }} />
                ))}
                {zones.tables.map((t) => (
                  <Line key={t.id} points={flat(t.counting_polygon)} closed stroke={selected?.id === t.id ? SELECTED_COLOR : TABLE_COLOR}
                    strokeWidth={2} fill="rgba(34,197,94,0.18)"
                    onClick={(e) => { if (!current.length) { e.cancelBubble = true; setSelected({ kind: "table", id: t.id }); } }} />
                ))}
                {zones.tables.map((t) => (
                  <Text key={`l-${t.id}`} x={t.counting_polygon[0][0] * scale + 4} y={t.counting_polygon[0][1] * scale + 4}
                    text={t.name || t.id} fill="white" fontStyle="bold" listening={false} />
                ))}
                {selected && selectedPoints?.map(([x, y], i) => (
                  <Circle key={`${selected.id}-${i}`} x={x * scale} y={y * scale} radius={6} fill={SELECTED_COLOR} draggable
                    onDragMove={(e) => moveVertex(selected.kind, selected.id, i, e.target.x() / scale, e.target.y() / scale)} />
                ))}
                {current.length > 0 && <Line points={flat(current)} stroke={DRAW_COLOR} strokeWidth={2} />}
                {current.map(([x, y], i) => (
                  <Circle key={`c-${i}`} x={x * scale} y={y * scale} radius={4} fill={DRAW_COLOR} listening={false} />
                ))}
              </Layer>
            </Stage>
          )}
        </div>
      </section>

      <aside className="space-y-4 text-sm">
        <div className="rounded-lg bg-white p-3 shadow-sm">
          <h3 className="mb-2 font-semibold">Столики</h3>
          {zones?.tables.map((t) => (
            <div key={t.id} className="mb-1 flex items-center gap-2">
              <span className="w-10 text-slate-400">{t.id}</span>
              <input className="flex-1 rounded border border-slate-300 px-1" value={t.name ?? ""}
                onChange={(e) => update((z) => ({ ...z, tables: z.tables.map((x) => (x.id === t.id ? { ...x, name: e.target.value } : x)) }))} />
              <button className="text-red-600" onClick={() => { setSelected({ kind: "table", id: t.id }); update((z) => ({ ...z, tables: z.tables.filter((x) => x.id !== t.id) })); }}>✕</button>
            </div>
          ))}
          {zones && !zones.tables.length && <p className="text-slate-400">Нет столиков: обведите первый на кадре</p>}
          <h3 className="mb-1 mt-3 font-semibold">Игнор-зоны</h3>
          {zones?.ignore.map((g) => (
            <div key={g.id} className="flex justify-between">
              <span>{g.id}</span>
              <button className="text-red-600" onClick={() => update((z) => ({ ...z, ignore: z.ignore.filter((x) => x.id !== g.id) }))}>✕</button>
            </div>
          ))}
        </div>
        <div className="rounded-lg bg-white p-3 shadow-sm">
          <h3 className="mb-2 font-semibold">Проверка</h3>
          {problems.length === 0 && <p className="text-green-700">Проблем нет</p>}
          {problems.map((p, i) => (
            <p key={i} className={p.severity === "error" ? "text-red-700" : "text-amber-700"}>
              {p.zone_id}: {p.message}
            </p>
          ))}
        </div>
        <div className="rounded-lg bg-white p-3 shadow-sm">
          <h3 className="mb-2 font-semibold">Скопировать зоны</h3>
          <p className="mb-2 text-xs text-slate-500">С другой записи той же камеры (по id камеры, зоны масштабируются).</p>
          <div className="flex gap-2">
            <input className="flex-1 rounded border border-slate-300 px-1" placeholder="camera id" value={copyFrom} onChange={(e) => setCopyFrom(e.target.value)} />
            <button onClick={copy} className="rounded border border-slate-300 px-2">Копировать</button>
          </div>
        </div>
      </aside>
    </div>
  );
}
