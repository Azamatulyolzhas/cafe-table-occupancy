import { Suspense, lazy, useState } from "react";
import { useLive } from "./api/useLive";
import Analytics from "./pages/Analytics";
import LiveMonitor from "./pages/LiveMonitor";

// The zone editor pulls in Konva: load it only when the tab is opened.
const TableSetup = lazy(() => import("./pages/TableSetup"));

const PAGES = [
  { id: "live", label: "Мониторинг" },
  { id: "setup", label: "Настройка столов" },
  { id: "analytics", label: "Аналитика" },
] as const;
type PageId = (typeof PAGES)[number]["id"];

export default function App() {
  const fromHash = () => (PAGES.find((p) => `#${p.id}` === location.hash)?.id ?? "live") as PageId;
  const [page, setPageState] = useState<PageId>(fromHash);
  const setPage = (id: PageId) => {
    history.replaceState(null, "", `#${id}`); // tabs can be linked / bookmarked
    setPageState(id);
  };
  const live = useLive();
  return (
    <div className="min-h-screen">
      <header className="flex items-center gap-4 bg-slate-900 px-4 py-2 text-white">
        <span className="font-semibold">Table Occupancy</span>
        <nav className="flex gap-1">
          {PAGES.map((p) => (
            <button
              key={p.id}
              onClick={() => setPage(p.id)}
              className={`rounded px-3 py-1 text-sm ${page === p.id ? "bg-white text-slate-900" : "hover:bg-slate-700"}`}
            >
              {p.label}
            </button>
          ))}
        </nav>
        <span className={`ml-auto text-xs ${live.connected ? "text-green-400" : "text-red-400"}`}>
          {live.connected ? "● онлайн" : "● нет связи с сервером"}
        </span>
      </header>
      {page === "live" && <LiveMonitor live={live} />}
      {page === "setup" && (
        <Suspense fallback={<p className="p-6 text-slate-500">Загрузка редактора…</p>}>
          <TableSetup />
        </Suspense>
      )}
      {page === "analytics" && <Analytics />}
    </div>
  );
}
