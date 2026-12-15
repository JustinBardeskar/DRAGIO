import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Brain,
  Cpu,
  FileText,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Zap,
} from "lucide-react";
import { api } from "./api";
import { AgentTab } from "./components/AgentTab";
import { AuditTab } from "./components/AuditTab";
import { DragonflyTab } from "./components/DragonflyTab";
import { TradingTab } from "./components/TradingTab";

const SYMBOLS = [
  { id: "XAUUSD", label: "🪙 Gold (XAUUSD)" },
  { id: "BTCUSD", label: "₿ BTC (BTCUSD)" },
];

type TabId = "dragonfly" | "trade" | "agent" | "audit";

export default function App() {
  const [symbol, setSymbol] = useState("XAUUSD");
  const [symbolSynced, setSymbolSynced] = useState(false);
  const [activeTab, setActiveTab] = useState<TabId>("dragonfly");
  const [loading, setLoading] = useState(true);
  const [banner, setBanner] = useState<{ type: "success" | "error" | "info" | "warning"; message: string } | null>(
    null
  );

  const [status, setStatus] = useState<any>(null);
  const [snapshot, setSnapshot] = useState<any>(null);
  const [dfStatus, setDfStatus] = useState<any>(null);
  const [liveLoop, setLiveLoop] = useState<any>(null);
  const [diagnosis, setDiagnosis] = useState<any>(null);
  const [experiences, setExperiences] = useState<any[]>([]);
  const [activity, setActivity] = useState<any>(null);
  const [slLessons, setSlLessons] = useState<any>(null);
  const [patternMastery, setPatternMastery] = useState<any>(null);
  const [agentGraph, setAgentGraph] = useState<any>(null);
  const [advice, setAdvice] = useState<any>(null);
  const [decisions, setDecisions] = useState<any[]>([]);

  const notify = useCallback((type: "success" | "error" | "info" | "warning", message: string) => {
    setBanner({ type, message });
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const [st, snap, dfs, loop, diag, exp, act, lessons, mastery, adv, dec] = await Promise.all([
        api.getStatus(),
        api.getExnessSnapshot(symbol, "M1", 40).catch(() => null),
        api.getDragonflyStatus(symbol),
        api.getLiveLoop(symbol),
        api.getDiagnosis(symbol),
        api.getExperiences(symbol, 25),
        api.getActivity(symbol, 25),
        api.getSlLessons(symbol, 30),
        api.getPatternMastery(symbol).catch(() => null),
        api.getAdvice(symbol),
        api.getDecisions(40),
      ]);
      setStatus(st);
      setSnapshot(snap);
      setDfStatus(dfs);
      setLiveLoop(loop);
      setDiagnosis(diag);
      setExperiences(exp?.items || []);
      setActivity(act);
      setSlLessons(lessons);
      setPatternMastery(mastery);
      setAdvice(adv);
      setDecisions(dec?.decisions || []);
      if (!symbolSynced && loop?.enabled && loop?.symbol && SYMBOLS.some((s) => s.id === loop.symbol) && loop.symbol !== symbol) {
        setSymbolSynced(true);
        setSymbol(loop.symbol);
      } else if (!symbolSynced) {
        setSymbolSynced(true);
      }
    } catch (err: any) {
      notify("error", `Backend unreachable: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }, [symbol, symbolSynced, notify]);

  useEffect(() => {
    api.getAgentGraph().then(setAgentGraph).catch(() => {});
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  // Live auto-refresh every 6s while 24/7 Server Predictions are ON
  useEffect(() => {
    if (!liveLoop?.enabled) return;
    const id = setInterval(() => {
      refreshAll();
    }, 6000);
    return () => clearInterval(id);
  }, [liveLoop?.enabled, refreshAll]);

  const toggleKillSwitch = async () => {
    const next = !status?.kill_switch_active;
    try {
      await api.setKillSwitch(next, next ? "Activated from React top bar" : "Cleared from React top bar");
      notify(next ? "error" : "success", next ? "KILL SWITCH ACTIVATED — trading & 24/7 loop halted." : "Kill switch cleared.");
      await refreshAll();
    } catch (err: any) {
      notify("error", err.message);
    }
  };

  const ksActive = Boolean(status?.kill_switch_active);
  const account = snapshot?.account || {};
  const acctState = snapshot?.snapshot?.account_state || {};
  const quote = snapshot?.latest_quote || {};

  return (
    <div className="app-shell">
      {/* Top Navigation & Controls */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">D</div>
          <div>
            <h1>DRAGIO Trading Console <span className="badge cyan mono" style={{ marginLeft: 6, verticalAlign: "middle" }}>v5</span></h1>
            <p>32-Feature M5+M1 DragonflyTransformer · Open-Gate Dual Specialists · 7-Node Bull/Bear Gemini Brain · Exness Demo</p>
          </div>
        </div>

        <div className="pill-group">
          {SYMBOLS.map((s) => (
            <button
              key={s.id}
              className={`symbol-pill ${symbol === s.id ? "active" : ""}`}
              onClick={() => setSymbol(s.id)}
            >
              {s.label}
            </button>
          ))}
          <span className="badge cyan mono">ENTRY: M1</span>
        </div>

        <div className="pill-group">
          <button
            className={`btn ${ksActive ? "btn-emerald-outline" : "btn-danger-outline"}`}
            onClick={toggleKillSwitch}
          >
            {ksActive ? <ShieldCheck size={15} /> : <ShieldAlert size={15} />}
            {ksActive ? "Clear Kill Switch" : "Kill Switch"}
          </button>
          <button className="btn" onClick={refreshAll}>
            <RefreshCw size={15} /> Refresh
          </button>
        </div>
      </header>

      {/* Notification Banner */}
      {banner && (
        <div className={`banner ${banner.type}`}>
          <span>{banner.message}</span>
          <button
            className="btn"
            style={{ padding: "4px 10px", fontSize: "0.74rem" }}
            onClick={() => setBanner(null)}
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Top KPI Strip */}
      <section className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Exness Account</div>
          <div className="kpi-value mono">#{account.account_id || "-"}</div>
          <div className="kpi-sub">
            {account.is_demo ? (
              <span className="badge emerald">DEMO VERIFIED</span>
            ) : (
              <span className="badge neutral">{loading ? "Connecting..." : "Checking"}</span>
            )}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Demo Balance</div>
          <div className="kpi-value mono">
            {acctState.balance ?? "-"} {account.currency || "USD"}
          </div>
          <div className="kpi-sub mono">Equity: {acctState.equity ?? "-"}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">{symbol} Live Bid / Ask</div>
          <div className="kpi-value mono">
            {quote.bid ?? "-"} / {quote.ask ?? "-"}
          </div>
          <div className="kpi-sub mono">Spread: {quote.spread ?? "-"}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">DragonflyTransformer v5</div>
          <div className="kpi-value">
            {dfStatus?.model_ready ? (
              <span style={{ color: "var(--emerald)" }}>READY (M1)</span>
            ) : (
              <span style={{ color: "var(--amber)" }}>UNTRAINED</span>
            )}
          </div>
          <div className="kpi-sub mono">
            {dfStatus?.model_metadata?.buy_threshold != null
              ? `B:${dfStatus.model_metadata.buy_threshold} / S:${dfStatus.model_metadata.sell_threshold} · ${dfStatus?.cached_m1_candles ?? 0} bars`
              : `Cached M1: ${dfStatus?.cached_m1_candles ?? 0}`}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">24/7 Loop &amp; Auto-Trade</div>
          <div className="kpi-value">
            {liveLoop?.enabled ? (
              <span style={{ color: "var(--emerald)" }}>ON ({liveLoop.symbol})</span>
            ) : (
              <span style={{ color: "var(--muted)" }}>OFF</span>
            )}
          </div>
          <div className="kpi-sub mono">
            Runs: {liveLoop?.runs_count ?? 0} · Auto:{" "}
            <b style={{ color: liveLoop?.auto_trade_enabled ? "var(--emerald)" : "var(--muted)" }}>
              {liveLoop?.auto_trade_enabled ? "YES" : "NO"}
            </b>
          </div>
        </div>
      </section>

      {/* Main Tabs */}
      <nav className="tabs">
        <button
          className={`tab-btn ${activeTab === "dragonfly" ? "active" : ""}`}
          onClick={() => setActiveTab("dragonfly")}
        >
          <Brain size={16} /> Dragonfly ML Cockpit
        </button>
        <button
          className={`tab-btn ${activeTab === "trade" ? "active" : ""}`}
          onClick={() => setActiveTab("trade")}
        >
          <Zap size={16} /> Exness Demo Trading
        </button>
        <button
          className={`tab-btn ${activeTab === "agent" ? "active" : ""}`}
          onClick={() => setActiveTab("agent")}
        >
          <Cpu size={16} /> LangGraph Logical Brain
        </button>
        <button
          className={`tab-btn ${activeTab === "audit" ? "active" : ""}`}
          onClick={() => setActiveTab("audit")}
        >
          <FileText size={16} /> Audit Log
        </button>
      </nav>

      {/* Active Tab Content */}
      {activeTab === "dragonfly" && (
        <DragonflyTab
          symbol={symbol}
          killSwitchActive={ksActive}
          quote={quote}
          snapshotData={snapshot}
          adviceData={advice}
          dfStatus={dfStatus}
          liveLoop={liveLoop}
          diagnosis={diagnosis}
          experiences={experiences}
          activity={activity}
          slLessons={slLessons}
          patternMastery={patternMastery}
          onRefresh={refreshAll}
          onNotify={notify}
        />
      )}
      {activeTab === "trade" && (
        <TradingTab
          symbol={symbol}
          killSwitchActive={ksActive}
          snapshotData={snapshot}
          onRefresh={refreshAll}
          onNotify={notify}
        />
      )}
      {activeTab === "agent" && (
        <AgentTab
          symbol={symbol}
          agentGraph={agentGraph}
          adviceData={advice}
          onRefresh={refreshAll}
          onNotify={notify}
        />
      )}
      {activeTab === "audit" && <AuditTab decisions={decisions} />}

      <footer style={{ marginTop: 32, textAlign: "center" }} className="muted">
        <Activity size={13} style={{ verticalAlign: "middle", marginRight: 6 }} />
        DRAGIO · React + Vite + FastAPI + LangGraph + 64-Bar DragonflyTransformer · Locked to Exness DEMO
      </footer>
    </div>
  );
}
