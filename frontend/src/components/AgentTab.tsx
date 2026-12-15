import { useState } from "react";
import { Cpu, Play, ShieldCheck, Sparkles } from "lucide-react";
import { api } from "../api";

interface Props {
  symbol: string;
  agentGraph: any;
  adviceData: any;
  onRefresh: () => Promise<void>;
  onNotify: (type: "success" | "error" | "info" | "warning", message: string) => void;
}

export function AgentTab({ symbol, agentGraph, adviceData, onRefresh, onNotify }: Props) {
  const [headline, setHeadline] = useState("");
  const [busy, setBusy] = useState(false);
  const [localTrace, setLocalTrace] = useState<any[] | null>(null);

  const agents: any[] = agentGraph?.agents || [];
  const serverTrace: any[] = adviceData?.step_trace || [];
  const trace: any[] = serverTrace.length > 0 ? serverTrace : localTrace || [];
  const advice = adviceData?.advice;
  const traceMap = Object.fromEntries(trace.map((s: any) => [s.agent, s]));
  const debate = traceMap["bull_bear_debate"];
  const geminiLive = Boolean(agentGraph?.gemini_configured);
  const riskBand = agentGraph?.risk_band_pct || { min: 0.5, base: 1.0, max: 2.0 };

  const handleRun = async () => {
    setBusy(true);
    try {
      const headlines = headline.trim() ? [headline.trim()] : [];
      const res = await api.runAdvice(symbol, headlines);
      if (Array.isArray(res?.step_trace) && res.step_trace.length > 0) {
        setLocalTrace(res.step_trace);
      }
      const adv = res.advice;
      const riskStr = adv.recommended_risk_pct != null ? ` · Risk ${adv.recommended_risk_pct}%` : "";
      onNotify(
        adv.action === "ALLOW" ? "success" : adv.action === "BLOCK" ? "error" : "warning",
        `LangGraph Brain (${symbol}): ${adv.action} (${adv.size_multiplier}x${riskStr} · H1 ${String(
          adv.h1_bias || "neutral"
        ).toUpperCase()})`
      );
      await onRefresh();
    } catch (err: any) {
      onNotify("error", err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              <Cpu size={18} color="#6366f1" />
              <span>LangGraph 7-Node Advisory, Bull vs. Bear Debate &amp; Dynamic Risk (`ai_agent/`)</span>
            </div>
            <p className="muted" style={{ marginTop: 4 }}>
              1H Direction + Live Gold/BTC Macro News + Dual Bull vs. Bear Debate + Dynamic Capital Risk ({riskBand.min}
              %–{riskBand.max}% hard-capped by Risk Spine).
            </p>
          </div>
          <div className="pill-group">
            <span className={`badge ${geminiLive ? "emerald" : "amber"}`}>
              <Sparkles size={12} />
              {geminiLive
                ? `Gemini LIVE (${agentGraph?.gemini_model || "gemini-3.5-flash-lite"})`
                : "Gemini Key Not Set (.env)"}
            </span>
            {advice && (
              <span
                className={`badge ${
                  advice.action === "ALLOW" ? "emerald" : advice.action === "BLOCK" ? "crimson" : "amber"
                }`}
              >
                {advice.action} ({advice.size_multiplier}x
                {advice.recommended_risk_pct != null ? ` · ${advice.recommended_risk_pct}% risk` : ""}){" "}
                {adviceData?.is_stale ? "· STALE" : "· FRESH"}
              </span>
            )}
          </div>
        </div>

        {/* Bull vs. Bear Two-Way Debate Bar */}
        {debate && (
          <div
            style={{
              marginBottom: 16,
              padding: "12px 14px",
              borderRadius: 12,
              background: "var(--surface-2)",
              border: "1px solid var(--border)",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
              <span style={{ fontWeight: 700, color: "var(--emerald)", fontSize: "0.86rem" }}>
                BULL CASE: {debate.bull_score ?? 50}%
              </span>
              <span className="badge cyan">Debate Winner: {debate.winner || "CONTESTED"}</span>
              <span style={{ fontWeight: 700, color: "var(--crimson)", fontSize: "0.86rem" }}>
                BEAR CASE: {debate.bear_score ?? 50}%
              </span>
            </div>
            <div
              style={{
                height: 8,
                borderRadius: 99,
                overflow: "hidden",
                display: "flex",
                background: "rgba(255,255,255,0.08)",
                marginBottom: 10,
              }}
            >
              <div style={{ width: `${debate.bull_score ?? 50}%`, background: "var(--emerald)" }} />
              <div style={{ width: `${debate.bear_score ?? 50}%`, background: "var(--crimson)" }} />
            </div>
            <div className="grid-2" style={{ gap: 10 }}>
              <p style={{ fontSize: "0.78rem", color: "var(--text)" }}>
                <b style={{ color: "var(--emerald)" }}>Bull Thesis:</b> {debate.bull_case}
              </p>
              <p style={{ fontSize: "0.78rem", color: "var(--text)" }}>
                <b style={{ color: "var(--crimson)" }}>Bear Thesis:</b> {debate.bear_case}
              </p>
            </div>
          </div>
        )}

        <div className="grid-3">
          {agents.map((ag: any, idx: number) => {
            const step = traceMap[ag.id];
            return (
              <div key={ag.id} className="kpi-card">
                <div className="kpi-label">
                  {idx + 1}. {ag.name}
                </div>
                <div className="muted mono" style={{ fontSize: "0.7rem", marginBottom: 8 }}>
                  {ag.file}
                </div>
                <p style={{ fontSize: "0.8rem", color: "var(--muted)", marginBottom: 10 }}>{ag.role}</p>
                {step ? (
                  <div>
                    <span
                      className={`badge ${
                        String(step.verdict || "").includes("BLOCK") ||
                        String(step.verdict || "").includes("REJECT")
                          ? "crimson"
                          : String(step.verdict || "").includes("REDUCE")
                          ? "amber"
                          : "cyan"
                      }`}
                    >
                      {step.verdict}
                    </span>
                    <p className="muted" style={{ marginTop: 6, fontSize: "0.75rem", lineHeight: 1.45 }}>
                      {step.notes}
                    </p>
                  </div>
                ) : (
                  <span className="badge neutral">Standby — click Run below</span>
                )}
              </div>
            );
          })}
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <ShieldCheck size={17} color="#10b981" />
              <span>Run Live H1 + Macro News + Dynamic Risk Check ({symbol})</span>
            </div>
          </div>
          <div className="input-group">
            <label>Optional Test Headline (leave blank for automatic live Gemini Gold/BTC news scan)</label>
            <input
              className="input"
              placeholder='Try "FOMC rate decision today" to test instant BLOCK veto...'
              value={headline}
              onChange={(e) => setHeadline(e.target.value)}
            />
          </div>
          <button className="btn btn-primary" disabled={busy} onClick={handleRun}>
            <Play size={15} /> {busy ? "Running 7-Node LangGraph..." : `Run LangGraph Brain (${symbol})`}
          </button>

          {advice && (
            <div style={{ marginTop: 16 }}>
              <div className="pill-group" style={{ marginBottom: 10 }}>
                <span className="badge cyan">H1 Bias: {String(advice.h1_bias || "neutral").toUpperCase()}</span>
                <span className="badge neutral">News Risk: {String(advice.news_risk || "low").toUpperCase()}</span>
                {advice.recommended_risk_pct != null && (
                  <span className="badge emerald">Dynamic Risk: {advice.recommended_risk_pct}%</span>
                )}
              </div>
              <div className="kpi-label">Latest Persisted SQLite Summary</div>
              <p style={{ fontSize: "0.84rem", marginTop: 6, lineHeight: 1.5 }}>{advice.summary}</p>
              <p className="muted mono" style={{ marginTop: 6 }}>
                Provider: {advice.provider} | Thread: {advice.thread_id} | Expires:{" "}
                {String(advice.expires_at).slice(0, 19)}
              </p>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">Compiled LangGraph Topology (`/agent/graph`)</div>
          </div>
          <div className="code-block">{agentGraph?.topology?.mermaid || "Loading graph..."}</div>
        </div>
      </div>
    </div>
  );
}
