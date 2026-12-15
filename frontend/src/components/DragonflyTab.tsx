import { useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Activity,
  Brain,
  FlaskConical,
  Power,
  RefreshCw,
  ShieldAlert,
  Stethoscope,
  ThumbsDown,
  ThumbsUp,
  Zap,
} from "lucide-react";
import { api } from "../api";

interface Props {
  symbol: string;
  killSwitchActive: boolean;
  quote: any;
  snapshotData?: any;
  adviceData?: any;
  dfStatus: any;
  liveLoop: any;
  diagnosis: any;
  experiences: any[];
  activity: any;
  slLessons: any;
  patternMastery?: any;
  onRefresh: () => Promise<void>;
  onNotify: (type: "success" | "error" | "info" | "warning", message: string) => void;
}

export function DragonflyTab({
  symbol,
  killSwitchActive,
  quote,
  snapshotData,
  adviceData,
  dfStatus,
  liveLoop,
  diagnosis,
  experiences,
  activity,
  slLessons,
  patternMastery,
  onRefresh,
  onNotify,
}: Props) {
  const [manualPred, setManualPred] = useState<any>(null);
  const [busy, setBusy] = useState<string | null>(null);

  const livePred = manualPred?.instrument === symbol ? manualPred : liveLoop?.latest_prediction || null;
  const loopEnabled = Boolean(liveLoop?.enabled);
  const autoTradeEnabled = Boolean(liveLoop?.auto_trade_enabled);
  const masteryItems: any[] = patternMastery?.items || [];
  const loopSymbol = liveLoop?.symbol || symbol;
  const memStats = dfStatus?.memory_stats || {};
  const modelMeta = dfStatus?.model_metadata;
  const latestDiag = diagnosis?.latest;
  const openPositions: any[] = snapshotData?.snapshot?.positions || [];
  const adviceTrace: any[] = adviceData?.step_trace || [];
  const debateStep = adviceTrace.find((s: any) => s.agent === "bull_bear_debate") || null;
  const oosMetrics = modelMeta?.oos_metrics || null;
  const haBaseline = modelMeta?.ha_baseline_oos_metrics || null;

  const handleToggleLoop = async (enabled: boolean) => {
    setBusy("loop");
    try {
      await api.toggleLiveLoop(enabled, symbol, `Toggled ${enabled ? "ON" : "OFF"} from React UI`);
      onNotify(
        enabled ? "success" : "info",
        enabled
          ? `24/7 Live Server Predictions turned ON for ${symbol} (M1).`
          : `24/7 Live Server Predictions turned OFF.`
      );
      await onRefresh();
    } catch (err: any) {
      onNotify("error", err.message);
    } finally {
      setBusy(null);
    }
  };

  const handleToggleAutoTrade = async (enabled: boolean) => {
    setBusy("auto_trade");
    try {
      await api.toggleAutoTrade(
        enabled,
        `User set Auto-Trade Demo to ${enabled ? "YES" : "NO"} from React UI`
      );
      onNotify(
        enabled ? "warning" : "info",
        enabled
          ? `Auto-Trade Exness Demo set to YES — approved strikes will place Demo orders with SL & TP automatically.`
          : `Auto-Trade Exness Demo set to NO — signals & predictions only (no automatic orders).`
      );
      await onRefresh();
    } catch (err: any) {
      onNotify("error", err.message);
    } finally {
      setBusy(null);
    }
  };

  const handleReinforceOnline = async () => {
    setBusy("reinforce");
    try {
      const res = await api.reinforceOnline(symbol);
      onNotify(
        res.accepted ? "success" : "info",
        res.accepted
          ? `Online ML Reinforcement (${symbol}): Specialists updated from ${res.live_samples_used} live/graded trades (TP=${res.tp_samples}, SL=${res.sl_samples}).`
          : `Online ML Reinforcement (${symbol}): ${res.status} — ${res.reason || "Validation gate kept previous weights."}`
      );
      await onRefresh();
    } catch (err: any) {
      onNotify("error", err.message);
    } finally {
      setBusy(null);
    }
  };

  const handlePredict = async () => {
    setBusy("predict");
    try {
      const res = await api.runDragonflyPredict(symbol);
      setManualPred(res);
      const dir = res?.signal?.direction || "NO_TRADE";
      onNotify(
        dir === "NO_TRADE" ? "info" : "success",
        `DragonflyTransformer (${symbol} M1): ${dir} — ${res?.signal?.reason || ""}`
      );
      await onRefresh();
    } catch (err: any) {
      onNotify("error", err.message);
    } finally {
      setBusy(null);
    }
  };

  const handleTrain = async () => {
    setBusy("train");
    try {
      const res = await api.trainDragonfly(symbol, 10000, 10);
      onNotify(
        res.promoted ? "success" : "info",
        `Walk-forward v4 training done for ${symbol} | Promoted: ${res.promoted} | OOS Win: ${res.oos_metrics?.win_rate_pct}% | PF: ${res.oos_metrics?.profit_factor} | Net R: ${res.oos_metrics?.net_r}`
      );
      await onRefresh();
    } catch (err: any) {
      onNotify("error", err.message);
    } finally {
      setBusy(null);
    }
  };

  const handleDiagnose = async () => {
    setBusy("diagnose");
    try {
      const res = await api.runDiagnosis(symbol);
      onNotify(
        res.health_status === "HEALTHY" ? "success" : res.health_status === "DEGRADED" ? "error" : "warning",
        `Strategy Doctor (${symbol}): ${res.health_status} — ${res.summary}`
      );
      await onRefresh();
    } catch (err: any) {
      onNotify("error", err.message);
    } finally {
      setBusy(null);
    }
  };

  const handleFeedback = async (outcome: "TP_HIT" | "SL_HIT") => {
    if (!livePred) return;
    setBusy(outcome);
    try {
      const adj = livePred.adjusted_probs || {};
      const side = (adj.STRIKE_BUY || 0) >= (adj.STRIKE_SELL || 0) ? "BUY" : "SELL";
      const px = Number(quote?.ask || 1.0);
      const atr = Number(livePred.atr_14 || 1.0);
      const res = await api.recordFeedback({
        symbol,
        regime: livePred.regime?.name || "TIGHT_SCALP",
        side,
        outcome,
        pnl_r: outcome === "TP_HIT" ? 1.5 : -1.0,
        entry_price: px,
        exit_price: outcome === "TP_HIT" ? px + 1.5 * atr : px - atr,
        tsdn_vector: livePred.tsdn_latent || new Array(16).fill(0),
        tsdn_features: livePred.tsdn_features || {},
        h1_bias: livePred.langgraph_brain?.advice?.h1_bias || "neutral",
        spotlight_surprise: Number(livePred.spotlight_surprise || 0),
        notes: `Feedback logged from React Cockpit (${outcome})`,
      });
      if (outcome === "SL_HIT" && res?.sl_lesson) {
        onNotify(
          "warning",
          `SL Autopsy #${res.sl_lesson.id} Solved (${res.sl_lesson.root_cause_code}): permanent prevention rule saved so this mistake won't repeat!`
        );
      } else {
        onNotify(
          outcome === "TP_HIT" ? "success" : "warning",
          `${outcome} saved to Experience Memory — re-run prediction to see updated confidence delta.`
        );
      }
      await onRefresh();
    } catch (err: any) {
      onNotify("error", err.message);
    } finally {
      setBusy(null);
    }
  };

  const tsdnChartData = livePred?.tsdn_features
    ? Object.entries(livePred.tsdn_features).map(([name, val]) => ({
        name: name.replace(/_/g, " "),
        value: Number(val),
      }))
    : [];

  const attnChartData = (livePred?.attn_weights || []).map((w: number, idx: number, arr: number[]) => ({
    bar: `-${arr.length - 1 - idx}m`,
    weight: Number(w),
  }));

  const oos = modelMeta?.oos_metrics;
  const base = modelMeta?.ha_baseline_oos_metrics;

  return (
    <div>
      {/* 24/7 Live Prediction Server ON/OFF Banner */}
      <div className="card" style={{ borderColor: loopEnabled ? "rgba(16,185,129,0.5)" : "var(--border)" }}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <div>
            <div className="card-title">
              <Power size={18} color={loopEnabled ? "#10b981" : "#8b9bb4"} />
              <span>24/7 Server-Side Live Predictions</span>
              {loopEnabled ? (
                <span className="badge emerald">
                  <span className="pulse-dot" /> ON — {loopSymbol} (M1)
                </span>
              ) : (
                <span className="badge neutral">OFF</span>
              )}
            </div>
            <p className="muted" style={{ marginTop: 6 }}>
              {loopEnabled
                ? `Running continuously day & night on the FastAPI server (runs: ${liveLoop?.runs_count || 0} | last closed M1 bar: ${liveLoop?.last_candle_time || "waiting..."})`
                : `Turn ON to automatically fetch live Exness M1 candles for ${symbol} 24/7 — keeps running even if you close this browser.`}
            </p>
          </div>
          <div className="pill-group">
            {loopEnabled ? (
              <>
                {loopSymbol !== symbol && (
                  <button className="btn" disabled={busy !== null} onClick={() => handleToggleLoop(true)}>
                    Switch 24/7 Loop → {symbol}
                  </button>
                )}
                <button
                  className="btn btn-danger-outline"
                  disabled={busy !== null}
                  onClick={() => handleToggleLoop(false)}
                >
                  <Power size={15} /> Turn OFF
                </button>
              </>
            ) : (
              <button
                className="btn btn-buy"
                disabled={busy !== null || killSwitchActive}
                onClick={() => handleToggleLoop(true)}
              >
                <Power size={15} /> Turn 24/7 ON ({symbol})
              </button>
            )}
          </div>
        </div>

        {/* Auto-Trade Exness Demo YES / NO Toggle Row */}
        <div
          style={{
            marginTop: 14,
            paddingTop: 14,
            borderTop: "1px solid var(--border)",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
            flexWrap: "wrap",
          }}
        >
          <div>
            <div className="card-title" style={{ fontSize: "0.92rem" }}>
              <span>Auto-Trade on Exness Demo (with Stop Loss &amp; Take Profit)</span>
              {autoTradeEnabled ? (
                <span className="badge emerald">YES — AUTO DEMO TRADING ACTIVE</span>
              ) : (
                <span className="badge neutral">NO — SIGNALS ONLY</span>
              )}
            </div>
            <p className="muted" style={{ marginTop: 4, fontSize: "0.78rem" }}>
              {autoTradeEnabled
                ? `Active: auto-sizes lot (0.5%–2.0%), sets structure-aware Dynamic TP (1:1.45–1:3.0), takes 50% partial profit at 1:1 + Breakeven & trails live every 15s (placed: ${
                    liveLoop?.auto_trades_placed || 0
                  }).`
                : "Safe mode: model runs predictions, H1 analysis, live news & counterfactuals without placing automatic Exness orders."}
            </p>
            {liveLoop?.last_auto_trade?.reason && (
              <p className="mono" style={{ marginTop: 4, fontSize: "0.74rem", color: "var(--cyan)" }}>
                Last Auto-Trade: {liveLoop.last_auto_trade.reason}
              </p>
            )}
          </div>
          <div className="pill-group">
            <button
              className={`btn ${autoTradeEnabled ? "btn-buy" : ""}`}
              disabled={busy !== null || killSwitchActive || autoTradeEnabled}
              onClick={() => handleToggleAutoTrade(true)}
            >
              YES — Auto-Trade
            </button>
            <button
              className={`btn ${!autoTradeEnabled ? "btn-danger-outline" : ""}`}
              disabled={busy !== null || !autoTradeEnabled}
              onClick={() => handleToggleAutoTrade(false)}
            >
              NO — Signals Only
            </button>
          </div>
        </div>

        {/* Unified Adaptive Sniper Mode Row (Merged Sniper + Live Try & Learn Reinforcement) */}
        <div
          style={{
            marginTop: 14,
            paddingTop: 14,
            borderTop: "1px solid var(--border)",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
            flexWrap: "wrap",
          }}
        >
          <div>
            <div className="card-title" style={{ fontSize: "0.92rem" }}>
              <span>Brain Mode</span>
              <span className="badge emerald">UNIFIED ADAPTIVE SNIPER — ACTIVE</span>
            </div>
            <p className="muted" style={{ marginTop: 4, fontSize: "0.78rem" }}>
              One smart brain combining Sniper discipline with continuous live reinforcement: learns silently ($0 risk) on
              medium setups, tests strong new setups small (≤0.50%), grows winning patterns up to 2.00%, blocks SL
              mistakes permanently, and puts losing patterns in timeout (&lt; 25) until 3 shadow wins prove recovery.
            </p>
          </div>
          <div className="pill-group">
            <span className="badge neutral mono">Practice: 0.22–0.33 ($0)</span>
            <span className="badge amber mono">Probe: 0.34–0.51 (≤0.5%)</span>
            <span className="badge cyan mono">Sniper: ≥0.52 (0.5%→2%)</span>
          </div>
        </div>
      </div>

      {/* Live Pattern Mastery Scoreboard & Online ML Reinforcement */}
      <div className="card" style={{ borderColor: "rgba(99,102,241,0.4)" }}>
        <div className="card-header">
          <div>
            <div className="card-title">
              <Brain size={18} color="#6366f1" />
              <span>Live Pattern Mastery Scoreboard ({symbol})</span>
              <span className="badge cyan mono">
                Online ML Updates: {patternMastery?.online_reinforce_count ?? 0}
              </span>
            </div>
            <p className="muted" style={{ marginTop: 4, fontSize: "0.8rem" }}>
              Every live TP increases a pattern&apos;s Score (0 → 100) and scales trade strength (0.50% → 1.00% → 1.50% →
              2.00%). Every SL lowers Score, saves a permanent SL rule, arms a 10m cooldown, and auto-mutes weak
              patterns (&lt; 25). LightGBM Specialists auto-reinforce every 5 closed live trades.
            </p>
          </div>
          <button className="btn" disabled={busy !== null} onClick={handleReinforceOnline}>
            <RefreshCw size={15} /> {busy === "reinforce" ? "Reinforcing ML..." : "Reinforce ML From Live Results"}
          </button>
        </div>

        {masteryItems.length === 0 ? (
          <p className="muted" style={{ fontSize: "0.82rem" }}>
            No closed live trades scored yet for {symbol}. All patterns start at neutral <b>50 / 100 (LEARNING · 0.50% risk)</b>{" "}
            — as live Demo trades hit TP or SL, each pattern&apos;s live score, strength tier, and mute status will appear here.
          </p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Pattern (Archetype · Regime · Side)</th>
                  <th>Score (0–100)</th>
                  <th>Tier</th>
                  <th>Trade Strength</th>
                  <th>W / BE / L (Win%)</th>
                  <th>Net R</th>
                  <th>Last Outcome</th>
                </tr>
              </thead>
              <tbody className="mono">
                {masteryItems.map((pm: any) => {
                  const sc = Number(pm.score ?? 50);
                  const barColor =
                    pm.auto_muted || sc < 25
                      ? "var(--crimson)"
                      : sc >= 75
                      ? "var(--emerald)"
                      : sc >= 60
                      ? "var(--cyan)"
                      : sc >= 40
                      ? "var(--amber)"
                      : "var(--crimson)";
                  return (
                    <tr key={pm.pattern_key}>
                      <td>
                        <b>{pm.archetype}</b> · {pm.regime} ·{" "}
                        <span style={{ color: pm.side === "BUY" ? "var(--emerald)" : "var(--crimson)" }}>{pm.side}</span>
                      </td>
                      <td style={{ minWidth: 140 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                          <div style={{ flex: 1, height: 7, borderRadius: 99, background: "rgba(255,255,255,0.08)", overflow: "hidden" }}>
                            <div style={{ width: `${Math.min(100, Math.max(0, sc))}%`, height: "100%", background: barColor }} />
                          </div>
                          <b>{sc.toFixed(0)}</b>
                        </div>
                      </td>
                      <td>
                        <span
                          className={`badge ${
                            pm.tier === "MASTERED" || pm.tier === "STRONG"
                              ? "emerald"
                              : pm.tier === "PROVEN"
                              ? "cyan"
                              : pm.tier === "MUTED" || pm.tier === "WEAK"
                              ? "crimson"
                              : "amber"
                          }`}
                        >
                          {pm.tier}
                        </span>
                      </td>
                      <td>{pm.auto_muted ? "0.00% (MUTED)" : `${Number(pm.risk_pct || 0).toFixed(2)}%`}</td>
                      <td>
                        {pm.wins}/{pm.breakevens}/{pm.losses} ({pm.win_rate_pct}%)
                      </td>
                      <td style={{ color: Number(pm.net_r) >= 0 ? "var(--emerald)" : "var(--crimson)" }}>
                        {Number(pm.net_r) >= 0 ? "+" : ""}{Number(pm.net_r).toFixed(2)}R
                      </td>
                      <td>{pm.last_outcome || "-"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Live Open Demo Positions & 15s Dynamic Profit Manager Strip */}
      {openPositions.length > 0 && (
        <div className="card" style={{ borderColor: "rgba(16,185,129,0.55)", background: "linear-gradient(135deg, rgba(16,185,129,0.08), var(--surface))" }}>
          <div className="card-header" style={{ marginBottom: 10 }}>
            <div className="card-title">
              <Zap size={18} color="#10b981" />
              <span>Live Exness Demo Positions ({openPositions.length} Active)</span>
              <span className="badge emerald">15s Dynamic TP · Partial +1R · BE · ATR Trail</span>
            </div>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Symbol</th>
                  <th>Side</th>
                  <th>Lots</th>
                  <th>Entry</th>
                  <th>Stop Loss</th>
                  <th>Dynamic TP</th>
                  <th>Live PnL</th>
                </tr>
              </thead>
              <tbody className="mono">
                {openPositions.map((pos: any) => {
                  const side = String(pos.direction ?? pos.side ?? pos.type ?? "").toUpperCase();
                  const openPx = Number(pos.open_price ?? pos.price_open ?? 0);
                  const curPx = side.includes("BUY") ? Number(quote?.bid ?? openPx) : Number(quote?.ask ?? openPx);
                  const vol = Number(pos.volume ?? pos.lots ?? 0);
                  const acctSt = snapshotData?.snapshot?.account_state || {};
                  const eqDiff =
                    acctSt.equity != null && acctSt.balance != null && openPositions.length === 1
                      ? Number(acctSt.equity) - Number(acctSt.balance)
                      : null;
                  const estPnl =
                    pos.profit != null
                      ? Number(pos.profit)
                      : pos.unrealized_pnl != null
                      ? Number(pos.unrealized_pnl)
                      : eqDiff != null
                      ? eqDiff
                      : (side.includes("BUY") ? curPx - openPx : openPx - curPx) * vol * 100;
                  const matchTrade =
                    liveLoop?.last_auto_trade?.instrument === String(pos.instrument ?? pos.symbol ?? "").toUpperCase()
                      ? liveLoop.last_auto_trade
                      : null;
                  const slVal = pos.stop_loss ?? pos.sl ?? matchTrade?.stop_loss ?? "-";
                  const tpVal = pos.take_profit ?? pos.tp ?? matchTrade?.take_profit ?? "-";
                  return (
                    <tr key={pos.position_id ?? pos.id}>
                      <td>#{pos.position_id ?? pos.id}</td>
                      <td><b>{pos.instrument ?? pos.symbol}</b></td>
                      <td>
                        <span className={`badge ${side.includes("BUY") ? "emerald" : "crimson"}`}>{side || "OPEN"}</span>
                      </td>
                      <td>{pos.volume ?? pos.lots}</td>
                      <td>{pos.open_price ?? pos.price_open ?? "-"}</td>
                      <td>{slVal}</td>
                      <td>{tpVal}</td>
                      <td style={{ color: estPnl >= 0 ? "var(--emerald)" : "var(--crimson)", fontWeight: 700 }}>
                        {estPnl >= 0 ? "+" : ""}{estPnl.toFixed(2)} USD
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Two-Way v4 Intelligence Strip: Dual Specialists OOS Proof + Live Bull vs. Bear Debate */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header" style={{ marginBottom: 10 }}>
            <div className="card-title">
              <Brain size={17} color="#06b6d4" />
              <span>v5 M5+M1 Pattern Specialists &amp; Blind OOS Proof ({symbol})</span>
            </div>
            {modelMeta?.buy_threshold != null && (
              <span className="badge cyan mono">
                BUY ≥ {modelMeta.buy_threshold} · SELL ≥ {modelMeta.sell_threshold}
              </span>
            )}
          </div>
          {oosMetrics ? (
            <div>
              <div className="grid-3">
                <div className="kpi-card">
                  <div className="kpi-label">Blind OOS Profit Factor</div>
                  <div
                    className="kpi-value mono"
                    style={{
                      color: Number(oosMetrics.profit_factor) >= 1.0 ? "var(--emerald)" : "var(--amber)",
                    }}
                  >
                    {oosMetrics.profit_factor}
                  </div>
                  <div className="kpi-sub mono">
                    Net R: {Number(oosMetrics.net_r) >= 0 ? "+" : ""}{oosMetrics.net_r}R
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">OOS Win / Perch</div>
                  <div className="kpi-value mono">{oosMetrics.win_rate_pct}%</div>
                  <div className="kpi-sub mono">
                    {oosMetrics.trades_taken} trades ({oosMetrics.perch_rate_pct}% perch)
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Max DD vs HA Baseline</div>
                  <div className="kpi-value mono">{oosMetrics.max_drawdown_r}R</div>
                  <div className="kpi-sub mono" style={{ color: "var(--crimson)" }}>
                    HA Naive: {haBaseline ? `${haBaseline.net_r}R` : "-"}
                  </div>
                </div>
              </div>
              <p className="muted mono" style={{ marginTop: 8, fontSize: "0.73rem" }}>
                Trained on {modelMeta?.total_bars ?? 0} real Exness M1 Bid/Ask bars · TP: {oosMetrics.tp_hits} / BE:{" "}
                {oosMetrics.breakeven_saves ?? 0} / SL: {oosMetrics.sl_hits} / Abort: {oosMetrics.fast_aborts}
              </p>
            </div>
          ) : (
            <p className="muted">No v4 blind OOS report available yet for {symbol}. Click Pull M1 &amp; Walk-Forward Retrain.</p>
          )}
        </div>

        <div className="card">
          <div className="card-header" style={{ marginBottom: 10 }}>
            <div className="card-title">
              <Activity size={17} color="#6366f1" />
              <span>Live Bull vs. Bear Two-Way Debate ({symbol})</span>
            </div>
            {debateStep ? (
              <span
                className={`badge ${
                  debateStep.winner === "BULLS"
                    ? "emerald"
                    : debateStep.winner === "BEARS"
                    ? "crimson"
                    : "cyan"
                }`}
              >
                {debateStep.winner || "CONTESTED"}
              </span>
            ) : (
              <span className="badge neutral">Waiting for next bar</span>
            )}
          </div>
          {debateStep ? (
            <div>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6, fontSize: "0.82rem" }}>
                <b style={{ color: "var(--emerald)" }}>BULLS {debateStep.bull_score ?? 50}%</b>
                <b style={{ color: "var(--crimson)" }}>BEARS {debateStep.bear_score ?? 50}%</b>
              </div>
              <div className="debate-bar">
                <div style={{ width: `${debateStep.bull_score ?? 50}%`, background: "var(--emerald)" }} />
                <div style={{ width: `${debateStep.bear_score ?? 50}%`, background: "var(--crimson)" }} />
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 10, fontSize: "0.78rem" }}>
                <p>
                  <b style={{ color: "var(--emerald)" }}>Bull Thesis:</b> {debateStep.bull_case}
                </p>
                <p>
                  <b style={{ color: "var(--crimson)" }}>Bear Thesis:</b> {debateStep.bear_case}
                </p>
              </div>
            </div>
          ) : (
            <p className="muted" style={{ fontSize: "0.82rem" }}>
              Runs automatically with every closed M1 bar (or click <b>Run Live Prediction</b> / open{" "}
              <b>LangGraph Logical Brain</b>) to debate both Bull &amp; Bear sides live with Gemini.
            </p>
          )}
        </div>
      </div>

      {/* Action Bar */}
      <div className="card">
        <div className="card-header" style={{ marginBottom: 0 }}>
          <div>
            <div className="card-title">
              <Brain size={18} color="#06b6d4" />
              <span>DragonflyTransformer Live Inference ({symbol} · M1)</span>
            </div>
            <p className="muted" style={{ marginTop: 4 }}>
              {modelMeta?.train_stats?.architecture || "64-bar 2L-4H Causal Transformer + CSTMD1 + 16-TSDN + LightGBM"} ·
              Memory: <b>{memStats.live_experiences || 0}</b> live (TP: {memStats.live_tp_hits || 0} / SL:{" "}
              {memStats.live_sl_hits || 0}) · CF: <b>{memStats.counterfactuals_evaluated || 0}</b> graded
            </p>
          </div>
          <div className="pill-group">
            <button className="btn btn-primary" disabled={busy !== null} onClick={handlePredict}>
              <Zap size={15} /> {busy === "predict" ? "Predicting..." : `Run Live Prediction (${symbol})`}
            </button>
            <button className="btn" disabled={busy !== null} onClick={handleTrain}>
              <RefreshCw size={15} /> {busy === "train" ? "Training..." : "Pull M1 & Walk-Forward Retrain"}
            </button>
          </div>
        </div>
      </div>

      {/* ACTIVE DYNAMIC REGIME & REAL-TIME BRAIN ACTIVITY FEED */}
      <div className="grid-2">
        <div className="card" style={{ borderColor: "rgba(6,182,212,0.4)" }}>
          <div className="card-header">
            <div className="card-title">
              <FlaskConical size={18} color="#06b6d4" />
              <span>Active Dynamic Regime &amp; Live Shadow Tests ({symbol})</span>
            </div>
            <span className={`badge ${loopEnabled ? "emerald" : "neutral"}`}>
              {loopEnabled ? (
                <>
                  <span className="pulse-dot" /> LIVE ANALYZING
                </>
              ) : (
                "IDLE"
              )}
            </span>
          </div>

          {(() => {
            const bp = activity?.active_strategy || livePred?.active_strategy_blueprint;
            if (!bp) {
              return (
                <p className="muted">
                  Click <b>Run Live Prediction</b> or wait for the next closed M1 bar to watch Dragonfly build and test
                  its live dynamic strategy blueprint.
                </p>
              );
            }
            const confPct = Math.min(100, Math.round((Number(bp.lead_confidence || 0) / Math.max(Number(bp.strike_threshold || 0.55), 0.1)) * 100));
            return (
              <div>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                  <div style={{ fontWeight: 700, fontSize: "0.98rem", color: "#fff" }}>{bp.strategy_name}</div>
                  <div className="pill-group">
                    {bp.setup_archetype && (
                      <span className={`badge ${bp.setup_archetype === "TREND_INTERCEPTION" ? "emerald" : bp.setup_archetype === "LIQUIDITY_SWEEP" ? "cyan" : "neutral"}`}>
                        {bp.setup_archetype}
                      </span>
                    )}
                    <span className={`badge ${bp.cstmd1_gate_open ? "cyan" : "amber"}`}>
                      {bp.cstmd1_gate_open ? "CSTMD1 GATE OPEN" : "CHOP PERCH (PROTECTED)"}
                    </span>
                  </div>
                </div>
                <p className="muted" style={{ marginTop: 6, fontSize: "0.8rem" }}>
                  {bp.selection_reason}
                </p>

                <div className="grid-3" style={{ marginTop: 12 }}>
                  <div className="kpi-card">
                    <div className="kpi-label">Dynamic TP / SL</div>
                    <div className="kpi-value mono" style={{ fontSize: "1rem" }}>
                      {bp.tp_atr_mult}x / {bp.sl_atr_mult}x ATR
                    </div>
                    <div className="kpi-sub mono">Abort: {bp.fast_abort_bars}m</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Lead Setup ({bp.lead_direction})</div>
                    <div className="kpi-value mono" style={{ fontSize: "1rem" }}>
                      {Number(bp.lead_confidence || 0).toFixed(2)} / {Number(bp.strike_threshold || 0.55).toFixed(2)}
                    </div>
                    <div className="kpi-sub mono">{confPct}% to strike trigger</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">SL Rules Enforced</div>
                    <div className="kpi-value mono" style={{ fontSize: "1rem", color: bp.sl_guard_blocked ? "var(--amber)" : "var(--emerald)" }}>
                      {bp.active_sl_lessons || 0} active
                    </div>
                    <div className="kpi-sub mono">
                      Eff: {bp.efficiency} · Sp/ATR: {bp.spread_to_atr}
                    </div>
                  </div>
                </div>

                {/* Live Shadow Counterfactual Tests */}
                <div style={{ marginTop: 14 }}>
                  <div className="kpi-label" style={{ marginBottom: 6 }}>
                    Live Shadow Strategy Tests ({(activity?.counterfactuals || []).length} recent)
                  </div>
                  {(activity?.counterfactuals || []).length === 0 ? (
                    <p className="muted" style={{ fontSize: "0.78rem" }}>
                      No shadow tests queued yet — near-miss setups (&gt;= 0.35 confidence) are automatically shadow-tested
                      against live candles here.
                    </p>
                  ) : (
                    <div className="table-wrap" style={{ maxHeight: 170, overflowY: "auto" }}>
                      <table>
                        <thead>
                          <tr>
                            <th>Bar</th>
                            <th>Side</th>
                            <th>Regime</th>
                            <th>Entry / SL / TP</th>
                            <th>Test Result</th>
                          </tr>
                        </thead>
                        <tbody className="mono">
                          {(activity?.counterfactuals || []).slice(0, 6).map((cf: any) => (
                            <tr key={cf.id}>
                              <td>{String(cf.candle_time).slice(11, 16)}</td>
                              <td>{cf.side}</td>
                              <td>{cf.regime}</td>
                              <td>
                                {cf.entry_price} / {cf.sl_price} / {cf.tp_price}
                              </td>
                              <td>
                                <span
                                  className={`badge ${
                                    cf.status === "PENDING"
                                      ? "cyan"
                                      : String(cf.outcome || "").includes("TP")
                                      ? "emerald"
                                      : String(cf.outcome || "").includes("SL")
                                      ? "crimson"
                                      : "amber"
                                  }`}
                                >
                                  {cf.status === "PENDING"
                                    ? "TESTING LIVE..."
                                    : `${cf.outcome} (${cf.pnl_r >= 0 ? "+" : ""}${cf.pnl_r}R)`}
                                </span>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            );
          })()}
        </div>

        {/* Live Brain Activity Timeline */}
        <div className="card">
          <div className="card-header">
            <div className="card-title">
              <Activity size={18} color="#10b981" />
              <span>Live Dragonfly Brain Thinking Stream ({symbol})</span>
            </div>
            <span className="badge neutral mono">
              {(activity?.events || []).length} events · auto-refresh 6s
            </span>
          </div>
          {(activity?.events || []).length === 0 ? (
            <p className="muted">
              Waiting for the next closed 1-minute bar (or click <b>Run Live Prediction</b> above) to stream live
              thinking steps here.
            </p>
          ) : (
            <div style={{ maxHeight: 330, overflowY: "auto", display: "flex", flexDirection: "column", gap: 8 }}>
              {(activity?.events || []).slice(0, 15).map((ev: any) => (
                <div
                  key={ev.id}
                  style={{
                    padding: "9px 12px",
                    borderRadius: 10,
                    background: "var(--surface-2)",
                    borderLeft: `3px solid ${
                      ev.status === "success"
                        ? "var(--emerald)"
                        : ev.status === "error"
                        ? "var(--crimson)"
                        : ev.status === "warning"
                        ? "var(--amber)"
                        : "var(--cyan)"
                    }`,
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <span
                        className={`badge ${
                          ev.phase === "SL_AUTOPSY"
                            ? "crimson"
                            : ev.phase === "AUTO_TRADE" || ev.phase === "TP_LEARNED" || ev.phase === "DYNAMIC_TP"
                            ? "emerald"
                            : ev.phase === "GEMINI_BRAIN"
                            ? "amber"
                            : "cyan"
                        }`}
                      >
                        {ev.phase}
                      </span>
                      <b style={{ fontSize: "0.83rem" }}>{ev.title}</b>
                    </div>
                    <span className="muted mono" style={{ fontSize: "0.7rem" }}>
                      {String(ev.created_at).slice(11, 19)} UTC
                    </span>
                  </div>
                  <p className="muted" style={{ marginTop: 4, fontSize: "0.76rem", lineHeight: 1.45 }}>
                    {ev.detail}
                  </p>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* AUTOMATIC SL POST-MORTEM & MISTAKE PREVENTION MEMORY */}
      <div className="card" style={{ borderColor: "rgba(245,158,11,0.4)" }}>
        <div className="card-header">
          <div>
            <div className="card-title">
              <ShieldAlert size={18} color="#f59e0b" />
              <span>Automatic Stop-Loss Post-Mortem &amp; Prevention Memory ({symbol})</span>
              <span className="badge emerald">AUTO ON EVERY SL HIT</span>
              <span className="badge amber mono">{slLessons?.count || 0} lessons saved</span>
              <span className="badge cyan mono">
                {slLessons?.total_prevented || 0} repeat mistakes prevented
              </span>
            </div>
            <p className="muted" style={{ marginTop: 4 }}>
              100% automatic (no manual button needed): the moment any Exness Demo trade hits Stop Loss, DRAGIO
              detects the close, studies <b>why</b> SL was hit, saves a permanent prevention rule in SQLite, and
              actively blocks repeating that mistake on all future candles.
            </p>
          </div>
        </div>

        {(slLessons?.items || []).length === 0 ? (
          <p className="muted">
            Watching live Exness Demo trades automatically for {symbol}. As soon as any trade hits Stop Loss, its
            automatic forensic explanation and permanent prevention rule will appear here.
          </p>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {(slLessons?.items || []).slice(0, 8).map((les: any) => (
              <div
                key={les.id}
                style={{
                  padding: "12px 14px",
                  borderRadius: 10,
                  background: "var(--surface-2)",
                  border: "1px solid var(--border)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                  <div className="pill-group">
                    <span className="badge crimson">Lesson #{les.id} · {les.root_cause_code}</span>
                    <span className="badge neutral mono">
                      {les.side} · {les.regime} · Entry {les.entry_price} → SL {les.sl_price}
                    </span>
                  </div>
                  <div className="pill-group">
                    <span className="badge emerald mono">Prevented: {les.times_prevented}×</span>
                    <span className="muted mono" style={{ fontSize: "0.72rem" }}>
                      {String(les.created_at).slice(0, 19).replace("T", " ")}
                    </span>
                  </div>
                </div>
                <p style={{ marginTop: 8, fontSize: "0.83rem", lineHeight: 1.5 }}>
                  <b style={{ color: "var(--crimson)" }}>Why SL Hit:</b> {les.why_sl_hit}
                </p>
                <p style={{ marginTop: 5, fontSize: "0.83rem", lineHeight: 1.5 }}>
                  <b style={{ color: "var(--emerald)" }}>Solved &amp; Remembered:</b> {les.solution_applied}
                </p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Live Prediction Telemetry */}
      {livePred && (
        <div className="card">
          <div className="kpi-grid" style={{ marginBottom: 14 }}>
            <div className="kpi-card">
              <div className="kpi-label">Dragonfly Signal</div>
              <div
                className="kpi-value mono"
                style={{
                  color:
                    livePred.signal?.direction === "BUY"
                      ? "var(--emerald)"
                      : livePred.signal?.direction === "SELL"
                      ? "var(--crimson)"
                      : "var(--muted)",
                }}
              >
                {livePred.signal?.direction || "NO_TRADE"}
              </div>
              <div className="kpi-sub">Fast-Abort: {livePred.expected_abort_bars}m</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Dynamic Regime</div>
              <div className="kpi-value" style={{ fontSize: "1.02rem" }}>
                {livePred.regime?.name}
              </div>
              <div className="kpi-sub mono">
                TP {livePred.regime?.tp_atr_mult}x / SL {livePred.regime?.sl_atr_mult}x ATR
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Spotlight Surprise</div>
              <div className="kpi-value mono">{livePred.spotlight_surprise}</div>
              <div className="kpi-sub mono">CSTMD1 Gate: {livePred.cstmd1_gate}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Strike Probs (Adjusted)</div>
              <div className="kpi-value mono">
                B:{(livePred.adjusted_probs?.STRIKE_BUY ?? 0).toFixed(2)} / S:
                {(livePred.adjusted_probs?.STRIKE_SELL ?? 0).toFixed(2)}
              </div>
              <div className="kpi-sub mono">
                Mem Delta: {(livePred.experience_adjustment?.delta ?? 0) >= 0 ? "+" : ""}
                {(livePred.experience_adjustment?.delta ?? 0).toFixed(3)}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">LangGraph Brain (H1 + Risk)</div>
              <div className="kpi-value">
                {livePred.langgraph_brain?.advice?.action || "ALLOW"}
              </div>
              <div className="kpi-sub mono">
                H1: {String(livePred.langgraph_brain?.advice?.h1_bias || "neutral").toUpperCase()} ·{" "}
                {livePred.langgraph_brain?.advice?.recommended_risk_pct != null
                  ? `Risk: ${livePred.langgraph_brain.advice.recommended_risk_pct}%`
                  : `Mult: ${livePred.langgraph_brain?.advice?.size_multiplier ?? 1.0}x`}
              </div>
            </div>
          </div>

          <div className="banner info" style={{ marginBottom: 14 }}>
            <div>
              <div>
                <b>Dragonfly:</b> {livePred.signal?.reason}
              </div>
              <div style={{ marginTop: 4 }}>
                <b>Experience Memory:</b> {livePred.experience_adjustment?.reason}
              </div>
              {livePred.langgraph_brain?.advice?.summary && (
                <div style={{ marginTop: 4 }}>
                  <b>Logical Brain:</b> {livePred.langgraph_brain.advice.summary}
                </div>
              )}
            </div>
          </div>

          {livePred.signal?.direction && livePred.signal.direction !== "NO_TRADE" && (
            <div className="banner success mono">
              Entry: {livePred.signal.entry_price} | Stop Loss: {livePred.signal.stop_loss} | Take Profit:{" "}
              {livePred.signal.take_profit} | Fast Abort: {livePred.expected_abort_bars}m
            </div>
          )}

          {/* Charts: 24-Feature TSDN/MTF/Divergence + 64-Bar CSTMD1 Transformer Attention */}
          <div className="grid-2" style={{ marginTop: 12 }}>
            <div>
              <h4 style={{ fontSize: "0.86rem", marginBottom: 10, color: "var(--muted)" }}>
                32-Feature M5 + M15 + H1 + M1 Live State Vector
              </h4>
              <div style={{ height: 240 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={tsdnChartData} margin={{ top: 5, right: 8, left: -18, bottom: 48 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f2b3d" />
                    <XAxis
                      dataKey="name"
                      tick={{ fill: "#8b9bb4", fontSize: 10 }}
                      angle={-35}
                      textAnchor="end"
                      interval={0}
                    />
                    <YAxis tick={{ fill: "#8b9bb4", fontSize: 10 }} />
                    <Tooltip
                      contentStyle={{ background: "#0b1220", border: "1px solid #233047", borderRadius: 8 }}
                    />
                    <Bar dataKey="value" radius={[4, 4, 0, 0]}>
                      {tsdnChartData.map((entry, idx) => (
                        <Cell key={idx} fill={entry.value >= 0 ? "#10b981" : "#ef4444"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div>
              <h4 style={{ fontSize: "0.86rem", marginBottom: 10, color: "var(--muted)" }}>
                CSTMD1 Transformer Self-Attention Over Last 64 M1 Bars
              </h4>
              <div style={{ height: 240 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={attnChartData} margin={{ top: 5, right: 8, left: -18, bottom: 20 }}>
                    <defs>
                      <linearGradient id="attnGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#06b6d4" stopOpacity={0.55} />
                        <stop offset="95%" stopColor="#06b6d4" stopOpacity={0.04} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f2b3d" />
                    <XAxis dataKey="bar" tick={{ fill: "#8b9bb4", fontSize: 10 }} interval={7} />
                    <YAxis tick={{ fill: "#8b9bb4", fontSize: 10 }} />
                    <Tooltip
                      contentStyle={{ background: "#0b1220", border: "1px solid #233047", borderRadius: 8 }}
                    />
                    <Area type="monotone" dataKey="weight" stroke="#06b6d4" fill="url(#attnGrad)" strokeWidth={2} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Feedback Test Buttons */}
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
              flexWrap: "wrap",
              marginTop: 14,
              paddingTop: 14,
              borderTop: "1px solid var(--border)",
            }}
          >
            <span className="muted">Test the Closed-Loop Experience Memory right now:</span>
            <div className="pill-group">
              <button
                className="btn btn-emerald-outline"
                disabled={busy !== null}
                onClick={() => handleFeedback("TP_HIT")}
              >
                <ThumbsUp size={15} /> Log TP Hit (+1.5R)
              </button>
              <button
                className="btn btn-danger-outline"
                disabled={busy !== null}
                onClick={() => handleFeedback("SL_HIT")}
              >
                <ThumbsDown size={15} /> Log SL Hit (-1.0R)
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Strategy Doctor (Self-Diagnosing Brain) */}
      <div className="card">
        <div className="card-header">
          <div>
            <div className="card-title">
              <Stethoscope size={18} color="#f59e0b" />
              <span>Self-Diagnosing Brain (`strategy_doctor`)</span>
              {latestDiag && (
                <span
                  className={`badge ${
                    latestDiag.health_status === "HEALTHY"
                      ? "emerald"
                      : latestDiag.health_status === "DEGRADED"
                      ? "crimson"
                      : "amber"
                  }`}
                >
                  {latestDiag.health_status}
                </span>
              )}
            </div>
            <p className="muted" style={{ marginTop: 4 }}>
              Detects Spotlight Surprise drift, Spread Decay, Stop Hunts, Counter-Trend Fighting & Chop Whipsaw.
            </p>
          </div>
          <button className="btn" disabled={busy !== null} onClick={handleDiagnose}>
            <Activity size={15} /> {busy === "diagnose" ? "Diagnosing..." : "Run Self-Diagnosis"}
          </button>
        </div>

        {latestDiag ? (
          <div>
            <p style={{ fontSize: "0.88rem", marginBottom: 10 }}>{latestDiag.summary}</p>
            <div className="kpi-grid" style={{ marginBottom: 10 }}>
              <div className="kpi-card">
                <div className="kpi-label">Surprise Drift Ratio</div>
                <div className="kpi-value mono">{latestDiag.metrics?.surprise_drift_ratio ?? 1.0}x</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Outcomes Analyzed</div>
                <div className="kpi-value mono">{latestDiag.metrics?.total_outcomes_analyzed ?? 0}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Recommended Risk Mult</div>
                <div className="kpi-value mono">
                  {latestDiag.safe_adjustments?.recommended_risk_multiplier ?? 1.0}x
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Retrain Needed</div>
                <div className="kpi-value">
                  {latestDiag.safe_adjustments?.trigger_walk_forward_retrain ? "YES" : "NO"}
                </div>
              </div>
            </div>
            {(latestDiag.root_causes || []).map((c: any, i: number) => (
              <div key={i} className="banner warning" style={{ marginBottom: 8 }}>
                <span>
                  <b>
                    {c.code} ({c.severity}):
                  </b>{" "}
                  {c.evidence} → <i>Fix: {c.fix}</i>
                </span>
              </div>
            ))}
          </div>
        ) : (
          <p className="muted">Click "Run Self-Diagnosis" to inspect strategy drift and failure root causes.</p>
        )}
      </div>

      {/* Blind OOS Walk-Forward Benchmark */}
      {oos && (
        <div className="card">
          <div className="card-header">
            <div className="card-title">Blind Out-of-Sample Walk-Forward Benchmark ({symbol} · Real Bid/Ask)</div>
            <span className="badge cyan mono">
              {modelMeta?.total_bars} M1 Bars · {modelMeta?.train_stats?.param_count?.toLocaleString()} Params
            </span>
          </div>
          <div className="kpi-grid" style={{ marginBottom: 0 }}>
            <div className="kpi-card">
              <div className="kpi-label">Dragonfly Win Rate</div>
              <div className="kpi-value mono">{oos.win_rate_pct}%</div>
              <div className="kpi-sub mono">HA Baseline: {base?.win_rate_pct}%</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Profit Factor</div>
              <div className="kpi-value mono">{oos.profit_factor}</div>
              <div className="kpi-sub mono">HA Baseline: {base?.profit_factor}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Perch Selectivity</div>
              <div className="kpi-value mono">{oos.perch_rate_pct}%</div>
              <div className="kpi-sub mono">Trades: {oos.trades_taken} (Aborts: {oos.fast_aborts})</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Max Drawdown</div>
              <div className="kpi-value mono">{oos.max_drawdown_r}R</div>
              <div className="kpi-sub mono">HA Baseline: {base?.max_drawdown_r}R</div>
            </div>
          </div>
        </div>
      )}

      {/* 24/7 Saved Live Predictions Log */}
      {(liveLoop?.recent_predictions || []).length > 0 && (
        <div className="card">
          <div className="card-header">
            <div className="card-title">Saved Live M1 Predictions Log ({symbol})</div>
            <span className="badge neutral mono">{liveLoop.recent_predictions.length} recent</span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Candle Time</th>
                  <th>Direction</th>
                  <th>Regime</th>
                  <th>P(Buy) / P(Sell)</th>
                  <th>Mem Δ</th>
                  <th>Surprise</th>
                  <th>Brain</th>
                  <th>Entry / SL / TP</th>
                </tr>
              </thead>
              <tbody className="mono">
                {liveLoop.recent_predictions.slice(0, 15).map((p: any) => (
                  <tr key={p.id}>
                    <td>{String(p.candle_time).slice(0, 19).replace("T", " ")}</td>
                    <td>
                      <span
                        className={`badge ${
                          p.direction === "BUY" ? "emerald" : p.direction === "SELL" ? "crimson" : "neutral"
                        }`}
                      >
                        {p.direction}
                      </span>
                    </td>
                    <td>{p.regime}</td>
                    <td>
                      {p.p_buy} / {p.p_sell}
                    </td>
                    <td>{p.mem_delta >= 0 ? `+${p.mem_delta}` : p.mem_delta}</td>
                    <td>{p.spotlight_surprise}</td>
                    <td>{p.brain_action}</td>
                    <td>
                      {p.entry_price ? `${p.entry_price} / ${p.stop_loss} / ${p.take_profit}` : "-"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Experience Memory Log */}
      {experiences.length > 0 && (
        <div className="card">
          <div className="card-header">
            <div className="card-title">Experience Memory & Counterfactual Replay ({symbol})</div>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Source</th>
                  <th>Regime</th>
                  <th>Side</th>
                  <th>Outcome</th>
                  <th>PnL (R)</th>
                  <th>Notes</th>
                </tr>
              </thead>
              <tbody className="mono">
                {experiences.slice(0, 15).map((e: any) => (
                  <tr key={e.id}>
                    <td>{String(e.created_at).slice(0, 19).replace("T", " ")}</td>
                    <td>{e.source}</td>
                    <td>{e.regime}</td>
                    <td>{e.side}</td>
                    <td>
                      <span
                        className={`badge ${
                          e.outcome.includes("TP") ? "emerald" : e.outcome.includes("SL") ? "crimson" : "amber"
                        }`}
                      >
                        {e.outcome}
                      </span>
                    </td>
                    <td>{e.pnl_r >= 0 ? `+${e.pnl_r}R` : `${e.pnl_r}R`}</td>
                    <td style={{ fontFamily: "Inter, sans-serif" }}>{e.notes}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
