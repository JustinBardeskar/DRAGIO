/** Typed FastAPI client talking through Vite `/api` proxy (or VITE_API_URL). */

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") || "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });
  const isJson = res.headers.get("content-type")?.includes("application/json");
  const data = isJson ? await res.json() : await res.text();
  if (!res.ok) {
    const msg = typeof data === "object" && data && "detail" in data ? String(data.detail) : String(data);
    throw new Error(`HTTP ${res.status}: ${msg}`);
  }
  return data as T;
}

export const api = {
  getStatus: () => request<any>("/status"),
  setKillSwitch: (active: boolean, reason: string) =>
    request<any>("/kill-switch", { method: "POST", body: JSON.stringify({ active, reason }) }),
  startEngine: () => request<any>("/engine/start", { method: "POST" }),
  stopEngine: () => request<any>("/engine/stop", { method: "POST" }),
  getDecisions: (limit = 40) => request<any>(`/decisions?limit=${limit}`),

  // Exness Demo
  getExnessSnapshot: (symbol: string, timeframe = "M1", candleCount = 40) =>
    request<any>(
      `/exness/snapshot?instrument=${encodeURIComponent(symbol)}&timeframe=${timeframe}&candle_count=${candleCount}`
    ),
  placeDemoOrder: (payload: {
    instrument: string;
    side: "buy" | "sell";
    volume: number;
    stop_loss_price?: number;
    take_profit_price?: number;
  }) => request<any>("/exness/demo/order", { method: "POST", body: JSON.stringify(payload) }),
  closeDemoPosition: (positionId: string) =>
    request<any>(`/exness/demo/close/${encodeURIComponent(positionId)}`, { method: "POST", body: "{}" }),

  // LangGraph AI Agent
  getAgentGraph: () => request<any>("/agent/graph"),
  getAdvice: (symbol: string) => request<any>(`/advice?instrument=${encodeURIComponent(symbol)}`),
  getAdviceHistory: (symbol: string, limit = 15) =>
    request<any>(`/advice/history?instrument=${encodeURIComponent(symbol)}&limit=${limit}`),
  runAdvice: (symbol: string, newsHeadlines: string[] = []) =>
    request<any>("/advice/run", {
      method: "POST",
      body: JSON.stringify({ instrument: symbol, timeframe: "M1", news_headlines: newsHeadlines }),
    }),

  // Dragonfly Biomimetic ML
  getDragonflyStatus: (symbol: string) =>
    request<any>(`/dragonfly/status?symbol=${encodeURIComponent(symbol)}`),
  getLiveLoop: (symbol: string) =>
    request<any>(`/dragonfly/live-loop?symbol=${encodeURIComponent(symbol)}`),
  toggleLiveLoop: (enabled: boolean, symbol: string, reason = "") =>
    request<any>("/dragonfly/live-loop", {
      method: "POST",
      body: JSON.stringify({ enabled, symbol, reason }),
    }),
  toggleAutoTrade: (enabled: boolean, reason = "") =>
    request<any>("/dragonfly/auto-trade", {
      method: "POST",
      body: JSON.stringify({ enabled, reason }),
    }),
  runDragonflyPredict: (symbol: string, newsHeadlines: string[] = []) =>
    request<any>("/dragonfly/predict", {
      method: "POST",
      body: JSON.stringify({ symbol, run_logical_brain: true, news_headlines: newsHeadlines }),
    }),
  trainDragonfly: (symbol: string, bars = 3000, epochs = 10) =>
    request<any>("/dragonfly/train", {
      method: "POST",
      body: JSON.stringify({ symbol, bars, epochs, refresh_from_exness: true }),
    }),
  getExperiences: (symbol: string, limit = 30) =>
    request<any>(`/dragonfly/experiences?symbol=${encodeURIComponent(symbol)}&limit=${limit}`),
  recordFeedback: (payload: {
    symbol: string;
    regime: string;
    side: "BUY" | "SELL";
    outcome: "TP_HIT" | "SL_HIT" | "FAST_ABORT";
    pnl_r: number;
    entry_price: number;
    exit_price: number;
    tsdn_vector: number[];
    tsdn_features?: Record<string, number>;
    h1_bias?: string;
    spotlight_surprise?: number;
    notes: string;
  }) => request<any>("/dragonfly/feedback", { method: "POST", body: JSON.stringify(payload) }),
  getActivity: (symbol: string, limit = 25) =>
    request<any>(`/dragonfly/activity?symbol=${encodeURIComponent(symbol)}&limit=${limit}`),
  getSlLessons: (symbol: string, limit = 30) =>
    request<any>(`/dragonfly/sl-lessons?symbol=${encodeURIComponent(symbol)}&limit=${limit}`),
  runSlAutopsy: (symbol: string) =>
    request<any>("/dragonfly/sl-autopsy", {
      method: "POST",
      body: JSON.stringify({ symbol }),
    }),
  getDiagnosis: (symbol: string) =>
    request<any>(`/dragonfly/diagnosis?symbol=${encodeURIComponent(symbol)}&limit=5`),
  runDiagnosis: (symbol: string) =>
    request<any>("/dragonfly/diagnose", {
      method: "POST",
      body: JSON.stringify({ symbol, auto_retrain_if_drift: false }),
    }),
  setTradingMode: (mode: "SNIPER" | "TRY_AND_LEARN", reason = "") =>
    request<any>("/dragonfly/trading-mode", {
      method: "POST",
      body: JSON.stringify({ mode, reason }),
    }),
  getPatternMastery: (symbol: string) =>
    request<any>(`/dragonfly/pattern-mastery?symbol=${encodeURIComponent(symbol)}`),
  reinforceOnline: (symbol: string) =>
    request<any>("/dragonfly/reinforce", {
      method: "POST",
      body: JSON.stringify({ symbol }),
    }),
};
