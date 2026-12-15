import { useEffect, useState } from "react";
import { ArrowDownCircle, ArrowUpCircle, XCircle } from "lucide-react";
import { api } from "../api";

interface Props {
  symbol: string;
  killSwitchActive: boolean;
  snapshotData: any;
  onRefresh: () => Promise<void>;
  onNotify: (type: "success" | "error" | "info" | "warning", message: string) => void;
}

export function TradingTab({ symbol, killSwitchActive, snapshotData, onRefresh, onNotify }: Props) {
  const spec = snapshotData?.instrument_spec || {};
  const quote = snapshotData?.latest_quote || {};
  const positions: any[] = snapshotData?.snapshot?.positions || [];
  const tradeMode = String(spec.trade_mode || "unknown");

  const volMin = Number(spec.volume_min || 0.01);
  const volStep = Number(spec.volume_step || 0.01);
  const digits = Number(spec.point_digits || 2);

  const [volume, setVolume] = useState<string>(volMin.toFixed(2));
  const [slPrice, setSlPrice] = useState<string>("");
  const [tpPrice, setTpPrice] = useState<string>("");
  const [busy, setBusy] = useState<string | null>(null);

  useEffect(() => {
    setVolume(volMin.toFixed(2));
    setSlPrice("");
    setTpPrice("");
  }, [symbol, volMin]);

  const handleOrder = async (side: "buy" | "sell") => {
    setBusy(side);
    try {
      const payload: any = { instrument: symbol, side, volume: Number(volume) };
      if (slPrice.trim() && Number(slPrice) > 0) payload.stop_loss_price = Number(slPrice);
      if (tpPrice.trim() && Number(tpPrice) > 0) payload.take_profit_price = Number(tpPrice);

      const res = await api.placeDemoOrder(payload);
      const op = res.operation || {};
      const status = op.status || res.ack?.status || "accepted";
      if (status === "confirmed") {
        onNotify(
          "success",
          `CONFIRMED on Exness Demo! ${side.toUpperCase()} ${volume} ${symbol} (Op #${op.operation_id}) — check your Exness app.`
        );
      } else if (status === "rejected" || status === "failed") {
        onNotify("error", `Exness rejected ${side.toUpperCase()} ${symbol}: ${op.error_message || JSON.stringify(op)}`);
      } else {
        onNotify("info", `${side.toUpperCase()} ${symbol} accepted (status: ${status}).`);
      }
      await onRefresh();
    } catch (err: any) {
      onNotify("error", err.message);
    } finally {
      setBusy(null);
    }
  };

  const handleClose = async (posId: string, posSym: string) => {
    setBusy(posId);
    try {
      await api.closeDemoPosition(posId);
      onNotify("success", `Closed Exness Demo position #${posId} (${posSym}).`);
      await onRefresh();
    } catch (err: any) {
      onNotify("error", err.message);
    } finally {
      setBusy(null);
    }
  };

  return (
    <div>
      {tradeMode !== "enabled" && (
        <div className="banner warning">
          <span>
            <b>{symbol}</b> currently reports <span className="mono">trade_mode = {tradeMode}</span> (standard Gold
            closes on weekends). Switch to <b>BTCUSD</b> or <b>XAUUSD247</b> above to test an immediate live Demo fill!
          </span>
        </div>
      )}

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div className="card-title">Order Ticket → Exness Demo ({symbol})</div>
            <span className={`badge ${tradeMode === "enabled" ? "emerald" : "amber"}`}>
              {tradeMode.toUpperCase()}
            </span>
          </div>

          <div className="kpi-grid" style={{ gridTemplateColumns: "1fr 1fr", marginBottom: 14 }}>
            <div className="kpi-card">
              <div className="kpi-label">Real Bid</div>
              <div className="kpi-value mono" style={{ color: "var(--crimson)" }}>
                {quote.bid ?? "-"}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Real Ask</div>
              <div className="kpi-value mono" style={{ color: "var(--emerald)" }}>
                {quote.ask ?? "-"}
              </div>
            </div>
          </div>

          <div className="input-group">
            <label>Volume (Lots) — min {volMin}, step {volStep}</label>
            <input
              className="input mono"
              type="number"
              min={volMin}
              step={volStep}
              value={volume}
              onChange={(e) => setVolume(e.target.value)}
            />
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <div className="input-group">
              <label>Optional Stop Loss ({digits} dp)</label>
              <input
                className="input mono"
                type="number"
                placeholder="Optional"
                value={slPrice}
                onChange={(e) => setSlPrice(e.target.value)}
              />
            </div>
            <div className="input-group">
              <label>Optional Take Profit ({digits} dp)</label>
              <input
                className="input mono"
                type="number"
                placeholder="Optional"
                value={tpPrice}
                onChange={(e) => setTpPrice(e.target.value)}
              />
            </div>
          </div>

          <p className="muted mono" style={{ marginBottom: 14 }}>
            contract_size={spec.contract_size ?? "-"} | spread={quote.spread ?? "-"} | digits={digits}
          </p>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <button
              className="btn btn-buy"
              disabled={busy !== null || killSwitchActive}
              onClick={() => handleOrder("buy")}
            >
              <ArrowUpCircle size={16} /> {busy === "buy" ? "Sending..." : `BUY ${symbol}`}
            </button>
            <button
              className="btn btn-sell"
              disabled={busy !== null || killSwitchActive}
              onClick={() => handleOrder("sell")}
            >
              <ArrowDownCircle size={16} /> {busy === "sell" ? "Sending..." : `SELL ${symbol}`}
            </button>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div className="card-title">Live Open Positions on Exness Demo</div>
            <span className="badge cyan mono">{positions.length} open</span>
          </div>

          {positions.length === 0 ? (
            <p className="muted">No open positions on your Exness Demo account right now.</p>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Symbol</th>
                    <th>Side</th>
                    <th>Lots</th>
                    <th>Open</th>
                    <th>P&amp;L</th>
                    <th></th>
                  </tr>
                </thead>
                <tbody className="mono">
                  {positions.map((pos: any) => {
                    const id = String(pos.position_id);
                    const side = String(pos.side || pos.direction || "").toUpperCase();
                    return (
                      <tr key={id}>
                        <td>#{id}</td>
                        <td>{pos.instrument}</td>
                        <td>
                          <span className={`badge ${side === "BUY" ? "emerald" : "crimson"}`}>{side}</span>
                        </td>
                        <td>{pos.volume}</td>
                        <td>{pos.open_price ?? pos.price ?? "-"}</td>
                        <td style={{ color: Number(pos.profit) >= 0 ? "var(--emerald)" : "var(--crimson)" }}>
                          {pos.profit ?? "-"}
                        </td>
                        <td>
                          <button
                            className="btn btn-danger-outline"
                            style={{ padding: "5px 10px", fontSize: "0.75rem" }}
                            disabled={busy !== null}
                            onClick={() => handleClose(id, pos.instrument)}
                          >
                            <XCircle size={13} /> {busy === id ? "..." : "Close"}
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
