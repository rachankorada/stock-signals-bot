import { useEffect, useState } from "react";
import { api } from "../api";

interface TickerCheck {
  history: number;
  enough_history: boolean;
  beta?: number | null;
  market_share?: number | null;
  volatility?: number;
  dollar_volume?: number | null;
  overlap?: number;
  mostly_overlaps?: boolean;
  peers?: Record<string, number>;
}

interface Check {
  computed_at?: string;
  tickers: Record<string, TickerCheck>;
  groups: string[][];
}

const money = (n?: number | null) =>
  n == null ? "—" : n >= 1e9 ? `$${(n / 1e9).toFixed(1)}B` : n >= 1e6 ? `$${(n / 1e6).toFixed(0)}M` : `$${(n / 1e3).toFixed(0)}K`;

function notes(t: TickerCheck): { text: string; warn: boolean }[] {
  const out: { text: string; warn: boolean }[] = [];
  if (!t.enough_history) out.push({ text: "Too little price history for signals yet", warn: true });
  if (t.mostly_overlaps) out.push({ text: "Largely moves like others on your list", warn: true });
  if ((t.market_share ?? 0) >= 0.5) out.push({ text: "Mostly follows the overall market", warn: false });
  if ((t.beta ?? 0) < 0) out.push({ text: "Lately tends to move against the overall market", warn: false });
  return out;
}

/** The automatic check of the user's list (GET /api/watchlist/check). `listKey` changes with the list. */
export default function ListCheck({ listKey }: { listKey: string }) {
  const [check, setCheck] = useState<Check | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  const load = () => {
    setLoading(true);
    setError("");
    api<Check>("/watchlist/check")
      .then(setCheck)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };

  useEffect(load, [listKey]);

  const symbols = check ? Object.keys(check.tickers).sort() : [];

  return (
    <section className="card list-check" aria-busy={loading}>
      <h2>How your tickers relate</h2>
      <p className="muted">
        Checked automatically whenever you change your list, from about two years of daily prices. Each ticker
        still gets its own signals.
      </p>
      {error ? (
        <p className="error" role="alert">
          {error}{" "}
          <button className="link" onClick={load}>Try again</button>
        </p>
      ) : !check ? (
        <p className="muted">Checking your list…</p>
      ) : symbols.length === 0 ? (
        <p className="muted">Add tickers to see how they relate.</p>
      ) : (
        <>
          <h3>Move together</h3>
          {check.groups.length ? (
            <ul className="groups">
              {check.groups.map((g) => (
                <li key={g.join()}>{g.join(", ")}</li>
              ))}
            </ul>
          ) : (
            <p className="muted">None of your tickers move closely together beyond the overall market.</p>
          )}
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Ticker</th>
                  <th scope="col" title="Tickers on your list whose daily moves, beyond the market's, line up with this one (1.00 = always)">
                    Moves with
                  </th>
                  <th scope="col" title="How much it tends to move when the overall market moves 1% (beta)">
                    Market sensitivity
                  </th>
                  <th scope="col" title="Typical size of its price swings over a year (annualised volatility)">
                    Yearly swing
                  </th>
                  <th scope="col" title="Average value traded per day over the last 60 sessions">Daily trading</th>
                  <th scope="col">Notes</th>
                </tr>
              </thead>
              <tbody>
                {symbols.map((s) => {
                  const t = check.tickers[s];
                  const peers = Object.entries(t.peers ?? {});
                  return (
                    <tr key={s}>
                      <th scope="row">{s}</th>
                      <td>{peers.length ? peers.map(([p, c]) => `${p} ${c.toFixed(2)}`).join(", ") : "—"}</td>
                      <td>{t.beta == null ? "—" : `${t.beta.toFixed(1)}×`}</td>
                      <td>{t.volatility == null ? "—" : `${Math.round(t.volatility * 100)}%`}</td>
                      <td>{money(t.dollar_volume)}</td>
                      <td>
                        {notes(t).length
                          ? notes(t).map((n) => (
                              <span key={n.text} className={n.warn ? "note warn" : "note"}>{n.text}</span>
                            ))
                          : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {check.computed_at && (
            <p className="hint">
              {loading ? "Updating…" : `Checked ${new Date(check.computed_at).toLocaleString()}`}
            </p>
          )}
        </>
      )}
    </section>
  );
}
