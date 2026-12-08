import { Link } from "react-router-dom";
import { confirmLabel, dateET, exitSide, isOpen, isSwing, pct, price, signedR, STATUS_LABEL, STRENGTH_LABEL, SWING_ESTIMATE, timeET, type Signal } from "../api";

function statusClass(s: Signal) {
  if (s.status === "stopped") return "bad";
  if (s.status === "expired") return (s.result_r ?? 0) >= 0 ? "good" : "bad";
  if (s.status === "active") return "live";
  return "good";
}

export function Level({ label, value, tone }: { label: string; value: string; tone?: string }) {
  return (
    <div className="level">
      <span>{label}</span>
      <strong className={tone}>{value}</strong>
    </div>
  );
}

/** One signal with its trade levels. `full` adds the reasons and track record. With `asExit`, an ended
 *  signal is shown as the opposite signal (SELL to close a buy, BUY to cover a short): time to exit. */
export default function SignalCard({ signal: s, full = false, asExit = false }: { signal: Signal; full?: boolean; asExit?: boolean }) {
  const exit = asExit && !isOpen(s);
  const swing = isSwing(s);
  const buy = exit ? s.direction < 0 : s.direction > 0;
  const body = (
    <>
      <div className="card-head">
        <span className={`side ${buy ? "buy" : "sell"}`}>{exit ? exitSide(s) : s.side}</span>
        <span className="ticker">{s.symbol}</span>
        {exit && <span className="chip exit">Exit</span>}
        {swing ? (
          <span className="chip swing" title={`Multi-day trade. Target expected in ${SWING_ESTIMATE}.`}>
            Swing · ~4 weeks
          </span>
        ) : (
          <span className="chip">{s.timeframe}m</span>
        )}
        {!swing && !exit && s.confirm?.length > 0 && (
          <span className="chip" title="The same pattern direction also showed on these timeframes during this signal's bar">
            Also on {confirmLabel(s.confirm)}
          </span>
        )}
        {!s.validated && <span className="chip warn" title="This setup has not passed backtest validation">Unvalidated</span>}
        <span className={`status ${statusClass(s)}`}>
          {STATUS_LABEL[s.status]}
          {s.result_r != null && ` ${signedR(s.result_r)}`}
        </span>
      </div>
      <div className="levels">
        {exit && <Level label="Exit at" value={s.exit_price != null ? price(s.exit_price) : "—"} />}
        <Level label="Entry" value={price(s.entry)} />
        <Level label="Stop loss" value={price(s.stop)} tone="neg" />
        <Level label="Target" value={price(s.tp1)} tone="pos" />
        {!exit && (swing ? <Level label="Hit target (backtest)" value={pct(s.confidence)} /> : <Level label="Strength" value={STRENGTH_LABEL[s.strength]} tone={`strength-${s.strength}`} />)}
      </div>
      <div className="card-foot">
        <span>
          {exit ? `Closes the ${s.side} from ${swing ? dateET(s.created_at) : `${timeET(s.created_at)} ET`}` : s.strategy_label}
        </span>
        <span>
          {exit && s.closed_at
            ? `Exit ${timeET(s.closed_at)} ET`
            : swing
            ? `${dateET(s.created_at)} at the open${isOpen(s) ? ` · target in ${SWING_ESTIMATE}, ends ${dateET(s.expires_at)} at the latest` : ""}`
            : `${dateET(s.created_at)}, ${timeET(s.created_at)} ET${isOpen(s) ? ` · until ${timeET(s.expires_at)} unless the stop or target is hit` : ""}`}
        </span>
      </div>
    </>
  );

  if (!full) {
    return (
      <Link to={`/signal/${s.id}`} className={`card signal ${buy ? "buy" : "sell"}`}>
        {body}
      </Link>
    );
  }

  const risk = Math.abs(s.entry - s.stop);
  return (
    <div className={`card signal ${buy ? "buy" : "sell"}`}>
      {body}
      <dl className="facts">
        <div>
          <dt>Enter no {buy ? "higher" : "lower"} than</dt>
          <dd>{price(s.entry_max)}</dd>
        </div>
        <div>
          <dt>Risk per share</dt>
          <dd>${price(risk)}</dd>
        </div>
        <div>
          <dt>Risk : reward</dt>
          <dd>1 : {(Math.abs(s.tp1 - s.entry) / risk).toFixed(2)}</dd>
        </div>
        <div>
          <dt>Estimated trading cost</dt>
          <dd>{s.cost_r.toFixed(2)}R</dd>
        </div>
        {!swing && (
          <div>
            <dt>Also seen on</dt>
            <dd>
              {s.confirm?.length
                ? `${confirmLabel(s.confirm)}: the same ${buy ? "buy" : "sell"} pattern during this bar`
                : "No other timeframe during this bar"}
            </dd>
          </div>
        )}
        {swing && (
          <div>
            <dt>Estimated timeline</dt>
            <dd>
              Target in {SWING_ESTIMATE}; ends {dateET(s.expires_at)} at the latest
            </dd>
          </div>
        )}
        {s.history.trades ? (
          <div>
            <dt>This setup in backtests</dt>
            <dd>
              {pct(s.history.win_rate ?? 0)} hit the target over {s.history.trades.toLocaleString()} trades
            </dd>
          </div>
        ) : null}
        {s.exit_price != null && (
          <div>
            <dt>Exit price</dt>
            <dd>{price(s.exit_price)}</dd>
          </div>
        )}
      </dl>
      <h3>Why this signal</h3>
      <ul className="reasons">
        {s.reasons.map((r) => (
          <li key={r}>{r}</li>
        ))}
        {s.agreeing.map((a) => (
          <li key={a}>Also confirmed by: {a}</li>
        ))}
      </ul>
      {swing ? (
        <p className="hint">
          A swing trade is held for days or weeks. It risks more of the move for a bigger payoff: the target is three
          times the distance to the stop, and in the backtest about 1 in 4 trades reached it. This setup is not
          validated. The signal runs until the stop or target is hit or the timeline ends, then turns into a SELL to
          tell you to exit.
        </p>
      ) : (
      <p className="hint">
        Confidence is the model's estimate that the target is reached before the stop loss. The signal runs until the
        stop or the target is hit, or the end of the day; then it turns into the opposite signal to tell you to exit.
      </p>
      )}
    </div>
  );
}
