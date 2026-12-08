const TOKEN_KEY = "sa_token";

export const getToken = () => localStorage.getItem(TOKEN_KEY);
export const setToken = (token: string | null) =>
  token ? localStorage.setItem(TOKEN_KEY, token) : localStorage.removeItem(TOKEN_KEY);

export async function api<T = any>(path: string, options: RequestInit = {}): Promise<T> {
  const token = getToken();
  const res = await fetch("/api" + path, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: "Bearer " + token } : {}),
      ...(options.headers || {}),
    },
  });
  if (res.status === 401 && token && !path.startsWith("/auth")) {
    setToken(null);
    window.location.href = "/login";
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || "Something went wrong. Try again.");
  return data as T;
}

export const post = <T = any>(path: string, body?: unknown) =>
  api<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });

export interface Signal {
  id: number;
  symbol: string;
  timeframe: number;
  direction: number;
  side: "BUY" | "SELL";
  strategy: string;
  strategy_label: string;
  agreeing: string[];
  entry: number;
  entry_max: number;
  stop: number;
  tp1: number;
  tp2: number;
  risk: number;
  cost_r: number;
  confidence: number;
  /** what the app shows instead of the confidence: weak 20-40%, moderate 40-55%, strong 55%+ */
  strength: Strength;
  /** other timeframes that showed the same pattern direction during this signal's bar */
  confirm: number[];
  reasons: string[];
  history: { trades?: number; win_rate?: number; expectancy_r?: number };
  validated: number;
  status: "active" | "tp1_hit" | "tp2_hit" | "tp1_closed" | "stopped" | "expired";
  created_at: string;
  expires_at: string;
  closed_at: string | null;
  exit_price: number | null;
  result_r: number | null;
}

export interface UserSettings {
  min_confidence: number;
  timeframes: number[];
  long_only: boolean;
  push: boolean;
  sound: boolean;
  swing: boolean;
}

export interface User {
  id: number;
  email: string;
  settings: UserSettings;
}

export const STATUS_LABEL: Record<Signal["status"], string> = {
  active: "Active",
  tp1_hit: "Target hit",
  tp2_hit: "Target 2 hit",
  tp1_closed: "Closed after target 1",
  stopped: "Stop hit",
  expired: "End of day",
};

/** A signal runs until its stop, its target or the end of the day. */
export const isOpen = (s: Signal) => s.status === "active";
/** Swing trades: multi-day BUY signals with an estimated timeline (backend/engine/swing.py). */
export const SWING_TF = 1440;
export const SWING_ESTIMATE = "about 4 weeks (3–6)";
export const isSwing = (s: Signal) => s.timeframe === SWING_TF;
export const tfLabel = (s: Signal) => (isSwing(s) ? "swing trade" : `${s.timeframe}m`);
/** When a signal ends it is shown as the opposite signal: the exit. */
export const exitSide = (s: Signal) => (s.direction > 0 ? "SELL" : "BUY");

const NY = "America/New_York";
export const timeET = (iso: string) =>
  new Date(iso).toLocaleTimeString("en-US", { timeZone: NY, hour: "numeric", minute: "2-digit" });
export const dateET = (iso: string) =>
  new Date(iso).toLocaleDateString("en-US", { timeZone: NY, month: "short", day: "numeric" });
const dayET = (d: Date) => d.toLocaleDateString("en-CA", { timeZone: NY });
/** Ended today (New York time): its exit stays up with the live signals until the market closes. */
export const endedToday = (s: Signal) => !isOpen(s) && !!s.closed_at && dayET(new Date(s.closed_at)) === dayET(new Date());
export const price = (n: number) => n.toFixed(2);
export const pct = (n: number) => (n * 100).toFixed(0) + "%";

export type Strength = "weak" | "moderate" | "strong";
export const STRENGTH_LABEL: Record<Strength, string> = { weak: "Weak", moderate: "Moderate", strong: "Strong" };
/** The minimum-strength setting is stored as a confidence floor (0, 40 or 55). */
export const STRENGTH_FLOOR: Record<Strength, number> = { weak: 0, moderate: 40, strong: 55 };
export const floorStrength = (min: number): Strength => (min >= 55 ? "strong" : min >= 40 ? "moderate" : "weak");
export const confirmLabel = (tfs: number[] | undefined) => (tfs ?? []).map((t) => `${t}m`).join(" · ");
export const signedR = (n: number) => (n >= 0 ? "+" : "") + n.toFixed(2) + "R";

// ---- device notifications ----

function keyBytes(base64: string) {
  const padded = (base64 + "=".repeat((4 - (base64.length % 4)) % 4)).replace(/-/g, "+").replace(/_/g, "/");
  return Uint8Array.from(atob(padded), (c) => c.charCodeAt(0));
}

export const pushSupported = () =>
  "serviceWorker" in navigator && "PushManager" in window && "Notification" in window;

export async function enablePush() {
  if (!pushSupported()) {
    throw new Error("This browser cannot receive push notifications. On iPhone, add this site to your Home Screen first.");
  }
  const permission = await Notification.requestPermission();
  if (permission !== "granted") {
    throw new Error("Notifications are blocked. Allow them for this site in your browser settings.");
  }
  const registration = await navigator.serviceWorker.ready;
  const { key } = await api<{ key: string }>("/push/key");
  const sub = await registration.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: keyBytes(key) });
  await post("/push/subscribe", sub.toJSON());
}

export async function pushEnabledHere() {
  if (!pushSupported() || Notification.permission !== "granted") return false;
  const registration = await navigator.serviceWorker.getRegistration();
  return !!(registration && (await registration.pushManager.getSubscription()));
}
