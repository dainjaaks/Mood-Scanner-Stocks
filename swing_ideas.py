#!/usr/bin/env python3
"""
Swing ideas (tool #5): long-only swing trade ideas on 4H / 1H charts with daily + weekly confirmation.
Manual-entry assistant: it never connects to a broker and ignores position sizing.

GATE   Runs only "after confirmation from the mood scanner": it reads the latest row of gate_log.csv
       (written by market_scan.py). GO / SELECTIVE / CAUTIOUS = open. NO-GO, missing or stale = closed:
       ideas are then shown as WATCH only, never as actionable.
RULES  Own rules (not the scanner's):
       Context (all required): daily close > 50SMA with 20EMA > 50EMA and rising; not extended
       (< 3 daily ATR above the 20EMA, daily RSI < 78); relative strength: 63-day return beats QQQ;
       weekly close > rising 10-week EMA.
       PULLBACK  4H uptrend, earlier impulse (RSI >= 62), orderly dip to the 4H 20EMA zone on drying
                 volume, holding the 50EMA, then a bullish 4H bar closing above the prior bar's high.
       BREAKOUT  tight 30-bar 4H base under highs on drying volume, then a 4H close above the base high
                 on volume >= 1.3x average.
       RECLAIM   a 4H support level (30-bar low, touched >= 2 times) is swept by 0.2-1.0 ATR (stops taken),
                 then a 4H close back above it within 3 bars; trigger = break of the reclaim bar's high,
                 stop = under the sweep low with a 0.2 ATR buffer. A sweep that has not (yet) reclaimed is
                 listed as SWEPT (watch only, never actionable). Deeper than 1 ATR = a real breakdown, dropped.
       1H is used for timing: a READY idea whose latest 1H close is already above the trigger becomes
       TRIGGERED (1H); a 1H higher-low + close above the 1H 20EMA adds to the grade.
SELF-CHECK  Each setup type is replayed on the scanned stocks' own 1-year 4H history (entry at the signal
       close, structural stop, 2R target, 20 bars). A setup is only ACTIONABLE if it has >= --min-n
       signals, a positive average R, and beats a same-context baseline. Otherwise: WATCH (unvalidated).
       Caveats: in-sample, a hand-picked universe flatters results, and no rule is a guarantee.
MANAGE Optional --positions positions.csv (ticker,entry,stop[,date]): per-position instruction
       (hold / raise stop / partial / exit) from the 4H and daily charts.

Run after the close or pre-market (the script drops a still-forming 1H/4H/daily bar).
  python swing_ideas.py --universe file --tickers-file tickers.txt
  python swing_ideas.py --gate off            (ignore the gate, clearly labelled)
Not financial advice.
"""
import argparse, sys, os, io, time, pickle, csv
import datetime as dt
from html import escape as esc
import numpy as np
import pandas as pd
import market_scan as ms
import gate_log
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
PYDROID_ARGS = []          # e.g. ["--universe", "file", "--tickers-file", "/storage/emulated/0/Download/tickers.txt"]
GATE_OPEN = {"GO", "SELECTIVE", "CAUTIOUS"}
KINDS = ["PULLBACK", "BREAKOUT", "RECLAIM"]
HORIZON, RR = 20, 2.0      # replay: 20 four-hour bars (~10 sessions), 2R target


# ------------------------------------------------------------------ indicators / data
def ema(s, n): return s.ewm(span=n, adjust=False).mean()


def rsi(c, n=14):
    d = c.diff()
    ru = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    rd = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + ru / rd)


def atr(df, n=14):
    pc = df.Close.shift(1)
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def make_4h(d):
    day = d.index.normalize()
    blk = d.groupby(day).cumcount() // 4                  # US session: 9:30-13:30 and 13:30-16:00
    g = d.assign(day=day, blk=blk).groupby(["day", "blk"])
    o = g.agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"),
              Close=("Close", "last"), Volume=("Volume", "sum"))
    o.index = pd.DatetimeIndex([pd.Timestamp(a) + pd.Timedelta(hours=9.5 + 4 * b) for a, b in o.index])
    return o


def load_1h(tickers, chunk, pause):
    cache = os.path.join(HERE, f"scan_cache_1h1y_{dt.date.today():%Y%m%d}.pkl")
    out = {}
    if os.path.exists(cache):
        try: out = pickle.load(open(cache, "rb"))
        except Exception: out = {}
    todo = [t for t in tickers if t not in out]
    for attempt in range(4):
        if not todo: break
        if attempt:
            print(f"\n1H: waiting {30 * attempt}s, {len(todo)} symbols missing ..."); time.sleep(30 * attempt)
        for i in range(0, len(todo), chunk):
            part = todo[i:i + chunk]
            try:
                raw = yf.download(part, period="1y", interval="1h", auto_adjust=True,
                                  group_by="ticker", progress=False, threads=False)
                for t in part:
                    try:
                        d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                        d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
                        d.index = pd.to_datetime(d.index)
                        if d.index.tz is not None:
                            d.index = d.index.tz_convert("America/New_York").tz_localize(None)
                        if len(d) > 300: out[t] = d
                    except Exception: pass
            except Exception as e:
                print(f"[warn] {e}")
            time.sleep(pause)
            print(f"  1H {min(i + chunk, len(todo))}/{len(todo)}", end="\r")
            pickle.dump(out, open(cache, "wb"))
        todo = [t for t in todo if t not in out]
        if len(todo) < 0.05 * max(1, len(tickers)): break
    print()
    return out


def session_in_progress():
    """New York 'now' if the US session is still running (a bar may be forming), else None."""
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    if now.weekday() < 5 and (9, 30) <= (now.hour, now.minute) < (16, 0): return now
    return None


def drop_forming(h1, h4, d, now):
    """Remove bars that are still forming. Only active while the session is running."""
    if now is None: return h1, h4, d
    today = now.normalize()
    h1 = h1[~((h1.index.normalize() == today) & (h1.index + pd.Timedelta(hours=1) > now))]
    early = (now.hour, now.minute) < (13, 30)
    h4 = h4[~((h4.index.normalize() == today) & ((h4.index.hour >= 13) | early))]
    d = d[d.index.normalize() < today]
    return h1, h4, d


# ------------------------------------------------------------------ context (daily / weekly) and setups (4H)
def daily_ctx(d, qret63, a):
    c = d.Close; e20, e50, s50, ad = ema(c, 20), ema(c, 50), c.rolling(50).mean(), atr(d)
    o = pd.DataFrame(index=d.index)
    o["up"] = (c > s50) & (e20 > e50) & (e20 > e20.shift(5))
    o["notext"] = ((c - e20) / ad) < a.max_ext
    o["rsi_ok"] = rsi(c) < a.max_rsi_d
    o["rs"] = c.pct_change(63) > qret63.reindex(d.index)
    o["ok"] = o.up & o.notext & o.rsi_ok & o.rs
    return o.fillna(False).astype(bool)


def weekly_ctx(d):
    w = ms.weekly(d); we = ema(w.Close, 10)
    return pd.DataFrame({"ok": (w.Close > we) & (we > we.shift(2))}).fillna(False).astype(bool)


def align(idx4, dctx, wctx):
    """Attach the last COMPLETED daily/weekly context to every 4H bar (no look-ahead)."""
    day = idx4.normalize()
    key = day.where(idx4.hour >= 13, day - pd.Timedelta(days=1))   # first 4H block: previous day's daily bar
    dd = dctx.reindex(key, method="ffill"); dd.index = idx4
    ww = wctx.reindex(day, method="ffill"); ww.index = idx4         # weekly labels are week-end Sundays
    return dd.fillna(False).astype(bool), ww.fillna(False).astype(bool)


def reclaim_signals(h4, a4, trend_ok, a):
    """Sweep-and-reclaim of a 4H support. Walks the bars once (no look-ahead: every value on bar t only
    uses bars <= t). Returns arrays: ready, trig, swept, stop, level, sup, depth (ATRs below support)."""
    o, h, l, c = (h4[k].values.astype(float) for k in ("Open", "High", "Low", "Close"))
    n, W = len(c), a.sup_bars
    ad = a4.values
    sup = pd.Series(l).shift(1).rolling(W).min().values            # prior W-bar low, excluding bar t
    touches = np.zeros(n)
    if n > W:                                                       # bars within 0.5 ATR of the support
        lv = np.concatenate([[np.nan], l[:-1]])
        win = np.lib.stride_tricks.sliding_window_view(lv, W)       # win[j] = l[j-1 .. j+W-2]
        touches[W - 1:] = (win <= (sup + .5 * ad)[W - 1:, None]).sum(axis=1)
    ok = (touches >= 2) & trend_ok
    ready, trig, swept = (np.zeros(n, bool) for _ in range(3))
    stop, level, supo, depth = (np.full(n, np.nan) for _ in range(4))
    cand = None                                                    # [support, flush bar, lowest low, reclaim bar, level, triggered]
    for t in range(n):
        if np.isnan(sup[t]) or np.isnan(ad[t]): continue
        if ok[t] and l[t] < sup[t] - a.sweep_min * ad[t] and l[t] >= sup[t] - a.sweep_max * ad[t]:
            cand = [sup[t], t, l[t], None, None, False]            # a (new) sweep: stops below support were taken
        elif cand is not None:
            cand[2] = min(cand[2], l[t])
        if cand is None: continue
        S, f, low, r, lvl, done = cand
        if low < S - a.sweep_max * ad[f] or t - f > 6:             # deeper than the limit = real breakdown / stale
            cand = None; continue
        if r is None:
            if t - f > 2: cand = None; continue                    # no reclaim within 3 bars
            if c[t] > S:
                cand[3], cand[4] = t, h[t]; r, lvl = t, h[t]
                ready[t] = True
            else:
                swept[t] = True
        else:
            if c[t] <= S: cand = None; continue                    # lost the level again: idea is dead
            if not done and t - r <= 3:
                if c[t] > lvl and c[t] > o[t]: trig[t] = True; cand[5] = True
                else: ready[t] = True
            else: continue
        stop[t] = low - .2 * ad[t]; level[t] = lvl if lvl is not None else S; supo[t] = S
        depth[t] = (S - low) / ad[t]
    return dict(ready=ready, trig=trig, swept=swept, stop=stop, level=level, sup=supo, depth=depth)


def setups_4h(h4, a):
    o, h, l, c, v = h4.Open, h4.High, h4.Low, h4.Close, h4.Volume
    a4, e20, e50, r4 = atr(h4), ema(c, 20), ema(c, 50), rsi(c)
    trend = (e20 > e50) & (e50 > e50.shift(10))
    # pullback
    hi30 = h.rolling(30).max()
    depth = (hi30 - l.rolling(3).min()) / a4
    formed = (trend & (r4.rolling(30).max() >= 62) & (depth >= 1.0) & (depth <= 4.0)
              & (l.rolling(4).min() <= e20 * 1.003) & (c.rolling(4).min() >= e50 * 0.995)
              & (v.rolling(6).mean() < v.rolling(30).mean()) & (r4.rolling(6).min() <= 48))
    formed3 = formed.rolling(3).max().fillna(0).astype(bool)
    trig_bar = (c > o) & (c > h.shift(1)) & (c > e20)
    pb_trig, pb_ready = formed3 & trig_bar, formed3 & ~trig_bar
    # breakout from a tight base
    base_hi, base_lo = h.rolling(30).max(), l.rolling(30).min()
    base_ok = (((base_hi - base_lo) <= a.base_atr * a4) & (v.rolling(10).mean() < v.rolling(30).mean())
               & (c > e50) & (e20 > e50))
    volx = v >= 1.3 * v.rolling(20).mean()
    bo_trig = base_ok.shift(1, fill_value=False) & (c > base_hi.shift(1)) & (c > o) & volx
    bo_ready = base_ok & (c >= base_hi - 1.2 * a4) & ~bo_trig
    rc = reclaim_signals(h4, a4, (e50 > e50.shift(10)).fillna(False).values, a)
    ix = h4.index
    return pd.DataFrame(dict(
        a4=a4, e20=e20, e50=e50, r4=r4, hi30=hi30, volx=volx, volavg=v >= v.rolling(20).mean(),
        rc_trig=pd.Series(rc["trig"], ix), rc_ready=pd.Series(rc["ready"], ix), rc_swept=pd.Series(rc["swept"], ix),
        rc_stop=pd.Series(rc["stop"], ix), rc_level=pd.Series(rc["level"], ix),
        rc_sup=pd.Series(rc["sup"], ix), rc_depth=pd.Series(rc["depth"], ix),
        pb_trig=pb_trig, pb_ready=pb_ready, bo_trig=bo_trig, bo_ready=bo_ready,
        pb_stop=l.rolling(6).min() - .25 * a4, bo_stop=l.rolling(10).min() - .25 * a4,
        pb_level=h.rolling(2).max(), bo_level=base_hi, prev_high=h.shift(1),
        voldry=v.rolling(6).mean() < v.rolling(30).mean(), trend=trend))


# ------------------------------------------------------------------ self-check: replay of the rules on history
def simulate(h, l, c, entry, stop, N=HORIZON, rr=RR):
    """R multiple per bar: +rr if the 2R target is hit first, -1 if the stop is hit first (stop first
    when both trade in one bar), else the mark-to-market R after N bars. NaN where undefined."""
    n = len(c); risk = entry - stop; tgt = entry + rr * risk
    R = np.full(n, np.nan); done = np.zeros(n, bool)
    if n <= N + 1: return R
    for k in range(1, N + 1):
        hk, lk = np.full(n, np.nan), np.full(n, np.nan)
        hk[:-k], lk[:-k] = h[k:], l[k:]
        stp, tg = lk <= stop, hk >= tgt
        R[~done & stp] = -1.0
        R[~done & tg & ~stp] = rr
        done |= stp | tg
    cN = np.full(n, np.nan); cN[:-N] = c[N:]
    und = ~done
    R[und] = ((cN - entry) / risk)[und]
    R[~(risk > 0)] = np.nan; R[-N:] = np.nan
    return R


def dedupe(idx, gap=6):
    out, last = [], -10 ** 9
    for i in idx:
        if i - last >= gap: out.append(i); last = i
    return out


def calibrate_one(h4, S, ctx_ok):
    """Returns {kind: R array of signal episodes, 'BASE': R array of baseline bars}."""
    h, l, c = h4.High.values, h4.Low.values, h4.Close.values
    a4 = S.a4.values; res = {}
    for kind, trig, stop in (("PULLBACK", S.pb_trig, S.pb_stop), ("BREAKOUT", S.bo_trig, S.bo_stop),
                             ("RECLAIM", S.rc_trig, S.rc_stop)):
        stp = stop.values; risk = c - stp
        R = simulate(h, l, c, c, stp)
        m = (trig.values & ctx_ok & (risk >= .6 * a4) & (risk <= 3.5 * a4) & ~np.isnan(R))
        res[kind] = R[dedupe(np.flatnonzero(m))]
    Rb = simulate(h, l, c, c, c - 1.5 * a4)                    # baseline: any bar in the same context
    res["BASE"] = Rb[ctx_ok & S.trend.values & ~np.isnan(Rb)][::4]
    return res


def summarise(pool, min_n):
    base = np.concatenate(pool["BASE"]) if pool["BASE"] else np.array([])
    bavg = float(base.mean()) if len(base) else 0.0
    out = {}
    for k in KINDS:
        r = np.concatenate(pool[k]) if pool[k] else np.array([])
        n = len(r); avg = float(r.mean()) if n else 0.0
        out[k] = dict(n=n, avg=avg, hit=float((r >= RR - 1e-9).mean() * 100) if n else 0.0,
                      loss=float((r <= -1 + 1e-9).mean() * 100) if n else 0.0, base=bavg, base_n=len(base),
                      valid=bool(n >= min_n and avg > 0 and avg > bavg))
    return out


# ------------------------------------------------------------------ live ideas
def one_h_confirm(h1):
    c, l = h1.Close, h1.Low
    return bool(c.iloc[-1] > ema(c, 20).iloc[-1] and l.iloc[-4:].min() > l.iloc[-12:-4].min())


def build_ideas(sym, h1, h4, dctx, wctx, calib, gate_open, a):
    S = setups_4h(h4, a); dd, ww = align(h4.index, dctx, wctx)
    ctx = bool(dd.ok.iloc[-1] and ww.ok.iloc[-1])
    last = S.iloc[-1]; a4 = float(last.a4); px4 = float(h4.Close.iloc[-1]); px1 = float(h1.Close.iloc[-1])
    ideas, rejected = [], 0
    for kind, tk, rd, stp, lvl in (("PULLBACK", "pb_trig", "pb_ready", "pb_stop", "pb_level"),
                                   ("BREAKOUT", "bo_trig", "bo_ready", "bo_stop", "bo_level"),
                                   ("RECLAIM", "rc_trig", "rc_ready", "rc_stop", "rc_level")):
        trig, ready = bool(last[tk]), bool(last[rd])
        swept = kind == "RECLAIM" and bool(last.rc_swept)
        if not (trig or ready or swept): continue
        if not ctx: rejected += 1; continue
        stop = float(last[stp])
        if swept:                                    # watch only: level to win back is the support itself
            level = float(last.rc_sup); entry = level; risk = entry - stop; room = 99.0
            state = "SWEPT - wait for a 4H close back above support"
        else:
            level = float(last[lvl]) + .01
            entry = px4 if trig else level
            risk = entry - stop
            if not (.6 * a4 <= risk <= 3.5 * a4): rejected += 1; continue
            room = (float(last.hi30) - entry) / risk if kind != "BREAKOUT" and last.hi30 > entry else 99.0
            if kind != "BREAKOUT" and room < 1.2: rejected += 1; continue
        if swept: pass
        elif trig:
            ref = level if kind == "RECLAIM" else float(last.prev_high)
            state = "TRIGGERED (4H)" if px4 - ref <= .8 * a4 else "EXTENDED - wait for retest"
        elif px1 > level and px1 <= level + .8 * a4: state = "TRIGGERED (1H)"; entry = px1; risk = entry - stop
        else: state = "READY"
        h1c = one_h_confirm(h1)
        pts = [("1H higher low + above 1H 20EMA", h1c), ("volume drying up", bool(last.voldry)),
               ("4H RSI 45-68", 45 <= float(last.r4) <= 68), ("room >= 2.5R", room >= 2.5),
               ("daily close above daily 20EMA", bool(dctx.close_above.iloc[-1]) if "close_above" in dctx else True)]
        if kind == "BREAKOUT": pts[1] = ("breakout volume >= 1.3x" if trig else "base dry-up", bool(last.volx) if trig else bool(last.voldry))
        if kind == "RECLAIM":
            pts[1] = ("reclaim volume >= 20-bar average", bool(last.volavg))
            pts[2] = (f"shallow sweep ({float(last.rc_depth):.1f} ATR, <= 0.6)", bool(float(last.rc_depth) <= .6))
        score = sum(p[1] for p in pts); grade = "A" if score >= 4 else "B" if score == 3 else "C"
        st = calib.get(kind, {})
        reasons = []
        if swept: reasons.append("not reclaimed yet: price is still under support")
        if not gate_open: reasons.append("gate closed")
        if not st.get("valid"): reasons.append("setup not validated on history")
        if gate_open and a.cautious and grade != "A": reasons.append("CAUTIOUS gate: grade A only")
        actionable = not reasons and state.startswith(("TRIGGERED", "READY"))
        ideas.append(dict(ticker=sym, kind=kind, state=state, grade=grade, actionable=actionable, reasons=reasons,
                          level=level, entry=entry, stop=stop, risk=risk, t1=entry + 1.5 * risk, t2=entry + 3 * risk,
                          chase=level + .8 * a4, room=room, px4=px4, px1=px1, a4=a4,
                          evidence=[("+ " if ok else "- ") + t for t, ok in pts], stats=st))
    return ideas, rejected


# ------------------------------------------------------------------ management of open positions
def manage(pos, h1, h4, d):
    entry, stop = pos["entry"], pos["stop"]; risk = entry - stop
    px = float(h1.Close.iloc[-1]); a4 = float(atr(h4).iloc[-1])
    e20, e50 = ema(h4.Close, 20).iloc[-1], ema(h4.Close, 50).iloc[-1]
    R = (px - entry) / risk if risk > 0 else float("nan")
    trail = max([x for x in (e20 - .25 * a4, h4.Low.iloc[-6:].min() - .1 * a4) if x < px] + [stop])
    notes = []
    if d is not None and len(d) > 25 and d.Close.iloc[-1] < ema(d.Close, 20).iloc[-1]: notes.append("daily close below 20EMA")
    if pos.get("date"):
        try:
            days = (pd.Timestamp.now().normalize() - pd.Timestamp(pos["date"])).days
            if days > 14 and R < .5: notes.append(f"time stop: {days} days held, under +0.5R")
        except Exception: pass
    if px <= stop: act = "EXIT - price is at or below your stop"
    elif h4.Close.iloc[-1] < e50: act = "EXIT or cut - 4H closed below the 50EMA (trend damaged)"
    elif R >= 3: act = f"Take partial profit; trail tight under {trail:.2f}"
    elif R >= 1.5: act = f"Partial optional; raise stop to at least {max(trail, entry):.2f}"
    elif R >= 1: act = f"Consider a partial; stop to breakeven {entry:.2f}"
    else: act = f"HOLD; stop stays {stop:.2f}"
    return dict(ticker=pos["ticker"], entry=entry, stop=stop, px=px, R=R, trail=trail, action=act, notes=notes,
                t1=entry + 1.5 * risk, t2=entry + 3 * risk)


# ------------------------------------------------------------------ gate
def read_gate(a, qdate):
    if a.gate == "off": return dict(verdict="GATE OFF", open=True, note="gate disabled by --gate off")
    if a.gate in ("GO", "SELECTIVE", "CAUTIOUS", "NO-GO"):
        return dict(verdict=a.gate, open=a.gate in GATE_OPEN, note="set manually")
    path = a.gate_file or gate_log.default_path()
    rows = [r for r in gate_log.read_log(path) if r["verdict"]]
    if not rows: return dict(verdict="NO GATE DATA", open=False, note="no gate log yet: run market_scan.py first")
    r = rows[-1]; age = (pd.Timestamp(qdate) - pd.Timestamp(r["date"])).days
    if age > 3: return dict(verdict="STALE GATE", open=False, note=f"last mood scan row is {r['date']} ({age} days old)")
    return dict(verdict=r["verdict"], open=r["verdict"] in GATE_OPEN, date=r["date"], vix=r.get("vix"),
                regime=r.get("regime"), note=f"mood scanner {r['date']}")


# ------------------------------------------------------------------ output
CSS = """
:root{--bg:#0b0f14;--card:#141b24;--line:#223041;--tx:#e6edf3;--mut:#8b9bb0;--ok:#22c55e;--warn:#f59e0b;--bad:#ef4444;--acc:#38bdf8}
*{box-sizing:border-box}body{margin:0 auto;background:var(--bg);color:var(--tx);font:15px/1.4 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;padding:14px 14px 40px;max-width:680px}
.top{display:flex;justify-content:space-between;color:var(--mut);font-size:12px;margin-bottom:10px}
h2{font-size:13px;letter-spacing:.08em;text-transform:uppercase;color:var(--mut);margin:24px 2px 10px}
.banner{border-radius:16px;padding:16px 18px;border:1px solid var(--c);background:linear-gradient(135deg,color-mix(in srgb,var(--c) 22%,var(--card)),var(--card))}
.banner b{display:block;font-size:26px;color:var(--c)}.banner span{opacity:.85;font-size:14px}
.card{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--c);border-radius:14px;padding:12px;margin-bottom:12px}
.card.dim{opacity:.62}.hd{display:flex;align-items:center;gap:6px;flex-wrap:wrap}.tk{font-size:22px;font-weight:800}
.pill{font-size:11px;font-weight:700;padding:2px 8px;border-radius:99px;background:#1e293b;color:var(--c)}.pill.g{color:var(--tx)}
.g{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:10px 0}.g div{background:#0f151d;border-radius:8px;padding:6px 8px}
.g small{display:block;color:var(--mut);font-size:10px;text-transform:uppercase}.g b{font-size:16px}
.e b{color:var(--acc)}.s b{color:var(--bad)}.t b{color:var(--ok)}
.ev{color:var(--mut);font-size:12px;margin:2px 0}.why{color:var(--warn);font-size:12px;margin-top:4px}
table{width:100%;border-collapse:collapse;font-size:12px}td,th{padding:5px 6px;border-bottom:1px solid var(--line);text-align:right;color:var(--mut)}th:first-child,td:first-child{text-align:left;color:var(--tx)}
.note{color:var(--mut);font-size:12px}.empty{background:var(--card);border:1px dashed var(--line);border-radius:12px;padding:16px;color:var(--mut)}
.rules{color:var(--mut);font-size:12.5px;padding-left:18px}.rules li{margin-bottom:5px}
"""


def idea_card(x):
    col = "var(--ok)" if x["actionable"] else "var(--mut)"
    st = x["stats"]
    stat = (f"History: {st['n']} signals, avg {st['avg']:+.2f}R, target hit {st['hit']:.0f}% / stopped {st['loss']:.0f}% "
            f"(baseline {st['base']:+.2f}R)" if st else "History: none")
    why = f'<div class="why">Not actionable: {esc("; ".join(x["reasons"]))}</div>' if x["reasons"] else ""
    room = "open air" if x["room"] >= 99 else f'{x["room"]:.1f}R to prior high'
    if x["state"].startswith("SWEPT"):            # nothing to buy yet: show only the level to win back and the sweep low
        return (f'<div class="card dim" style="--c:var(--warn)"><div class="hd"><span class="tk">{esc(x["ticker"])}</span>'
                f'<span class="pill">{x["kind"]}</span><span class="pill">SWEPT</span></div>'
                f'<div class="g"><div class="e"><small>Support to win back (4H close)</small><b>{x["level"]:.2f}</b></div>'
                f'<div class="s"><small>Sweep low - buffer</small><b>{x["stop"]:.2f}</b></div>'
                f'<div><small>Last 4H close</small><b>{x["px4"]:.2f}</b></div></div>'
                f'<div class="why">Not actionable: price is still under support. If a 4H bar closes back above it, '
                f'this becomes a READY idea (buy-stop above that bar\'s high).</div></div>')
    return (f'<div class="card {"" if x["actionable"] else "dim"}" style="--c:{col}"><div class="hd"><span class="tk">{esc(x["ticker"])}</span>'
            f'<span class="pill">{x["kind"]}</span><span class="pill">{esc(x["state"])}</span><span class="pill g">grade {x["grade"]}</span></div>'
            f'<div class="g"><div class="e"><small>Entry / trigger</small><b>{x["level"]:.2f}</b></div>'
            f'<div class="s"><small>Stop</small><b>{x["stop"]:.2f}</b></div>'
            f'<div class="t"><small>T1 1.5R</small><b>{x["t1"]:.2f}</b></div>'
            f'<div><small>T2 3R</small><b>{x["t2"]:.2f}</b></div>'
            f'<div><small>Risk / share</small><b>{x["risk"]:.2f}</b></div>'
            f'<div><small>Do not chase above</small><b>{x["chase"]:.2f}</b></div></div>'
            f'<div class="ev">Last 4H {x["px4"]:.2f} &middot; last 1H {x["px1"]:.2f} &middot; {room}</div>'
            f'<div class="ev">{" &nbsp; ".join(esc(e) for e in x["evidence"])}</div>'
            f'<div class="ev">{esc(stat)}</div>{why}</div>')


def manage_card(m):
    col = "var(--bad)" if m["action"].startswith("EXIT") else "var(--ok)" if m["R"] >= 1 else "var(--acc)"
    notes = f'<div class="why">{esc("; ".join(m["notes"]))}</div>' if m["notes"] else ""
    return (f'<div class="card" style="--c:{col}"><div class="hd"><span class="tk">{esc(m["ticker"])}</span>'
            f'<span class="pill">{m["R"]:+.2f}R</span></div><div class="ev" style="font-size:14px;color:var(--tx);margin:6px 0">{esc(m["action"])}</div>'
            f'<div class="g"><div><small>Last</small><b>{m["px"]:.2f}</b></div><div class="s"><small>Stop</small><b>{m["stop"]:.2f}</b></div>'
            f'<div class="e"><small>Trail idea</small><b>{m["trail"]:.2f}</b></div>'
            f'<div><small>Entry</small><b>{m["entry"]:.2f}</b></div><div class="t"><small>T1 1.5R</small><b>{m["t1"]:.2f}</b></div>'
            f'<div><small>T2 3R</small><b>{m["t2"]:.2f}</b></div></div>{notes}</div>')


def render_html(gate, ideas, mgmt, calib, asof, rej, scanned):
    col = "#22c55e" if gate["open"] else "#ef4444"
    head = {"GO": "GATE OPEN", "SELECTIVE": "GATE OPEN (selective)", "CAUTIOUS": "GATE OPEN (cautious)",
            "GATE OFF": "GATE OFF"}.get(gate["verdict"], "GATE CLOSED")
    act = [x for x in ideas if x["actionable"]]; watch = [x for x in ideas if not x["actionable"]]
    sec = ""
    if mgmt: sec += "<h2>Manage open positions</h2>" + "".join(manage_card(m) for m in mgmt)
    sec += "<h2>Actionable ideas</h2>" + ("".join(idea_card(x) for x in act) or
        '<div class="empty">None right now. No setup passed the gate, the context checks and the history check together.</div>')
    if watch: sec += "<h2>Watch only (not actionable)</h2>" + "".join(idea_card(x) for x in watch)
    tb = "".join(f"<tr><td>{k}</td><td>{s['n']}</td><td>{s['avg']:+.2f}</td><td>{s['hit']:.0f}%</td><td>{s['loss']:.0f}%</td>"
                 f"<td>{s['base']:+.2f}</td><td>{'yes' if s['valid'] else 'no'}</td></tr>" for k, s in calib.items())
    rules = ("<li>Entry only on the trigger (buy-stop above it) and never above the 'do not chase' level.</li>"
             "<li>Stop under the structure shown. If it breaks, the idea is wrong: exit.</li>"
             "<li>T1 1.5R: consider a partial and a stop at breakeven. T2 3R: trail the rest under the 4H 20EMA or the latest 4H higher low.</li>"
             "<li>Exit warnings: a 4H close below the 50EMA, a daily close below the 20EMA, a failed breakout back into its base, "
             "or (RECLAIM) a 4H close back under the support that was reclaimed.</li>"
             "<li>SWEPT cards are never actionable: they only tell you a support was undercut. Wait for the close back above it.</li>")
    return (f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<meta name="theme-color" content="#0b0f14"><title>Swing Ideas</title><style>{CSS}</style></head><body>'
            f'<div class="top"><span>Swing ideas &middot; data to {asof}</span><span>generated {dt.datetime.now():%Y-%m-%d %H:%M}</span></div>'
            f'<div class="banner" style="--c:{col}"><b>{head}</b><span>{esc(gate["verdict"])} &middot; {esc(gate["note"])}'
            f'{" &middot; VIX " + esc(str(gate["vix"])) if gate.get("vix") else ""}{" &middot; " + esc(str(gate["regime"])) if gate.get("regime") else ""}</span></div>'
            f'<div class="note" style="margin:8px 2px">{scanned} stocks scanned &middot; {len(act)} actionable &middot; {len(watch)} watch &middot; '
            f'{rej} setups rejected by the context, risk or room checks.</div>{sec}'
            f'<h2>Self-check of the rules (replay on the scanned stocks, 1 year of 4H bars)</h2>'
            f'<table><tr><th>Setup</th><th>Signals</th><th>Avg R</th><th>Hit 2R</th><th>Stopped</th><th>Baseline R</th><th>Valid</th></tr>{tb}</table>'
            f'<div class="note" style="margin-top:6px">Valid = enough signals, positive average R and better than the same-context baseline. '
            f'In-sample on a hand-picked list, so it flatters; treat it as a filter that can only remove ideas, not as proof.</div>'
            f'<h2>How to use</h2><ul class="rules">{rules}</ul>'
            f'<p class="note">Manual-entry assistant: no broker connection, no position sizing. Not financial advice.</p></body></html>')


def out_path(p):
    if p != "auto": return p
    for d in ("/storage/emulated/0/Download", os.path.expanduser("~/storage/downloads")):
        if os.path.isdir(d) and os.access(d, os.W_OK): return os.path.join(d, "swing_ideas.html")
    return os.path.join(HERE, "swing_ideas.html")


def read_positions(path):
    if not path or not os.path.exists(path): return []
    out = []
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        r = {k.strip().lower(): (v or "").strip() for k, v in r.items() if k}
        try: out.append(dict(ticker=r["ticker"].upper(), entry=float(r["entry"]), stop=float(r["stop"]), date=r.get("date", "")))
        except (KeyError, ValueError): print(f"[warn] skipped position row: {r}")
    return out


def get_universe(a):
    if a.universe == "file":
        return sorted({x.strip().upper() for x in open(a.tickers_file).read().replace(",", " ").split() if x.strip()})
    try:
        import requests
        html = requests.get("https://en.wikipedia.org/wiki/Nasdaq-100", headers={"User-Agent": "Mozilla/5.0"}, timeout=20).text
        for t in pd.read_html(io.StringIO(html)):
            if "Ticker" in t.columns and len(t) > 50: return sorted(str(x).replace(".", "-") for x in t["Ticker"])
    except Exception as e:
        print(f"[warn] Nasdaq-100 list unavailable ({e})")
    sys.exit("Use --universe file --tickers-file tickers.txt")


def parse():
    ap = argparse.ArgumentParser(description="Swing trade ideas on 4H/1H with daily+weekly confirmation")
    ap.add_argument("--universe", choices=["file", "nasdaq100"], default="file")
    ap.add_argument("--tickers-file", default=os.path.join(HERE, "tickers.txt"))
    ap.add_argument("--gate", default="auto", help="auto (read gate_log.csv) | GO|SELECTIVE|CAUTIOUS|NO-GO | off")
    ap.add_argument("--gate-file")
    ap.add_argument("--positions", help="CSV: ticker,entry,stop[,date]")
    ap.add_argument("--min-n", type=int, default=30, help="min historical signals for a setup to be actionable")
    ap.add_argument("--max-ext", type=float, default=3.0, help="[ASSUMPTION] max daily ATRs above the 20EMA")
    ap.add_argument("--max-rsi-d", type=float, default=78.0, help="[ASSUMPTION] max daily RSI")
    ap.add_argument("--base-atr", type=float, default=5.0, help="[ASSUMPTION] max base range in 4H ATRs")
    ap.add_argument("--sup-bars", type=int, default=30, help="[ASSUMPTION] RECLAIM: 4H bars defining the support (prior low)")
    ap.add_argument("--sweep-min", type=float, default=0.2, help="[ASSUMPTION] RECLAIM: min sweep below support, in 4H ATRs")
    ap.add_argument("--sweep-max", type=float, default=1.0, help="[ASSUMPTION] RECLAIM: deeper than this = real breakdown")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--html", default="auto"); ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--pause", type=float, default=3.0)
    a = ap.parse_args(sys.argv[1:] or PYDROID_ARGS)
    a.cautious = False
    return a


def main():
    a = parse()
    universe = get_universe(a)
    positions = read_positions(a.positions)
    need = sorted(set(universe) | {p["ticker"] for p in positions})
    print(f"Loading daily data for {len(need) + 1} symbols ...")
    daily = ms.load(["QQQ"] + need, a.chunk, a.pause)
    hourly = load_1h(need, a.chunk, a.pause)
    if "QQQ" not in daily: sys.exit("No market data (check internet access).")
    now = session_in_progress()
    if now is not None: print("[note] US session in progress: dropping still-forming bars. Best run after the close.")
    qret = daily["QQQ"].Close.pct_change(63)
    gate = read_gate(a, daily["QQQ"].index[-1]); a.cautious = gate["verdict"] == "CAUTIOUS"
    print(f"Gate: {gate['verdict']} ({gate['note']})")

    frames, pool = {}, {"PULLBACK": [], "BREAKOUT": [], "RECLAIM": [], "BASE": []}
    for t in need:
        if t not in hourly or t not in daily: continue
        h1 = hourly[t]; h4 = make_4h(h1); d = daily[t]
        h1, h4, d = drop_forming(h1, h4, d, now)
        if len(h4) < 120 or len(d) < 120: continue
        dctx, wctx = daily_ctx(d, qret, a), weekly_ctx(d)
        dctx["close_above"] = d.Close > ema(d.Close, 20)
        frames[t] = (h1, h4, d, dctx, wctx)
        if t in universe:
            S = setups_4h(h4, a); dd, ww = align(h4.index, dctx, wctx)
            r = calibrate_one(h4, S, (dd.ok & ww.ok).values)
            for k in pool: pool[k].append(r[k])
    calib = summarise(pool, a.min_n)
    print("\nSelf-check on history:")
    for k, s in calib.items():
        print(f"  {k:<9} signals {s['n']:>4}  avg {s['avg']:+.2f}R  hit2R {s['hit']:.0f}%  stopped {s['loss']:.0f}%  "
              f"baseline {s['base']:+.2f}R  -> {'VALID' if s['valid'] else 'not valid'}")

    ideas, rej = [], 0
    for t in universe:
        if t not in frames: continue
        h1, h4, d, dctx, wctx = frames[t]
        i, r = build_ideas(t, h1, h4, dctx, wctx, calib, gate["open"], a)
        ideas += i; rej += r
    ideas.sort(key=lambda x: (not x["actionable"], x["grade"], -x["stats"].get("avg", 0) if x["stats"] else 0))
    ideas = ideas[:a.top * 2]
    mgmt = [manage(p, frames[p["ticker"]][0], frames[p["ticker"]][1], frames[p["ticker"]][2])
            for p in positions if p["ticker"] in frames]

    print(f"\n=== IDEAS ({sum(x['actionable'] for x in ideas)} actionable, {sum(not x['actionable'] for x in ideas)} watch) ===")
    for x in ideas:
        tag = "ACTION" if x["actionable"] else "watch "
        print(f"[{tag}] {x['ticker']:<6}{x['kind']:<9}{x['state']:<24}grade {x['grade']}  entry {x['level']:.2f}  stop {x['stop']:.2f}  "
              f"T1 {x['t1']:.2f}  T2 {x['t2']:.2f}  chase<= {x['chase']:.2f}" + (f"   ({'; '.join(x['reasons'])})" if x["reasons"] else ""))
    for m in mgmt: print(f"[MANAGE] {m['ticker']:<6}{m['R']:+.2f}R  {m['action']}")
    if a.html != "off":
        p = out_path(a.html)
        open(p, "w", encoding="utf-8").write(render_html(gate, ideas, mgmt, calib, str(daily["QQQ"].index[-1].date()), rej,
                                                          len([t for t in universe if t in frames])))
        print(f"\nPage saved: {p}")


if __name__ == "__main__":
    main()
